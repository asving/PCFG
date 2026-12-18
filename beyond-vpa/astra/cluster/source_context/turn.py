"""One-turn conditional copying. All colours and observed cue bits are zero-based.

Given n iid source letters, predict n reads. In read order the address J
starts at zero and increases by a fair bit after each noisy emission.
Visible cues give that bit. Hidden cues are iid decoys. Bit prediction would
cost exactly log(2) in either condition, so only colours are scored.
"""
import argparse
import math
import time
from pathlib import Path
import numpy as np


def sample(rng, batch, n, k, noise, visible=False, fifo=False, return_addr=False):
    # Identical logical memory and read stream for all visibility/order pairs.
    src = rng.integers(k, size=(batch, n))
    action, decoy = rng.integers(2, size=(2, batch, n))
    addr = action.cumsum(1) - action
    read = np.take_along_axis(src, addr, 1)
    read = np.where(rng.random(read.shape) < noise, rng.integers(k, size=read.shape), read)
    cue = action if visible else decoy
    # Positions n,...,2n-1 predict reads 0,...,n-1. Position n is TURN.
    turn = np.full((batch, 1), k)
    x = np.concatenate((src if fifo else src[:, ::-1], turn, k+1+2*read[:, :-1]+cue[:, :-1]), 1)
    if return_addr:
        return x, read, src, cue, addr
    return x, read, src, cue


def shift(w, bit):
    adv = w * bit
    z = w - adv
    z[:, 1:] += adv[:, :-1]
    return z


def filter_laws(src, cue, read, k, noise, visible=False, windows=(0, 1, 2, 4, 8)):
    """p[t,j] before observing read t. Cutoff w ignores all reads before t-w,
    retaining all cues. In hidden mode J_{t-w} then has a binomial prior.
    Returns predictive laws, the full address posterior and prior over J.
    """
    b, n = read.shape
    rows = np.arange(b)
    emission = (1-noise) * np.eye(k)[src] + noise/k
    likelihood = emission[rows[:, None], :, read]
    assert likelihood.shape == (b, n, n)
    prior = np.zeros((b, n, n))
    prior[:, 0, 0] = 1
    post = np.empty_like(prior)
    post[:, 0] = prior[:, 0]

    def update(w, t, observe=True):
        if observe:
            w = w * likelihood[:, t]
            w /= w.sum(1, keepdims=True)
        return shift(w, cue[:, t:t+1] if visible else .5)

    for t in range(n-1):
        prior[:, t+1] = update(prior[:, t], t, False)
        post[:, t+1] = update(post[:, t], t)
    laws = {'bayes': post @ emission, 'mode': emission[rows[:, None], post.argmax(-1)]}
    for size in windows:
        if size >= n:
            continue
        w = prior.copy()
        for t in range(size, n):
            cur = prior[:, t-size]
            for i in range(t-size, t):
                cur = update(cur, i)
            w[:, t] = cur
        w[:, :size] = post[:, :size]
        laws[size] = w @ emission
    return laws, post, prior


def kl(p, q):
    return 1000 * (p * (np.log(p) - np.log(q))).sum(-1)


def report(laws, post):
    p = laws['bayes']
    n = p.shape[1]
    losses = {'uniform': kl(p, np.full_like(p, 1/p.shape[-1]))}
    losses.update({name: kl(p, q) for name, q in laws.items() if name != 'bayes'})
    print('read range  sites  E[max p(J)]   ' + ''.join(f'{str(x):>10}' for x in losses))
    for lo, hi in [(0, n), (0, n//2), (n//2, n)]:
        sl = np.s_[:, lo:hi]
        print(f'{lo:2}-{hi-1:<2} {p[sl].shape[0]*(hi-lo):10} {post[sl].max(-1).mean():10.3f}      ' +
              ''.join(f'{x[sl].mean():10.2f}' for x in losses.values()))


def design():
    print('Excess mnat/read. Integer columns use last k read colours and all source/cue tokens.')
    for n in [16, 32, 64]:
        for noise in [.10, .35]:
            for visible in [True, False]:
                x, read, src, cue = sample(np.random.default_rng(180), 512, n, 4, noise, visible)
                print(f'n={n} K=4 noise={noise} visible={visible}')
                laws, post, _ = filter_laws(src, cue, read, 4, noise, visible)
                laws["no_src"] = source_free(read, cue, 4, noise, visible)
                report(laws, post)


def source_free(read, cue, k, noise, visible):
    # Marginalizing iid source, a pop refreshes colour and a stay preserves it.
    E = (1-noise)*np.eye(k) + noise/k
    state = np.full((len(read), k), 1/k)
    law = np.empty((*read.shape, k))
    for t in range(read.shape[1]):
        law[:, t] = state @ E
        state *= E[read[:, t]]
        state /= state.sum(-1, keepdims=True)
        a = cue[:, t:t+1] if visible else .5
        state = (1-a)*state + a/k
    return law


def network(n, k, d, layers, heads, radius=-1):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3*d))
            self.out = nn.Linear(d, d)
            self.mlp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
            self.register_buffer('mask',None,persistent=False)

        def forward(self, x):
            b, t, _ = x.shape
            q, key, v = self.qkv(x).reshape(b, t, 3, heads, d//heads).permute(2, 0, 3, 1, 4)
            h = F.scaled_dot_product_attention(q, key, v, attn_mask=self.mask, is_causal=self.mask is None)
            x = x + self.out(h.transpose(1, 2).reshape(b, t, d))
            return x + self.mlp(x)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(3*k+1, d)
            self.pos = nn.Embedding(2*n, d)
            self.blocks = nn.Sequential(*[Block() for _ in range(layers)])
            if radius >= 0:
                # Only first-block source queries are changed. All read
                # positions see the entire causal past in both blocks.
                idx = torch.arange(2*n)
                gap = idx[:,None] - idx[None,:]
                self.blocks[0].mask = (gap >= 0) & ((idx[:,None] >= n) | (gap <= radius))
            self.readout = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, k))

        def forward(self, x):
            h = self.tok(x) + self.pos.weight
            return self.readout(self.blocks(h)[:, n:])

    return Model()


def train(args, visible):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    n, k = args.n, args.k
    cfg = (n, k, args.d, args.layers, args.heads)
    model = network(*cfg, radius=args.radius).to(args.device)
    if not args.fifo:
        # Match the position vector of each logical source item across
        # orders, including at the first optimizer update.
        with torch.no_grad():
            model.pos.weight[:n].copy_(model.pos.weight[:n].flip(0))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(.9, .98))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f'{"vis" if visible else "hid"}_{"fifo" if args.fifo else "stack"}_n{n}_d{args.d}_L{args.layers}_s{args.seed}'
    print(name, vars(args), flush=True)
    data = (n, k, args.noise, visible, args.fifo)
    x, y, src, cue = sample(np.random.default_rng(20261), args.eval_seqs, *data)
    laws, post, _ = filter_laws(src, cue, y, k, args.noise, visible)
    laws['no_src'] = source_free(y, cue, k, args.noise, visible)
    report(laws, post)
    p = laws['bayes']
    ex = torch.as_tensor(x, device=args.device)
    rng = np.random.default_rng(50+args.seed)
    start = time.monotonic()
    print('step  mnat/read   first_half  last_half    last_quarter   seconds')
    for s in range(args.steps+1):
        if s % args.every == 0 or s == args.steps or s in args.save:
            with torch.no_grad():
                logits = torch.cat([model(xb) for xb in ex.split(128)])
                prob = logits.cpu().double().softmax(-1).numpy()
                loss = kl(p, prob)
                print(f'{s:5d} {loss.mean():10.2f} {loss[:,:n//2].mean():11.2f} {loss[:,n//2:].mean():10.2f} '
                      f'{loss[:,3*n//4:].mean():14.2f} {time.monotonic()-start:9.1f}', flush=True)
                if s == args.steps or s in args.save:
                    torch.save(dict(cfg=cfg, args=vars(args), visible=visible, step=s, model=model.state_dict()),
                               out/f'{name}_{s}.pt')
        if s == args.steps:
            break
        for group in opt.param_groups:
            group['lr'] = args.lr*min(1, (s+1)/min(500, args.steps/10))*(.5+.5*math.cos(math.pi*s/args.steps))
        a, b, _, _ = sample(rng, args.batch, *data)
        opt.zero_grad(set_to_none=True)
        pred = model(torch.as_tensor(a, device=args.device))
        loss = torch.nn.functional.cross_entropy(pred.flatten(0, 1), torch.as_tensor(b, device=args.device).flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--design', action='store_true')
    ap.add_argument('--fifo', action='store_true')
    ap.add_argument('--radius', type=int, default=-1)
    ap.add_argument('--noise', type=float, default=.1)
    ap.add_argument('--lr', type=float, default=.002)
    ap.add_argument('--cue', choices=['both', 'vis', 'hid'], default='both')
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--out', default='runs')
    ap.add_argument('--save', type=int, nargs='*', default=[])
    for key, default in dict(n=16, k=4, d=64, layers=3, heads=4, batch=32, steps=1500,
                             every=250, eval_seqs=512, seed=0).items():
        ap.add_argument('--'+key, type=int, default=default)
    args = ap.parse_args()
    if args.design:
        design()
    else:
        if not (0 < args.noise < 1 and args.d % args.heads == 0 and args.n >= 2):
            ap.error('Use noise in (0,1), head count dividing width and n >= 2')
        for visible in [True, False]:
            if args.cue in ['both', 'vis' if visible else 'hid']:
                train(args, visible)
