"""Fresh-data tests of whether early read colours affect a prediction.

Run: python evidence.py runs/*.pt
For each suffix size w, list late KL of the optimal restricted predictor p_w
and projection of the network's probabilities q onto omitted evidence p-p_w.
With F_w = (source, cues, last w colours), E[p | F_w] = p_w. Hence
E[(q-p_w) dot (p-p_w)] / E[||p-p_w||^2] is zero for every F_w-measurable
predictor, one for Bayes. SE by independent sequences, accounting for ratio.
Also measure the effect of replacing decoy cues with their complements.
"""
import sys
import numpy as np
import torch
from cluster.turn import sample, filter_laws, kl, network

torch.set_num_threads(2)


def mean_se(x):
    return f'{x.mean():.3f}({x.std(ddof=1)/np.sqrt(len(x)):.3f})'


def gain(q, p, pw):
    delta = p-pw
    numer = ((q-pw)*delta).sum((1, 2))
    denom = (delta**2).sum((1, 2))
    beta = numer.mean()/denom.mean()
    err = (numer - beta*denom).std(ddof=1)/denom.mean()/np.sqrt(len(numer))
    return f'{beta:.3f}({err:.3f})'


@torch.no_grad()
def evaluate(files, count=4096, flip=True):
    cache = None
    for path in files:
        state = torch.load(path, map_location='cpu', weights_only=True)
        args, visible = state['args'], state['visible']
        n, k = state['cfg'][:2]
        model = network(*state['cfg'])
        model.load_state_dict(state['model'])
        model.eval()
        noise = args['noise']
        key = (n, k, noise, visible, args['fifo'])
        if key != cache:
            cache = key
            print('n k noise visible fifo', key, 'N', count)
            # Bound memory used by B x n x n tables.
            rng = np.random.default_rng(61216)
            data = []
            for start in range(0, count, 256):
                x, read, src, cue = sample(rng, min(count-start, 256), *key)
                widths = (0,1,2,4,8,16) if n >= 64 else (0,1,2,4,8)
                laws, _, _ = filter_laws(src, cue, read, k, noise, visible, () if visible else widths)
                data.append((x, laws))
            x = np.concatenate([a for a,_ in data])
            laws = {w: np.concatenate([b[w] for _,b in data]) for w in data[0][1]}
            p = laws['bayes']
            late = np.s_[:, n//2:]
            windows = [w for w in laws if isinstance(w,int)]
            if windows:
                print('late restricted excess', ' '.join(f'w{w} {mean_se(kl(p,laws[w])[late].mean(1))}' for w in windows))

        def predict(a):
            return torch.cat([model(xb) for xb in torch.as_tensor(a).split(128)]).double().softmax(-1).numpy()

        q = predict(x)
        loss = kl(p,q)
        print(path, 'all', mean_se(loss.mean(1)), 'late', mean_se(loss[late].mean(1)),
              'late fraction of uniform gain recovered', round(1-loss[late].mean()/kl(p[late],np.full_like(p[late],1/k)).mean(),4))
        if n >= 64:
            print('  first 32', mean_se(loss[:, :32].mean(1)))
        if not visible:
            print('  gain', ' '.join(f'w{w} {gain(q[late],p[late],laws[w][late])}' for w in windows))
            print('  paired late KL net minus restricted', ' '.join(
                f'w{w} {mean_se((loss[late]-kl(p[late],laws[w][late])).mean(1))}'
                for w in windows if w >= 8))
            if not flip:
                continue
            xflip = x.copy()
            xflip[:,n+1:] = k+1+((x[:,n+1:]-(k+1)) ^ 1)
            print('  late KL(q||q_flip)', mean_se(kl(q, predict(xflip))[late].mean(1)))


if __name__ == '__main__':
    evaluate(sys.argv[1:])
