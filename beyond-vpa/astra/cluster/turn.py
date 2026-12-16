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


def sample(rng, batch, n, k, noise, visible=False, fifo=False):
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
                report(laws, post)


if __name__ == '__main__':
    design()
