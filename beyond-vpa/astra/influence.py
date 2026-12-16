"""Resample the source symbol one ahead of the previous true read address.
Hidden only. One uniformly drawn t in 1..n-1 per sequence. Hold targets fixed.
Integrate over the last action, emission noise and resampled symbol exactly.
"""
import sys
import numpy as np
import torch
from cluster.turn import filter_laws, sample, network

torch.set_num_threads(2)


def stat(x):
    return f'{x.mean():.2f}({x.std(ddof=1)/np.sqrt(x.size):.2f})'


@torch.no_grad()
def main(files, count=4096):
    for path in files:
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['visible']:
            continue
        args = state['args']
        n, k = state['cfg'][:2]
        noise, fifo = args['noise'], args['fifo']
        model = network(*state['cfg'])
        model.load_state_dict(state['model'])
        model.eval()
        rng = np.random.default_rng(774)
        E = (1-noise)*np.eye(k) + noise/k
        results = []
        for start in range(0, count, 128):
            b = min(128, count-start)
            x, read, src, cue, addr = sample(rng, b, n, k, noise, False, fifo, True)
            t = rng.integers(1, n, size=b)
            i = np.arange(b)
            j = addr[i,t-1]
            stay, pop = E[src[i,j]], E[src[i,j+1]]
            target = .5*(stay+pop)
            p = filter_laws(src, cue, read, k, noise, False, ())[0]['bayes'][i,t]
            ce = lambda a, lp: -1000*(a*lp).sum(-1)
            def run():
                return model(torch.from_numpy(x))[i,t].double().log_softmax(-1).numpy()
            base = run()
            col = j+1 if fifo else n-2-j
            old = x[i,col].copy()
            assert np.array_equal(old, src[i,j+1])
            variants = []
            for color in range(k):
                x[i,col] = color
                variants.append(run())
            assert np.allclose(np.stack(variants)[old,i], base, atol=1e-5)
            patched = np.mean(variants, axis=0)
            results.append([ce(p, np.log(p)), ce(p,base), ce(target,base), ce(target,patched),
                            ce(.5*(stay+1/k),base), ce(.5*(stay+1/k),patched)])
        h, full, before, after, blind, blind_after = np.concatenate(results, axis=1)
        print(path, 'mnat/read (SE), N', count)
        print('  H_Bayes',stat(h),'KL',stat(full-h),'true-target CE before',stat(before),'after',stat(after),
              'change',stat(after-before))
        print('  blind-target CE before',stat(blind),'after',stat(blind_after),'change',stat(blind_after-blind))


if __name__ == '__main__':
    main(sys.argv[1:])
