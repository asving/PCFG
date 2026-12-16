"""Independent prefix enumeration for every read/cue string, two colours."""
import itertools
import numpy as np
from cluster.turn import filter_laws, sample


def brute(src, read, cue, visible, size, noise):
    mass = np.zeros(len(src))
    for bits in ([cue] if visible else itertools.product(range(2), repeat=len(read))):
        j, prob = 0, 1.
        for t, bit in enumerate(bits):
            if t >= len(read)-size:
                prob *= noise/2 + (1-noise)*(read[t] == src[j])
            j += bit
        mass[j] += prob
    mass /= mass.sum()
    return mass, (1-noise)*np.bincount(src, weights=mass, minlength=2) + noise/2


def check(n=5, noise=.2):
    # test every prefix, appending placeholder future tokens
    for visible in [False, True]:
        worst, cases = 0., 0
        for t in range(n):
            data = np.array(list(itertools.product(range(2), repeat=n+2*t)))
            src = data[:, :n]
            read, cue = [np.pad(data[:, i:i+t], ((0,0),(0,n-t))) for i in (n, n+t)]
            laws, post, prior = filter_laws(src, cue, read, 2, noise, visible, range(n))
            for i in range(len(src)):
                for size in range(t+1):
                    w, p = brute(src[i], read[i, :t], cue[i, :t], visible, size, noise)
                    worst = max(worst, abs(laws[size][i, t]-p).max())
                    if size == t:
                        worst = max(worst, abs(laws['bayes'][i, t]-p).max(), abs(post[i,t]-w).max())
                    if size == 0:
                        worst = max(worst, abs(prior[i,t]-w).max())
                    cases += 1
        print(f'visible={visible} K=2 n={n} prefix/window cases={cases} max abs err={worst:.2g}')
        assert worst < 1e-12
    args = (256, 32, 4, .10)
    samples = [sample(np.random.default_rng(40), *args, v, f) for v in (False, True) for f in (False, True)]
    for i, (x, y, src, cue) in enumerate(samples):
        assert np.array_equal(src, samples[0][2]) and np.array_equal(y, samples[0][1])
        assert np.array_equal(x[:,:32], src if i%2 else src[:,::-1])
        assert (x[:,32] == 4).all()
        assert np.array_equal((x[:,33:]-5)//2, y[:,:-1])
        assert np.array_equal((x[:,33:]-5)%2, cue[:,:-1])
    print('paired sources, reads, token shifts, cue encoding OK')


def check_grid():
    import torch
    from cluster.turn import network
    torch.set_num_threads(2)
    torch.manual_seed(52)
    for layers in (2, 4, 6):
        model = network(32, 4, 128, layers, 4)
        for vis in (True, False):
            x, y, src, cue = sample(np.random.default_rng(42), 8, 32, 4, .1, vis)
            p = filter_laws(src, cue, y, 4, .1, vis)[0]['bayes']
            assert np.allclose(p.sum(-1), 1)
            out = model(torch.tensor(x))
            loss = torch.nn.functional.cross_entropy(out.flatten(0, 1), torch.tensor(y).flatten())
            loss.backward()
            assert all(torch.isfinite(a.grad).all() for a in model.parameters())
            model.zero_grad()
            x[:, 45:] = 0
            assert torch.allclose(out[:, :13], model(torch.tensor(x))[:, :13], atol=1e-6)
        print('CPU forward/backward and causal prefix OK for grid layers', layers)


if __name__ == '__main__':
    check()
    check_grid()
