"""Entropy bound for hidden actions. Logs in nats, results in mnat/read.
Compute H(Y[0:L],J_L | S[0:L]) for blocks starting at known address 0.
Average over iid sources exactly. Block endpoints are revealed for the bound.
"""
from itertools import product
import numpy as np


def entropy(p):
    return -(p*np.log(np.where(p > 0, p, 1))).sum()


def upper(k, noise, length):
    E = (1-noise)*np.eye(k)+noise/k
    # Group source strings related by alphabet permutations.
    classes = {}
    for src in product(range(k), repeat=length):
        names = {}
        key = tuple(names.setdefault(x, len(names)) for x in src)
        classes[key] = classes.get(key, 0) + 1
    total = 0.
    for src, mult in classes.items():
        joint = np.ones((1, 1))
        for t in range(length):
            # Extend each read history by one colour, then either stay or pop.
            u = (joint[:,None,:] * E[list(src[:t+1])].T[None]).reshape(-1,t+1)
            joint = .5*(np.pad(u, ((0,0),(0,1)))+np.pad(u, ((0,0),(1,0))))
        assert abs(joint.sum()-1) < 1e-12
        total += mult*entropy(joint)
    return total/(k**length*length)


if __name__ == '__main__':
    k, noise = 4, .10
    current = (1-noise)*np.eye(k)[0]+noise/k
    floor = entropy(.5*current+.5/k)
    naive = entropy(current)+np.log(2)
    print(f'K={k} noise={noise} asymptotic mnat/read, window entropy >= {1000*floor:.3f}')
    print(f'action + emission entropy {1000*naive:.3f}, gap >= {1000*(floor-naive):.3f}')
    for length in (1, 2, 3, 4, 5, 6):
        ceiling = upper(k, noise, length)
        if length == 1:
            assert abs(ceiling-naive) < 1e-12
        print(f'block {length} Bayes entropy <= {1000*ceiling:.3f}, gap >= {1000*(floor-ceiling):.3f}')
