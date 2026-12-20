"""Count exact distinct turn beliefs with integer sufficient statistics."""
from itertools import product
import math
import numpy as np
for n in range(4,8):
    z=np.array(list(product([0,1],repeat=n)),dtype=np.int16)
    flips=(z[:,1:]!=z[:,:-1]).sum(1)
    votes=np.array(list(product(range(4),repeat=n)),dtype=np.int16)
    for name,paths,want in [('constant',z[flips==0],3*n+1),('linear',z[flips==1],7*4**(n-2)),
                ('square',z[flips==2],7*4**(n-2)),('switch',z[flips<=1],4**n),('markov/iid',z,4**n)]:
        # Row = log likelihood ratios relative to path 0 in units log(.68/.32).
        sig=(2*votes-3)@(paths[1:]-paths[0]).T
        count=len(set(map(bytes,sig)))
        assert count==want
        print(n,name,'paths',len(paths),'distinct laws',count,'bits',math.ceil(math.log2(count)))
# Observational equivalence of independent invisible branching with or without unary loops.
for n in (1,8,16,32):
    # Dummy attachment weights .25, .75. Unary termination probability .625.
    w=(.25+.75)**n
    cycle=sum(.625*.375**j for j in range(50))
    assert abs(w*cycle-1)<1e-14
    print(n,'spurious factor',2**n,'summed multiplier',w,'cycle sum',cycle)
# At the first return, at least two mixed triples imply that ranks 2 and 3
# always flip a single mixed bit each. Even if ties favor the query:
n=16
mixed=3*.68*.32
r=.32/.68
p=.1+.8*.32
q=.1+.8*r/(1+2*r)
kl=p*math.log(p/q)+(1-p)*math.log((1-p)/(1-q))
prob=mixed*(1-(1-mixed)**(n-1))
print('iid tie-robust lower bound at first return, mnat',1000*prob*kl)
