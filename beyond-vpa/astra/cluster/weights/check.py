from law import *
from itertools import product
for kind in KINDS:
    n=5
    g=Law(kind,n)
    x=g.draw(np.random.default_rng(23),200)
    ref,f,s,q=g.exact(x)
    z=np.array(list(product([0,1],repeat=n)))
    k=(z[:,1:]!=z[:,:-1]).sum(1)
    if g.limit is not None: w=(k==g.limit).astype(float)
    else:
        h=.12 if kind=='markov' else .5
        w=h**k*(1-h)**(n-1-k)
    w=np.tile(w/w.sum(),(len(x),1))
    err=0
    def test(a,b):
        global err
        err=max(err,abs(a-b).max())
        assert err<1e-10
    for t in range(4*n+1):
        if t==3*n:
            test(w@z,s@g.bits)
            continue
        i=t//3 if t<3*n else 4*n-t
        r=g.votes[t%3] if t<3*n else .9
        base=0 if t<3*n else 3
        test(ref[:,t,base+1],1-r+(2*r-1)*(w@z[:,i]))
        if base: test(w@z[:,i],q[:,i]@g.bits)
        w*=np.where(x[:,t+1,None]==z[:,i]+base,r,1-r)
        w/=w.sum(1,keepdims=True)
        if not base and t%3==2: test(w@z[:,i],f[:,i]@g.bits)
    print(kind,err)
