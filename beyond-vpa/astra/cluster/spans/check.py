from tiles import *
import itertools
for k in KINDS[:-1]:
    n=12
    g=Tiles(k,n)
    m,d=g.m,g.d
    b=160
    x=g.draw(np.random.default_rng(42),b)
    ref,s,q,A=g.exact(x)
    combos=list(itertools.combinations(range(m),d))
    if k=='two': combos=[combos[0],combos[-1]]
    error=0.
    for r in range(b):
        mark=x[r,1:n+1]//2
        W=np.ones(len(combos))/len(combos)
        a=np.array([[i in z for i in range(m)] for z in combos],int)
        starts=np.arange(m)+a.cumsum(1)-a
        p=np.full((len(a),n),.5)
        for t,st in enumerate(starts):
            j=st[a[t]>0]
            if k=='visible': p[t]=0; p[t,j]=1
            else: p[t,j+1]=.1+.8*mark[j]
        for j in range(n):
            error=max(error,abs(W@p[:,j]-ref[r,j,2:4].sum()))
            W*=p[:,j] if mark[j] else 1-p[:,j]
            W/=W.sum()
        for i in range(m):
            error=max(error,abs(W@np.eye(d+1)[starts[:,i]-i]-s[r,i]).max())
        for i in reversed(range(m)):
            y=.1+.8*(x[r,1+starts[:,i]]%2)
            error=max(error,abs(W@y-ref[r,n+m-i,6]),abs(W@np.eye(d+1)[starts[:,i]-i]-q[r,i]).max())
            W*=y if x[r,n+m-i+1]==6 else 1-y
            W/=W.sum()
    print(k,len(combos),error)
    assert error<1e-10
