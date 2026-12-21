from spans_run import *
import numpy as np
from itertools import product
d={'__name__':'pilot'}
exec(program('train'),d)
n=10
g=d['Catalan'](n)
X=np.column_stack([np.full(1<<n,2),np.array(list(product([0,1],repeat=n)))])
ref,w,height=g.exact(X)
paths=[]
for p in product([-1,1],repeat=n):
    if sum(p) or np.cumsum(p).min()<0: continue
    stack=[]
    a=[]
    for i,b in enumerate(p):
        if b==1: stack.append(i); a.append(n)
        else: a.append(stack.pop())
    paths.append(a)
paths=np.array(paths)
W=np.full((len(X),len(paths)),1/len(paths))
err=0
for i in range(n):
    h=np.where(paths[:,:i]==n,1,-1).sum(1)
    err=max(err,abs(W@np.eye(n+1)[h]-height[:,i]).max())
    marginal=W@np.eye(n+1)[paths[:,i]]
    err=max(err,abs(marginal-w[:,i]).max())
    p=np.column_stack([.1+.8*X[:,1:],np.full(len(X),.5)])[:,paths[:,i]]
    err=max(err,abs((W*p).sum(1)-ref[:,i,1]).max())
    W*=np.where(X[:,i+1,None],p,1-p)
    W/=W.sum(1,keepdims=True)
print('Catalan',len(X),len(paths),'max discrepancy',err)
assert err<1e-10
for n in (12,24,36):
    for k in KINDS:
        g=d['law'](k,n)
        g.prior=d['prior'](g)
        x=g.draw(np.random.default_rng(815),128)
        data=g.exact(x)
        s=d['score'](g,x,data,np.log(data[0].clip(min=1e-100)))
        print(n,k,'oracle',s['target'],s['gain'])
        assert abs(s['gain']-1)<1e-8
from delay_run import body
from itertools import combinations
dd={'__name__':'pilot'}
exec(body,dd)
n=12
g=dd['Delay']('delay',n)
x=g.draw(np.random.default_rng(42),160)
ref,_,q,_=g.exact(x)
marks=[]
starts=[]
for combo in combinations(range(g.m),g.d):
    lens=1+np.isin(np.arange(g.m),combo).astype(int)
    start=lens.cumsum()-lens
    starts.append(start)
    a=np.zeros(n+1,int)
    a[start[lens==2]+2]=1
    marks.append(a)
marks=np.array(marks)
starts=np.array(starts)
W=np.full((len(x),len(marks)),1/len(marks))
err=0.
for t in range(n+1):
    err=max(err,abs(W@marks[:,t]-ref[:,t,2:4].sum(1)).max())
    W*=marks[:,t]==x[:,t+1,None]//2
    W/=W.sum(1,keepdims=True)
for i in range(g.m):
    err=max(err,abs(W@np.eye(g.d+1)[starts[:,i]-i]-q[:,i]).max())
print('delayed flags and addresses',len(marks),'max discrepancy',err)
assert err<1e-10
