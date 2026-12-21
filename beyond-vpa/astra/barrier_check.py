"""Small exhaustive and constructive checks. No fitting or arbitrary precision assumptions."""
from barrier_run import program
from itertools import product
import torch
import torch.nn.functional as F
import numpy as np
from math import log
torch.set_num_threads(1)
d={'__name__':'checks'}
exec(program('barrier'),d)
Product=d['Product']

def labels(X,choice):
    bits=(X>>choice)&1
    return (1-2*bits).prod(1)

def transformer(X,choice):
    # First pointwise ReLU sublayer selects token-position pairs.
    # Position and token embeddings have disjoint support.
    b,k=X.shape
    v=F.one_hot(torch.tensor(X),num_classes=5).float()
    positions=torch.eye(k)
    W=((np.arange(5)[:,None]>>choice[None,:])&1)
    raw=v@torch.tensor(W,dtype=v.dtype)
    selected=F.relu(raw+positions-1).sum(-1)
    # Second block, uniform causal attention in its final query.
    values=selected[:,:,None]
    avg=F.scaled_dot_product_attention(torch.zeros_like(values),torch.zeros_like(values),values,is_causal=True)
    total=avg[:,-1,0]*k
    knots=torch.arange(1,k)
    out=total+2*(F.relu(total[:,None]-knots)@((-1.)**knots))
    return (1-2*out).numpy()

rng=np.random.default_rng(8149)
for k in range(1,6):
    x=np.array(list(product(range(4),repeat=k)))
    fs=np.stack([labels(x,np.array(choice)) for choice in product([0,1],repeat=k)])
    assert np.array_equal(fs@fs.T,len(x)*np.eye(2**k))
    print('orthogonality',k,len(x),len(fs))
for k in (2,4,8,16):
    g=Product(k,0)
    # Exact likelihood of generated input from the count mixture.
    for a,rho in ((k,1.),(1,.2),(1,1.),(k//2,1.)):
        x=g.draw(rng,256,a,rho)
        p=g.oracle(x,a,rho)
        nactive=(x[:,1:k+1]<4).sum(1)
        import math
        mass=np.where(nactive==a,rho/math.comb(k,a),1-rho)*(.25**(nactive+16-k))
        chain=p[np.arange(len(x))[:,None],np.arange(17),x[:,1:]].prod(1)
        assert np.allclose(mass,chain,rtol=1e-10,atol=0)
        assert np.max(abs(transformer(x[:,1:k+1],g.pick)-labels(x[:,1:k+1],g.pick)))<1e-4
    x=g.draw(rng,2048,k)
    assert np.max(abs(transformer(x[:,1:k+1],g.pick)-(11-2*x[:,-1])))<1e-4
    print('circuit exact sign and grammar chain checks',k)
    # Simulate empirical singleton moments for two exposure budgets.
    for N in [128,2048]:
        good=[]
        for trial in range(64):
            g=Product(k,trial)
            a=g.draw(rng,N,1,.2)
            v=a[:,1:k+1]
            is_single=(v<4).sum(1)==1
            moments=np.stack([np.sum((v<4)*is_single[:,None]*(1-2*((v>>j)&1))*(11-2*a[:,-1,None]),0) for j in [0,1]])
            recovered=moments.argmax(0)
            good.append(np.array_equal(g.pick,recovered))
        print('singleton recovery',k,N,sum(good),'of',len(good))

# Same two-block attention computation as length grows, just one relevant
# token. Perfect selection is unnecessary. Clip the calibrated output.
# Token 1 is a marked fair bit. All n−1 intervening inputs are blanks.
# Labels agree with its sign with probability .90.
for n in [8,32,128,512,2048,8192]:
    def attention(gap):
        score=torch.zeros(n,dtype=torch.double)
        score[0]=gap
        v=torch.zeros(n,dtype=torch.double)
        v[0]=1
        a=float(score.softmax(0)@v)
        assert abs(a-np.exp(gap)/(np.exp(gap)+n-1))<1e-12
        q=.5+.4*min(1,2*a)
        cost=1000*(.9*log(.9/q)+.1*log(.1/(1-q)))
        return [round(a,6),round(cost,5)]
    print('copy',n,'fixed gap=4 vs gap=log n',attention(4),attention(log(n)))
