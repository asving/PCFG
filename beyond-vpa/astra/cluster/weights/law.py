"""Binary attachments. A row is BOS, 3n votes, turn, n returns."""
import math,sys,time,json
from pathlib import Path
import numpy as np
KINDS=['constant','linear','square','markov','iid','reveal']
class Law:
    offset=0
    vocab=6
    k=5
    def __init__(self,kind,n):
        self.kind,self.n,self.t=kind,n,4*n+1
        self.limit=KINDS.index(kind) if kind in KINDS[:3] else None
        self.votes=np.array([.68,.68,1. if kind=='reveal' else .68])
        self.bits=np.tile([0,1],(self.limit or 0)+1)
        self.trans=[]
        for i in range(1,n):
            a=np.zeros((len(self.bits),)*2)
            for s,z in enumerate(self.bits):
                if self.limit is None:
                    h=.12 if kind=='markov' else .5
                    a[s,1-z]=h
                else:
                    h=min(1.,(self.limit-s//2)/(n-i))
                    if h: a[s,s+2+(1-2*z)]=h
                a[s,s]=1-h
            self.trans.append(a)
    def draw(self,rng,b):
        n=self.n
        u=rng.random((b,n-1))
        if self.limit is not None:
            flips=u.argsort(1).argsort(1)<self.limit
        else:
            flips=u<(.12 if self.kind=='markov' else .5)
        z=(np.column_stack([rng.integers(2,size=b),flips]).cumsum(1)%2)
        votes=z[:,:,None]^(rng.random((b,n,3))>=self.votes)
        y=z[:,::-1]^(rng.random((b,n))>=.90)
        return np.column_stack([np.full(b,5),votes.reshape(b,-1),np.full(b,2),3+y])

    def exact(self,x):
        n,b=self.n,len(x)
        ref=np.zeros((b,self.t,5))
        ref[:,3*n,2]=1.
        a=np.zeros((b,len(self.bits)))
        a[:,:2]=.5
        bits=self.bits
        trace=[]
        local=[]
        def update(a,t,r,base):
            p=1-r+(2*r-1)*(a@bits)
            ref[:,t,base]=1-p
            ref[:,t,base+1]=p
            like=np.where(x[:,t+1,None]==base+bits,r,1-r)
            post=a*like
            return post/post.sum(1,keepdims=True),like
        for i in range(n):
            if i: a=a@self.trans[i-1]
            obs=np.ones_like(a)
            for j,r in enumerate(self.votes):
                a,like=update(a,3*i+j,r,0)
                obs*=like
            trace.append(a)
            local.append(obs)
        # Reverse smoothing without returns, and with returns from deeper frames.
        beta,beta_y=np.ones_like(a),np.ones_like(a)
        smooth,query=[],[]
        for i in reversed(range(n)):
            t=4*n-i
            for w,out in [(beta,smooth),(beta_y,query)]:
                v=trace[i]*w
                out.append(v/v.sum(1,keepdims=True))
            _,like=update(query[-1],t,.90,3)
            if i:
                tr=self.trans[i-1].T
                beta=(beta*local[i])@tr
                beta_y=(beta_y*like*local[i])@tr
                beta/=beta.max(1,keepdims=True)
                beta_y/=beta_y.max(1,keepdims=True)
        return ref,np.stack(trace,1),np.stack(smooth[::-1],1),np.stack(query[::-1],1)
