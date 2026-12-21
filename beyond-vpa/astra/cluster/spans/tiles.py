"""Non-overlapping tile spans with noisy marks and a pending answer for each tile."""
import sys,math,time,json
from pathlib import Path
import numpy as np
KINDS=['two','linear','square','many','visible','catalan']
class Tiles:
    k,vocab,offset=7,8,0
    def __init__(self,kind,n):
        self.kind,self.n=kind,n
        d=self.d={'linear':1,'square':2}.get(kind,n//4)
        m=self.m=n-d
        self.t=n+1+m
        self.edges=[]
        for i in range(m):
            for j in range(max(0,d-m+i),min(i,d)+1):
                h=(d-j)/(m-i)
                if kind=='two':
                    if i==0: h=.5
                    elif j==min(i,d): h=float(i<d)
                    elif j==max(0,d-m+i): h=float(i>=m-d)
                    else: continue
                for a,p in ((0,1-h),(1,h)):
                    if p: self.edges.append((i,j,a,p))
        self.trans=np.zeros((m,d+1))
        for i,j,a,p in self.edges:
            if a: self.trans[i,j]=p
    def draw(self,rng,b):
        n,m=self.n,self.m
        row=np.arange(b)
        if self.kind=='two':
            a=np.where(rng.integers(2,size=(b,1)),np.arange(m)<self.d,np.arange(m)>=m-self.d)
        else:
            a=rng.random((b,m)).argsort(1).argsort(1)<self.d
        starts=np.arange(m)+a.cumsum(1)-a
        z=rng.integers(2,size=(b,n))
        mark=rng.integers(2,size=(b,n))
        i,j=np.where(a)
        o=starts[i,j]
        if self.kind=='visible':
            mark.fill(0)
            mark[i,o]=1
        else:
            mark[i,o+1]=mark[i,o]^(rng.random(len(i))>.9)
        y=z[row[:,None],starts]^(rng.random((b,m))>.9)
        return np.column_stack([np.full(b,7),2*mark+z,np.full(b,4),5+y[:,::-1]])
    def exact(self,x):
        b,n,m,d=len(x),self.n,self.m,self.d
        ref=np.zeros((b,self.t,7))
        ref[:,n,4]=1
        mark=x[:,1:n+1]//2
        z=x[:,1:n+1]%2
        A=np.zeros((m+1,d+1,b))
        A[0,0]=1
        # A is forward mass divided by fair iid mark likelihood at this boundary.
        votes=np.zeros((n,2,b))
        likelihood={}
        for i,j,a,p in self.edges:
            t=i+j
            start=A[i,j]*p
            if self.kind=='visible':
                votes[t,a]+=start
                w=2*(mark[:,t]==a).astype(float)
                if a:
                    votes[t+1,0]+=start*w
                    w*=2*(mark[:,t+1]==0)
            else:
                votes[t]+=.5*start
                w=1.
                if a:
                    r=.1+.8*mark[:,t]
                    votes[t+1,1]+=r*start
                    votes[t+1,0]+=(1-r)*start
                    w=np.where(mark[:,t+1]==mark[:,t],1.8,.2)
            likelihood[i,j,a]=w*p
            A[i+1,j+a]+=start*w
        ref[:,:n,:4]=np.repeat((votes/votes.sum(1,keepdims=True)).transpose(2,0,1),2,2)/2
        assert np.allclose((4*ref[np.arange(b)[:,None],np.arange(n),x[:,1:n+1]]).prod(1),A[m,d])
        # Future messages, without / with the already observed answers.
        B=np.zeros((2,d+1,b))
        B[:,d]=1
        table=np.zeros((2,b,m,d+1))
        for i in reversed(range(m)):
            q=n+m-i
            C=np.zeros_like(B)
            for k,j,a,_ in self.edges:
                if i==k: C[:,j]+=B[:,j+a]*likelihood[i,j,a]
            mass=A[i]*C
            post=mass/mass.sum(1,keepdims=True)
            table[:,:,i]=post.transpose(0,2,1)
            use=np.arange(d+1)+i
            y=.1+.8*z[:,use]
            ref[:,q,6]=(table[1,:,i]*y).sum(1)
            ref[:,q,5]=1-ref[:,q,6]
            C[1]*=np.where(x[:,q+1,None]==6,y,1-y).T
            B=C/C.max(1,keepdims=True)
        return ref,table[0],table[1],A
