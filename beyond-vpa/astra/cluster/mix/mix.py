"""Balanced continuation experiment. All-token categorical next-token objective."""
import sys, time, math, json, os
from pathlib import Path
from functools import lru_cache
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
if 'Model' not in globals():
    from blocks import Model

@lru_cache(None)
def trees(n):
    if n==1:
        return (None,)
    return tuple((l,r) for i in range(1,n) for l in trees(i) for r in trees(n-i))

def layout(tree):
    roles,records = [],[]
    def visit(t):
        pos=len(roles)
        if t is None:
            roles.append(0)
            return pos,1,0
        roles.append(1)
        l,n,h = visit(t[0])
        r,m,j = visit(t[1])
        roles.extend([2,3])
        records.append((pos,l,r,len(roles)-1,n+m,max(h,j)+1))
        return pos,n+m,max(h,j)+1
    visit(tree)
    return tuple(roles),records

class Grammar:
    # Leaves 0..3, opens 4/5, close 6, continuation 7/8, BOS 9.
    k,vocab,offset,t=9,10,0,37
    def __init__(self,g=0,kind='balanced'):
        rng=np.random.default_rng(g)
        self.kind=kind
        if kind=='latin':
            r,c,v = [rng.permutation(4) for _ in range(3)]
            self.table=v[(r[:,None]+c[None,:])%4]
        else:
            self.table=rng.permutation(np.arange(16)%4).reshape(4,4)
        roles,records=zip(*(layout(t) for t in trees(10)))
        self.role=np.array(roles)
        self.rec=np.array(records).transpose(2,1,0).copy()
        n,h=self.rec[4:]
        self.focus=(n==8).argmax(0)
        H=((n==8)*h).sum(0)
        self.groups=[np.flatnonzero(H==i) for i in [3,4,5,6,7,0]]
        self.mass=np.zeros(len(H))
        for idx,w in zip(self.groups,[.1]*5+[.5]):
            self.mass[idx]=w/len(idx)
        # trie by structural prefix; token values add no information about future shape
        self.law=np.zeros((len(H),self.t,4))
        ids=np.zeros(len(H),int)
        for t in range(self.t):
            nxt=4*ids+self.role[:,t]
            cnt=np.bincount(nxt,self.mass,minlength=4*(ids.max()+1)).reshape(-1,4)
            self.law[:,t]=cnt[ids]/cnt[ids].sum(1,keepdims=True)
            _,ids=np.unique(nxt,return_inverse=True)
            ids=ids.ravel()
        assert len(np.unique(ids))==len(H) and np.isclose(self.mass.sum(),1)
        self.leaves=np.where(self.role==0)[1].reshape(-1,10)
    def draw(self,rng,b,info=False):
        assert b%10==0
        # iid within each height stratum. Every batch of 80 has the same counts.
        idx=np.stack([rng.choice(group,b//10) for group in self.groups[:5]+[self.groups[5]]*5],1).ravel()
        return self.encode(idx,rng.integers(4,size=(b,10)),rng.integers(2,size=(9,b)),rng.random((9,b)),info)

    def encode(self,idx,leaves,tags,coins,info=True):
        b=len(idx)
        x=np.full((b,self.t),6)
        row=np.arange(b)
        x[row[:,None],self.leaves[idx]]=leaves
        state=x.copy()
        rec=self.rec[:,:,idx]
        label=np.empty_like(tags)
        for k in range(9):
            o,l,r,q=rec[:4,k]
            state[row,o]=a=self.table[state[row,l],state[row,r]]
            label[k]=a//2
            x[row,o]=4+tags[k]
            prob=.5+.44*(tags[k]+label[k]-1)
            x[row,q]=7+(coins[k]<prob)
        seq=np.column_stack([np.full(b,9),x])
        if not info:
            return seq
        z=self.law[idx]
        ref=np.zeros((b,self.t,9))
        ref[:,:,:4]=z[:,:,0,None]/4
        ref[:,:,4:6]=z[:,:,1,None]/2
        ref[:,:,6]=z[:,:,2]
        q=rec[3]
        ref[row,q,8]=.5+.44*(tags+label-1)
        ref[row,q,7]=1-ref[row,q,8]
        assert np.allclose(ref.sum(2),1)
        assert np.all(ref[row[:,None],np.arange(self.t),x]>0)
        meta=dict(idx=idx,leaves=leaves,tags=tags,coins=coins,rec=rec,label=label)
        return seq,ref,meta


def focus(g,meta):
    k=g.focus[meta['idx']]
    i=np.arange(len(k))
    o,l,r,q,n,h=meta['rec'][:,k,i]
    return k,q,h*(n==8),2*meta['tags'][k,i]-1,2*meta['label'][k,i]-1

def stats(g,meta,ref,lp):
    k,q,h,T,L=focus(g,meta)
    i=np.arange(len(h))
    kl=(ref*(np.log(ref.clip(min=1e-100))-lp)).sum(2)*1000
    z=lp[i,q]
    v=(np.exp(z[:,8])-np.exp(z[:,7]))/.44
    out={'all':float(kl.mean()),'returns':float(kl[i,meta['rec'][3]].mean())}
    for a in range(3,8):
        mask=h==a
        # Joint regression handles chance correlation in the evaluation sample.
        A=np.stack([T,L,np.ones_like(T)],1)[mask]
        gain=np.linalg.lstsq(A,v[mask],rcond=None)[0]
        out[a]=[float(gain[0]),float(gain[1]),float(kl[i,q][mask].mean())]
    return out


def train(gid,seed,kind,steps,out,device='cuda',d=96,depth=4):
    torch.manual_seed(seed)
    g=Grammar(gid,kind)
    model=Model(g,d,depth,4).to(device)
    cuda=device=='cuda'
    lr=torch.tensor(.0015,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.98),fused=cuda,capturable=cuda)
    rng=np.random.default_rng(seed+907)
    seq,ref,meta=g.draw(np.random.default_rng(815),4000 if cuda else 100,True)
    ex=torch.as_tensor(seq[:,:-1],device=device)
    graph=None
    def update(z):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(z[:,:-1]).reshape(-1,9),z[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    record={}
    for s in range(steps+1):
        if s in [0,100,250,500,750,1000,1500,2000,3000,4000,6000,8000,12000,16000,24000,steps]:
            with torch.no_grad():
                logits=torch.cat([model(x) for x in ex.split(256)])
                lp=logits.cpu().double().log_softmax(-1).numpy()
                record[s]=m=stats(g,meta,ref,lp)
                print(s,round(m['all'],2),[np.round(m[j][:2],3).tolist() for j in range(3,8)],round(time.monotonic()-start,1),flush=True)
                if s in (1000,4000,steps):
                    torch.save(model.state_dict(),out/f'{s}.pt')
        if s==steps:
            break
        lr.fill_(.0015*min(1,(s+1)/300)*(.5+.5*math.cos(math.pi*s/steps)))
        if s%32==0:
            samples=torch.as_tensor(g.draw(rng,80*32),device=device).split(80)
        z=samples[s%32]
        if not cuda or s<8:
            update(z)
        else:
            if graph is None:
                static=z.clone()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update(static)
            static.copy_(z)
            graph.replay()
    (out/'stats.json').write_text(json.dumps(dict(g=gid,seed=seed,kind=kind,steps=steps,d=d,depth=depth,table=g.table.tolist(),records=record),allow_nan=False))

if __name__=='__main__':
    gid,seed,kind,steps,out=sys.argv[1:]
    with torch.cuda.stream(torch.cuda.Stream()):
        train(int(gid),int(seed),kind,int(steps),Path(out))
    torch.cuda.synchronize()
