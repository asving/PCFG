"""Simultaneous tag and label retrieval on bracketed trees."""
import sys
import time
import numpy as np
import torch
from pathlib import Path
if 'Branch' not in globals():
    from cluster.branch.run import Branch,Model,F


class Joint:
    k,vocab,offset,t = 8,9,0,46

    def __init__(self,fixed,grammar=0):
        self.rules = Branch(grammar=grammar).rules
        self.fixed = fixed

    def sample(self,b,rng):
        rows = np.arange(b)
        jobs = np.zeros((b,16,3),int)
        jobs[:,0,1] = 16
        jobs[:,0,2] = rng.integers(4,size=b)
        height = np.ones(b,int)
        x = np.full((b,self.t),-1)
        ans = np.full((b,self.t,2),-1)
        size = np.zeros_like(x)
        splits = rng.random((31,b))
        tags = rng.integers(4,size=(31,b))
        draws = rng.integers(2,size=(31,b))
        scales = np.array([max(0,(i-1).bit_length()-1) for i in range(17)])
        for k in range(31):
            height -= 1
            start,n,a = jobs[rows,height].T
            leaf = n==1
            x[rows[leaf],start[leaf]] = a[leaf]
            j = rows[~leaf]
            s,l,h = start[j],n[j],height[j]
            split = l//2 if self.fixed else 1+((l-1)*splits[k,j]).astype(int)
            left,right = self.rules[scales[l],a[j],draws[k,j]].T
            jobs[j,h] = np.stack([s+3*split-1,l-split,right],1)
            jobs[j,h+1] = np.stack([s+1,split,left],1)
            height[j] += 2
            end = s+3*l-3
            x[j,s],x[j,end] = tags[k,j]+4,8
            ans[j,end,0],ans[j,end,1] = tags[k,j],a[j]
            size[j,end] = l
        assert (x>=0).all() and ((x==8).sum(1)==15).all()
        return x,ans,size

    def check(self,x,ans,size):
        # Independent bottom-up decoder using only tokens through each close.
        inv = [{tuple(pair):a for a,r in enumerate(level) for pair in r} for level in self.rules]
        heights = np.zeros_like(x)
        for i,row in enumerate(x):
            stack = []
            for t,token in enumerate(row):
                if token<4:
                    stack.append((1,token,0))
                elif token<8:
                    stack.append(token-4)
                else:
                    n2,b,h2 = stack.pop()
                    n1,a,h1 = stack.pop()
                    tag = stack.pop()
                    n = n1+n2
                    label = inv[(n-1).bit_length()-1][a,b]
                    assert n==size[i,t] and (tag,label)==tuple(ans[i,t])
                    heights[i,t] = max(h1,h2)+1
                    stack.append((n,label,heights[i,t]))
            assert len(stack)==1 and stack[0][0]==16
        return heights


def cells(size,h):
    yield 'all',size>0
    for i in (2,4,8,16):
        yield 'span'+str(i),size==i
    for i in range(1,9):
        yield 'h'+str(i),h==i
    for i in (4,5,6,7,8):
        yield 'root'+str(i),(size==16)&(h==i)
    for i in (2,3):
        yield 'quartet'+str(i),(size==4)&(h==i)


def assess(model,p,n,seed):
    x,y,size = p.sample(n,np.random.default_rng(seed))
    h = p.check(x,y,size)
    xt,yt = torch.from_numpy(x),torch.from_numpy(y)
    groups = [(key,mask) for key,mask in cells(size,h) if mask.sum()>=50]
    @torch.no_grad()
    def report(step):
        z = torch.cat([model(xb) for xb in xt.split(64)]).reshape(n,p.t,2,4)
        loss = F.cross_entropy(z.flatten(0,2),yt.flatten(),ignore_index=-1,reduction='none').reshape(yt.shape).numpy()
        err = (z.argmax(-1)!=yt).numpy()
        for key,mask in groups:
            print(step,key,int(mask.sum()),*np.round(loss[mask].mean(0)*1000,3),*np.round(err[mask].mean(0),5))
        sys.stdout.flush()
    return report


def fit(fixed,seed,steps,out):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    p = Joint(fixed)
    rng = np.random.default_rng(501+seed)
    model = Model(p,64,4,4)
    opt = torch.optim.AdamW(model.parameters(),lr=.002,betas=(.9,.98))
    report = assess(model,p,1024,313)
    print('step group count tag_mnat label_mnat tag_error label_error')
    start = time.monotonic()
    for step in range(steps+1):
        if step in (0,100,250,500,750,1000,1500,2000,3000,4000,steps):
            report(step)
            print('time',step,round(time.monotonic()-start,1),flush=True)
            if step in (500,1500,steps):
                torch.save(model.state_dict(),out/f'{int(fixed)}_{seed}_{step}.pt')
        if step==steps:
            break
        if step%32==0:
            x,y,_ = p.sample(32*32,rng)
            xs,ys = torch.from_numpy(x).split(32),torch.from_numpy(y).split(32)
        opt.param_groups[0]['lr'] = .002*min(1,(step+1)/200)*(.5+.5*np.cos(np.pi*step/steps))
        opt.zero_grad(set_to_none=True)
        pred = model(xs[step%32]).reshape(-1,4)
        loss = F.cross_entropy(pred,ys[step%32].flatten(),ignore_index=-1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()


if __name__=='__main__':
    out = Path(sys.argv[4])
    out.mkdir(exist_ok=True,parents=True)
    fit(bool(int(sys.argv[1])),int(sys.argv[2]),int(sys.argv[3]),out)
