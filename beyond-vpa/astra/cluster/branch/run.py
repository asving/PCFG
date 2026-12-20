"""Small causal LM for two beyond-VPA families. Python + PyTorch + NumPy."""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
if __package__:
    from .processes import Turns, Branch
else:
    from processes import Turns, Branch

torch.set_num_threads(2)
MODES = ('visible','partial','blind','fixed','known','hidden')


def process(mode,grammar):
    if mode in MODES[:3]:
        return Turns(accuracy={'visible':1.,'partial':.8,'blind':.5}[mode])
    return Branch(mode,grammar=grammar)


class Block(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d))
        self.out = nn.Linear(d,d)
        self.mlp = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))

    def forward(self,x):
        b,t,d = x.shape
        q,k,v = self.qkv(x).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        h = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x+self.out(h.transpose(1,2).reshape(b,t,d))
        return x+self.mlp(x)


class Model(nn.Module):
    def __init__(self,p,d,layers,heads):
        super().__init__()
        self.offset = p.offset
        self.tok = nn.Embedding(p.vocab,d)
        self.pos = nn.Embedding(p.t+p.offset,d)
        self.blocks = nn.Sequential(*[Block(d,heads) for _ in range(layers)])
        self.readout = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,p.k))

    def forward(self,x):
        return self.readout(self.blocks(self.tok(x)+self.pos.weight)[:,self.offset:])


def laws(p,x,windows):
    chunks = [p.laws(x[i:i+64],windows) for i in range(0,len(x),64)]
    return {k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]}


def loglaw(p):
    return np.log(p.clip(min=1e-300))


def report(z):
    return [round(float(a.mean()),4) for a in (z,z[:,z.shape[1]//2:],z[:,-1])]


def scores(p,lp):
    return report(1000*(p*(loglaw(p)-lp)).sum(-1))


def design(mode,grammar,count):
    p = process(mode,grammar)
    x,y = p.sample(np.random.default_rng(815),count)
    r = laws(p,x,(0,1,2,4,8))
    bayes = r.pop('bayes')
    assert np.all(np.take_along_axis(bayes,y[...,None],-1)>0)
    print(mode,grammar,'N',count,'columns all / late / last in mnat')
    print('entropy',report(-1000*(bayes*loglaw(bayes)).sum(-1)))
    print('uniform',scores(bayes,-np.log(p.k)))
    for w,q in r.items():
        assert (q[bayes>0]>0).all()
        print('window',w,scores(bayes,loglaw(q)))
    if mode=='known':
        # The hidden model's law ignores the outline, even if supplied with the true one.
        h = laws(process('hidden',grammar),x,())['bayes']
        print('value of true outline',scores(bayes,loglaw(h)))
    if mode in ('fixed','known'):
        # On any known tree, disjoint child pairs give a unique derivation.
        surprise = -np.log(np.take_along_axis(bayes,y[...,None],-1)).sum(1)
        assert np.allclose(surprise,np.log(p.k)+(p.t-1)*np.log(p.m))


def train(args,mode):
    p = process(mode,args.grammar)
    torch.manual_seed(args.seed)
    model = Model(p,args.d,args.layers,args.heads).to(args.device)
    cuda = args.device.startswith('cuda')
    lr = torch.tensor(args.lr,device=args.device) if cuda else args.lr
    opt = torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.98),fused=cuda,capturable=cuda)
    graph = None
    def update(xb,yb):
        opt.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = F.cross_entropy(logits.flatten(0,1),yb.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    out = Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    name = f'{mode}_g{args.grammar}_L{args.layers}_d{args.d}_s{args.seed}'
    print(name,json.dumps(vars(args)),flush=True)
    x,y = p.sample(np.random.default_rng(818),args.eval_seqs)
    ref = laws(p,x,())['bayes']
    assert np.all(np.take_along_axis(ref,y[...,None],-1)>0)
    ex = torch.as_tensor(x,device=args.device)
    rng = np.random.default_rng(args.seed+40)
    start = time.monotonic()
    print('step KL_all KL_late KL_last seconds')
    for s in range(args.steps+1):
        if s%args.every==0 or s in args.save or s==args.steps:
            with torch.no_grad():
                logits = torch.cat([model(xb) for xb in ex.split(128)])
                metric = scores(ref,logits.cpu().double().log_softmax(-1).numpy())
                assert np.isfinite(metric).all()
                print(s,*metric,round(time.monotonic()-start,1),flush=True)
                if s==args.steps or s in args.save:
                    torch.save(dict(args=vars(args),mode=mode,step=s,model=model.state_dict()),out/f'{name}_{s}.pt')
        if s==args.steps:
            break
        rate = args.lr*min(1,(s+1)/min(500,args.steps/10))*(.5+.5*math.cos(math.pi*s/args.steps))
        if cuda:
            lr.fill_(rate)
        else:
            opt.param_groups[0]['lr'] = rate
        # Amortize tree generation without reusing any training samples.
        if s%32==0:
            inputs,targets = p.sample(rng,args.batch*32)
            inputs = torch.as_tensor(inputs,device=args.device)
            targets = torch.as_tensor(targets,device=args.device)
        off = (s%32)*args.batch
        xb,yb = inputs[off:off+args.batch],targets[off:off+args.batch]
        if not cuda or args.eager or s<8:
            update(xb,yb)
        else:
            if graph is None:
                sx,sy = xb.clone(),yb.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update(sx,sy)
            sx.copy_(xb)
            sy.copy_(yb)
            graph.replay()


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode',choices=MODES+('all',),default='all')
    ap.add_argument('--device',default='cpu')
    ap.add_argument('--out',default='runs/branch')
    ap.add_argument('--design',action='store_true')
    ap.add_argument('--eager',action='store_true')
    ap.add_argument('--save',nargs='*',type=int,default=[])
    ap.add_argument('--lr',type=float,default=.002)
    for k,v in dict(steps=1500,batch=32,d=64,layers=3,heads=4,grammar=0,seed=0,eval_seqs=512,every=250).items():
        ap.add_argument('--'+k,type=int,default=v)
    args = ap.parse_args()
    for mode in MODES if args.mode=='all' else [args.mode]:
        if args.design:
            design(mode,args.grammar,args.eval_seqs)
        else:
            if args.device.startswith('cuda'):
                with torch.cuda.stream(torch.cuda.Stream()):
                    train(args,mode)
                torch.cuda.synchronize()
            else:
                train(args,mode)
