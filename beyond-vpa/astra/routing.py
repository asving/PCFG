"""Last-block intervention on the conditional pairs from relay.py.
Split residual, within-source attention, source mass, and non-source read.
"""
import argparse
import math
import numpy as np
import torch
from relay import pairs, qkv, r2, ratio
from cluster.turn import network


@torch.no_grad()
def intervene(model, xx, heads, check):
    n = xx.shape[-1]//2
    x = xx.flatten(0,1)
    h = model.blocks[:-1](model.tok(x)+model.pos.weight)
    layer = model.blocks[-1]
    q,k,v = qkv(layer,h,heads)
    score = (q[:,:,-1:] @ k.transpose(-1,-2)) / math.sqrt(k.shape[-1])
    sr = score[:,:,:,:n].softmax(-1) @ v[:,:,:n]
    other = score[:,:,:,n:].softmax(-1) @ v[:,:,n:]
    mass = score.softmax(-1)[:,:,:,:n].sum(-1, keepdim=True)
    b = xx.shape[1]
    if check:
        assert torch.allclose(h[:b,:n],h[b:,:n],atol=1e-5)
    groups = [u.chunk(2) for u in (h[:,-1],sr,mass,other)]
    out = {}
    for mask in range(16):
        res,src,m,rest = (g[(mask>>i)&1] for i,g in enumerate(groups))
        u = res+layer.out((m*src+(1-m)*rest).reshape(b,-1))
        out[mask] = model.readout(u+layer.mlp(u)).softmax(-1)
    if check:
        ref = model.readout(layer(h)[:,-1]).softmax(-1)
        assert torch.allclose(torch.cat([out[0],out[15]]),ref,atol=2e-5)
    vals = {'full':out[15]-out[0]}
    for i,name in enumerate(('residual','source','mass','other')):
        bit = 1<<i
        vals[name] = sum((out[m|bit]-out[m])/(4*math.comb(3,bin(m).count('1')))
                         for m in range(16) if not m & bit)
    vals['source_only'] = .5*(out[2]-out[0]+out[15]-out[13])
    return {name:u.numpy() for name,u in vals.items()}


@torch.no_grad()
def control(model,xx):
    x = xx.flatten(0,1)
    u = model.blocks[:-1](model.tok(x)+model.pos.weight)
    a,z = u[:,-1].chunk(2)
    return (z-a).numpy()


def run(paths,count,w):
    key = None
    for path in paths:
        s = torch.load(path,weights_only=True,map_location='cpu')
        assert not s['visible']
        n,k,d,l,heads = s['cfg']
        spec = (n,k,s['args']['noise'],s['args']['fifo'],w)
        if key != spec:
            key = spec
            rng = np.random.default_rng(62521)
            blocks = [pairs(rng,min(128,count-i),*spec) for i in range(0,count,128)]
            xx = torch.from_numpy(np.concatenate([row[0] for row in blocks],1))
            p,targets = [np.concatenate(t) for t in list(zip(*blocks))[1:3]]
            print('n k noise fifo suffix',spec,'N',len(p))
        torch.manual_seed(s['args']['seed'])
        model = network(*s['cfg']).eval()
        blank = np.concatenate([control(model,x) for x in xx.split(64,dim=1)])
        print(path,'init R2 mean/variance/posterior',r2(blank,targets).round(3))
        model.load_state_dict(s['model'])
        results = [intervene(model,x,heads,i==0) for i,x in enumerate(xx.split(64,dim=1))]
        align = {name:(np.concatenate([r[name] for r in results])*p).sum(1) for name in results[0]}
        print('  shares', ' '.join(name+' '+ratio(y,align['full']) for name,y in align.items() if name!='full'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('paths',nargs='+')
    ap.add_argument('--pairs',type=int,default=4096)
    ap.add_argument('--suffix',type=int,default=8)
    args = ap.parse_args()
    run(args.paths,args.pairs,args.suffix)
