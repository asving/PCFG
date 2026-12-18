"""Swap only the within-source read, at either of the last two blocks."""
import sys
import torch
import numpy as np
from cluster.turn import network
from relay import pairs, qkv, ratio


@torch.no_grad()
def replay(model,xx,heads,w):
    n,b = model.pos.num_embeddings//2,xx.shape[1]
    t = xx.shape[-1]
    assert n+w <= t <= 2*n
    x = xx.flatten(0,1)
    h = model.blocks[:-2](model.tok(x)+model.pos.weight[:t])
    causal = torch.ones(w,t,dtype=torch.bool).tril(t-w)
    changes = {}
    for step,layer in enumerate(model.blocks[-2:]):
        q,k,v = qkv(layer,h,heads)
        score = (q[:,:,-w:] @ k.transpose(-1,-2)) / (k.shape[-1]**.5)
        score = score.masked_fill(~causal,-torch.inf)
        att = score.softmax(-1)
        src = score[:,:,:,:n].softmax(-1) @ v[:,:,:n]
        # All source keys and values are shared. Equivalent to swapping
        # conditional source attention within each head and each query.
        diff = att[:,:,:,:n].sum(-1,keepdim=True)*(src.roll(b,0)-src)
        clean = att @ v
        def update(a):
            u = h[:,-w:]+layer.out(a.transpose(1,2).reshape(2*b,w,-1))
            return u+layer.mlp(u)
        original = layer(h)
        assert torch.allclose(update(clean),original[:,-w:],atol=2e-5,rtol=1e-5)
        for group in (['all','current','middle'] if step==0 else ['all']):
            replace = diff.clone()
            if group=='current':
                replace[:,:,:-1] = 0
            elif group=='middle':
                replace[:,:,-1] = 0
            u = update(clean+replace)
            if step==0:
                u = torch.cat([original[:,:-w],u],1)
                u = model.blocks[-1](u)
            changes[('penultimate_' if step==0 else 'last_')+group] = model.readout(u[:,-1]).softmax(-1)
        h = original
    base = model.readout(h[:,-1]).softmax(-1)
    def contrast(x):
        a,z = x.chunk(2)
        return (a-z).numpy()
    return {'full':-contrast(base),**{name:.5*contrast(val-base) for name,val in changes.items()}}


if __name__ == '__main__':
    rng = np.random.default_rng(62521)
    blocks = [pairs(rng,128,32,4,.1,False,8) for _ in range(16)]
    xx = torch.from_numpy(np.concatenate([row[0] for row in blocks],1))
    p = np.concatenate([row[1] for row in blocks])
    print('n=32 suffix=8 N=',len(p))
    for path in sys.argv[1:]:
        s = torch.load(path,weights_only=True,map_location='cpu')
        assert not s['visible'] and not s['args']['fifo'] and s['args']['noise']==.1 and s['cfg'][:2]==(32,4)
        model = network(*s['cfg']).eval()
        model.load_state_dict(s['model'])
        results = [replay(model,x,s['cfg'][-1],8) for x in xx.split(64,dim=1)]
        align = {name:(np.concatenate([r[name] for r in results])*p).sum(1) for name in results[0]}
        print(path,' '.join(name+' '+ratio(y,align['full']) for name,y in align.items() if name!='full'))
