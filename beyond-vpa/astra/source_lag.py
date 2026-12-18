"""Resample one source-to-source edge per source query, only in block one.
Hold queries and all other edges fixed. For matched comparisons, use the same
source queries (logical addresses 4..27) in both presentation orders.
"""
import numpy as np
import torch
from scale import Fit, fit_path, network, kl, mean_se
from cluster.turn import sample, filter_laws
from relay import qkv


@torch.no_grad()
def intervention(model,x,alt):
    n = 32
    h = model.tok(x)+model.pos.weight
    first,last = model.blocks
    u = first(h)
    def predict(a):
        return model.readout(last(a)[:,n:]).double().softmax(-1).numpy()
    yield predict(u)
    q,k,v = qkv(first,h[:,:n],4)
    _,new_k,new_v = qkv(first,model.tok(alt)+model.pos.weight[:n],4)
    i = torch.arange(4,28)
    q = q[:,:,i]
    mask = torch.arange(n)[None,:] > i[:,None]
    score = (q @ k.transpose(-2,-1))/q.shape[-1]**.5
    score.masked_fill_(mask,-torch.inf)
    for lag in (None,1,2,4):
        # Only the key and value on this one edge change. Correct the
        # corresponding term in the matrix product after re-normalizing.
        j = i-(lag or 1)
        vk = new_k if lag else k
        vv = new_v if lag else v
        z = score.clone()
        z[:,:,torch.arange(len(i)),j] = (q*vk[:,:,j]).sum(-1)/q.shape[-1]**.5
        a = z.softmax(-1)
        change = a[:,:,torch.arange(len(i)),j,None]*(vv[:,:,j]-v[:,:,j])
        mix = a @ v + change
        patched = u.clone()
        g = h[:,i]+first.out(mix.transpose(1,2).reshape(len(x),len(i),-1))
        patched[:,i] = g+first.mlp(g)
        if lag is None:
            assert torch.allclose(patched,u,rtol=1e-5,atol=2e-5)
        else:
            yield predict(patched)


def main():
    print('L2 n=32. Late excess increase mnat/read (SE), source queries 4..27, 1024 examples')
    for cue in ('hid','vis'):
        for seed in range(3):
            values = []
            for group in ('anchor','fifo'):
                fifo = group=='fifo'
                state = torch.load(fit_path(Fit(group,seed,2,cue),12000),map_location='cpu',weights_only=True)
                model = network(*state['cfg']).eval()
                model.load_state_dict(state['model'])
                rng = np.random.default_rng(63287)
                rows = []
                for _ in range(16):
                    x,y,src,bit = sample(rng,64,32,4,.1,cue=='vis',fifo)
                    p = filter_laws(src,bit,y,4,.1,cue=='vis',())[0]['bayes']
                    alt = rng.integers(4,size=src.shape)
                    alt = alt if fifo else alt[:,::-1].copy()
                    rows.append(np.stack([kl(p,q)[:,16:].mean(1)
                                for q in intervention(model,torch.as_tensor(x),torch.as_tensor(alt))]))
                losses = np.concatenate(rows,axis=1)
                values.append(losses[1:]-losses[0])
            for name,v in zip(('stack','fifo','fifo-stack'),[*values,values[1]-values[0]]):
                print(cue,seed,name,*[f'lag{d} {mean_se(row)}' for d,row in zip([1,2,4],v)])


if __name__=='__main__':
    main()
