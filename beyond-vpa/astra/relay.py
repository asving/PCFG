"""Where does evidence older than the last w reads cross into the suffix?
Run python relay.py cluster/out/hid*_12000.pt. Hidden cues only.
"""
import argparse
import math
import numpy as np
import torch
from torch.nn import functional as F
from cluster.turn import sample, filter_laws, network

torch.set_num_threads(2)


def bridge(src, suffix, k, noise):
    """P(J_cut | source, recent colours). No older colours observed."""
    n = src.shape[1]
    cut = n-1-suffix.shape[1]
    # At t=n-1 any address in [0,n) is possible. Recursing one
    # read back removes the last possible starting address.
    b = np.ones_like(src, dtype=float)
    for y in suffix[:, ::-1].T:
        b = .5*(b[:,:-1]+b[:,1:])
        b *= noise/k + (1-noise)*(src[:,:b.shape[1]] == y[:,None])
    b *= [math.comb(cut,j)*.5**cut for j in range(cut+1)]
    return b/b.sum(1,keepdims=True)


def pairs(rng, count, n, k, noise, fifo, w):
    x, y, src, cue = sample(rng,count,n,k,noise,False,fifo)
    cut = n-1-w
    weights = bridge(src, y[:,cut:-1], k, noise)
    j = (rng.random((count,1)) > weights.cumsum(1)).sum(1).clip(max=cut)
    # Given the total, earlier actions are a uniform bit string of that weight.
    ranks = rng.random((count,cut)).argsort(1)
    bits = ranks < j[:,None]
    assert np.array_equal(bits.sum(1),j)
    addr = bits.cumsum(1)-bits
    alt = y.copy()
    alt[:,:cut] = np.where(rng.random(addr.shape) < noise, rng.integers(k,size=addr.shape),
                           np.take_along_axis(src,addr,1))
    xx = x.copy()
    xx[:,n+1:n+1+cut] = k+1+2*alt[:,:cut]+cue[:,:cut]
    assert np.array_equal(xx[:,-w:], x[:,-w:])
    laws, post, _ = filter_laws(np.tile(src,(2,1)),np.tile(cue,(2,1)),
                                np.concatenate([y,alt]),k,noise,False,(w,))
    assert np.allclose(laws[w][:count,-1],laws[w][count:,-1])
    prob = laws['bayes'][:,-1].reshape(2,count,k)
    v = post[:,-1].reshape(2,count,n)
    mean = v @ np.arange(n)
    var = v @ np.arange(n)**2 - mean**2
    targets = np.concatenate([mean[...,None],var[...,None],v],axis=2)
    return np.stack([x,xx]), prob[1]-prob[0], targets[1]-targets[0], prob[0]-laws[w][:count,-1]


def verify():
    """Exhaustively sum the latent paths on small binary sources and suffixes."""
    from itertools import product
    n, w = 6, 2
    cut = n-1-w
    u = np.array(list(product(range(2),repeat=n+w)))
    src, suffix = u[:,:n],u[:,n:]
    exact = np.zeros((len(u),cut+1))
    for a in product(range(2),repeat=n-1):
        addr = np.cumsum(a)-a
        likelihood = np.prod(.1+.8*(src[:,addr[cut:]] == suffix),axis=1)
        exact[:,sum(a[:cut])] += likelihood
    exact /= exact.sum(1,keepdims=True)
    err = np.abs(bridge(src,suffix,2,.2)-exact).max()
    print('bridge vs enumeration',len(u),'cases, max error',err)
    assert err < 1e-12


def ratio(a,b):
    # SE for ratio of means over independent pairs.
    z = a.mean()/b.mean()
    se = (a-z*b).std(ddof=1)/np.sqrt(len(a))/b.mean()
    return f'{z:.3f}({se:.3f})'


def r2(x,y):
    # Zero intercept by exchangeability. Split by pair, common penalty.
    m = 2*len(x)//3
    x = x.astype(float)
    scale = np.sqrt((x[:m]**2).mean())
    if not scale:
        return np.zeros(3)
    x /= scale
    weights = np.linalg.solve(x[:m].T @ x[:m]+.001*m*np.eye(x.shape[1]),x[:m].T @ y[:m])
    def ss(t):
        return np.array([(t[:,0]**2).sum(), (t[:,1]**2).sum(), (t[:,2:]**2).sum()])
    return 1-ss(x[m:] @ weights-y[m:])/ss(y[m:])


def qkv(block,h,heads):
    b,t,d = h.shape
    return block.qkv(h).reshape(b,t,3,heads,d//heads).permute(2,0,3,1,4)


def finish(block,h,q,k,v,mask=None):
    a = F.scaled_dot_product_attention(q,k.contiguous(),v.contiguous(),attn_mask=mask)
    u = h+block.out(a.transpose(1,2).reshape(h.shape))
    return u+block.mlp(u)


@torch.no_grad()
def patch(model, xx, heads, w, check):
    # x[0] and x[1] share all tokens except the first n-1-w read colours.
    b = xx.shape[1]
    h = model.tok(xx.flatten(0,1))+model.pos.weight
    states = [h]
    for layer in model.blocks:
        states.append(layer(states[-1]))
    def law(u):
        return model.readout(u[:,-1]).softmax(-1)
    a, z = law(states[-1]).chunk(2)
    delta = [(u[b:,-1]-u[:b,-1]) for u in states[1:]]
    if check:
        for u in states:
            assert torch.allclose(u[:b,:xx.shape[-1]//2+1],u[b:,:xx.shape[-1]//2+1],atol=1e-5)
    # Each final-block group comes from either A or B. Source and TURN
    # are identical by causality. Only the final query must be computed.
    layer = model.blocks[-1]
    q,k,v = qkv(layer,states[-2],heads)
    outputs = {}
    groups = torch.tensor([1]*(h.shape[1]-w)+[2]*(w-1)+[4])
    for mask in range(8):
        which = ((mask & groups)>0)[None,None,:,None]
        query = slice(b,None) if mask & 4 else slice(None,b)
        keys = torch.where(which,k[b:],k[:b])
        values = torch.where(which,v[b:],v[:b])
        out = finish(layer, states[-2][query,-1:], q[query,:,-1:], keys, values)
        outputs[mask] = law(out)
    if check:
        assert torch.allclose(a,outputs[0],atol=1e-5) and torch.allclose(z,outputs[7],atol=1e-5)

    # Symmetric A/B paired contrasts, not just sufficiency in one direction.
    def effect(mask):
        return .5*((outputs[mask]-a)+(z-outputs[7-mask]))
    shap = []
    for bit in (1,2,4):
        shap.append(sum((outputs[m|bit]-outputs[m])/(3*math.comb(2,bin(m).count('1')))
                        for m in range(8) if not m & bit))
    assert torch.allclose(sum(shap),z-a,atol=1e-5)

    # Swap the last w states between A and B at each cut. Cache the old
    # prefix from the recipient, which causal attention leaves unchanged.
    causal = torch.ones(w,h.shape[1],dtype=torch.bool).tril(h.shape[1]-w)
    early = [qkv(block,u[:,:-w],heads)[1:] for block,u in zip(model.blocks,states)]
    cuts = {}
    for cut in range(1,len(model.blocks)):
        u = states[cut][:,-w:].roll(b,0)
        for i in range(cut,len(model.blocks)):
            layer = model.blocks[i]
            q,k,v = qkv(layer,u,heads)
            u = finish(layer,u,q,torch.cat([early[i][0],k],2),torch.cat([early[i][1],v],2),causal)
        az, za = law(u).chunk(2)
        cuts[f'cut{cut}'] = .5*((az-a)+(z-za))
        if check:
            ref = torch.cat([states[cut][:,:-w],states[cut][:,-w:].roll(b,0)],1)
            assert torch.allclose(law(model.blocks[cut:](ref)),law(u),atol=2e-5)
    assert torch.allclose(cuts[f'cut{len(model.blocks)-1}'],effect(6),atol=2e-5)
    vals = dict(full=z-a,**cuts,old=shap[0],middle=shap[1],current=shap[2])
    return {name:t.numpy() for name,t in vals.items()}, torch.stack(delta,1).numpy()


def run(paths,count,w):
    key = None
    for path in paths:
        s = torch.load(path,weights_only=True,map_location='cpu')
        assert not s['visible']
        n,k,d,l,heads = s['cfg']
        spec = (n,k,s['args']['noise'],s['args']['fifo'],w)
        assert 1 < w < n-1 and l >= 2
        if key != spec:
            key = spec
            rng = np.random.default_rng(62521)
            blocks = [pairs(rng,min(128,count-i),*spec) for i in range(0,count,128)]
            xx = torch.from_numpy(np.concatenate([row[0] for row in blocks],1))
            p,targets,dev = [np.concatenate(t) for t in list(zip(*blocks))[1:]]
            norm = (p*p).sum(1)
            print('n k noise fifo suffix',spec,'N',len(p),'pair change RMS',np.sqrt(norm.mean()),
                  'second-moment ratio (expect 1)',ratio(norm,2*(dev*dev).sum(1)))
        model = network(*s['cfg'])
        model.load_state_dict(s['model'])
        model.eval()
        results = [patch(model,xx[:,i:i+64],heads,w,i==0) for i in range(0,count,64)]
        vals = {name:np.concatenate([r[0][name] for r in results]) for name in results[0][0]}
        residual = np.concatenate([r[1] for r in results])
        align = {name:(v*p).sum(1) for name,v in vals.items()}
        print(path,'gain',ratio(align['full'],norm))
        print('  suffix share',' '.join(name+' '+ratio(y,align['full']) for name,y in align.items() if name.startswith('cut')))
        print('  last block Shapley',' '.join(name+' '+ratio(align[name],align['full']) for name in ('old','middle','current')))
        scores = np.stack([r2(residual[:,i],targets) for i in range(l)])
        for label,col in zip(('mean','variance','posterior'),scores.T):
            print('  query delta R2',label,' '.join(f'{v:.3f}' for v in col))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('paths',nargs='*')
    ap.add_argument('--pairs',type=int,default=2048)
    ap.add_argument('--suffix',type=int,default=8)
    args = ap.parse_args()
    verify()
    run(args.paths,args.pairs,args.suffix)
