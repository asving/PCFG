"""Independent exact checks for each new process, including suffix observers."""
from collections import defaultdict
from functools import lru_cache
import numpy as np
from cluster.branch.processes import Branch, Turns


def walk(p):
    # Enumerate actions, stored letters, noisy returns and bit flips.
    rows = defaultdict(float)
    def visit(stack,tokens,weight):
        if len(tokens)==p.t:
            rows[tokens]+=weight
            return
        for up in (0,1):
            pu = (1 if up else 0) if not stack else ((0 if up else 1) if len(stack)==p.cap else .5)
            if not pu:
                continue
            for y in range(p.k):
                py = 1/p.k if up else p.noise/p.k+(1-p.noise)*(stack[-1]==y)
                for bit in (0,1):
                    prob = weight*pu*py*(p.accuracy if bit==up else 1-p.accuracy)
                    if prob:
                        visit(stack+(y,) if up else stack[:-1],tokens+(2*y+bit,),prob)
    visit((),(),1.)
    a = np.array(list(rows))
    return np.column_stack([np.full(len(a),2*p.k),a[:,:-1]]),a//2,np.array(list(rows.values()))


def branches(p):
    @lru_cache(None)
    def expand(k,n):
        if n==1:
            return [((k,),(),1.)]
        splits = [n//2] if p.mode=='fixed' else list(range(1,n))
        return [(l+r,lo+(n,)+ro,pl*pr/(len(splits)*p.m))
                for i in splits for a,b in p.rules[int(np.ceil(np.log2(n)))-1,k]
                for l,lo,pl in expand(a,i) for r,ro,pr in expand(b,n-i)]
    rows = defaultdict(float)
    for k in range(p.k):
        for y,outline,prob in expand(k,p.t):
            rows[y,outline if p.mode=='known' else (2,)*(p.t-1)] += prob/p.k
    y,o = (np.array(z) for z in zip(*rows))
    return np.column_stack([o+p.k-2,np.full(len(y),p.k+p.t-1),y[:,:-1]]),y,np.array(list(rows.values()))


def compare(p,rows):
    x,y,weight = rows
    assert abs(weight.sum()-1)<1e-12
    worst = 0.
    for size,law in p.laws(x,windows=(0,1,2)).items():
        w = p.t if size=='bayes' else size
        for t in range(p.t):
            key = np.column_stack([x[:,:p.offset],x[:,p.offset+1+max(0,t-w):p.offset+1+t]])
            _,idx = np.unique(key,axis=0,return_inverse=True) if key.shape[1] else (0,np.zeros(len(y),int))
            idx = idx.ravel()
            mass = np.zeros((idx.max()+1,p.k))
            np.add.at(mass,(idx,y[:,t]),weight)
            exact = mass/mass.sum(1,keepdims=True)
            worst = max(worst,np.max(abs(law[:,t]-exact[idx])))
    assert worst<1e-12
    print(getattr(p,'mode','turns'),getattr(p,'accuracy',''),len(y),'strings or (string,outline) cases, max error',worst)


if __name__=='__main__':
    for a in (.5,.8,1.):
        p = Turns(t=5,k=2,cap=2,accuracy=a)
        compare(p,walk(p))
    for mode in ('fixed','known','hidden'):
        p = Branch(mode,t=4)
        compare(p,branches(p))
    # Null grammar. Every label has a uniform choice over all child pairs.
    p = Branch('hidden',t=8)
    p.m = p.k**2
    p.rules = np.tile(np.array([(i,j) for i in range(p.k) for j in range(p.k)]),(3,p.k,1,1))
    x,_ = p.sample(np.random.default_rng(42),64)
    assert np.allclose(p.laws(x)['bayes'],1/p.k)
    print('uniform-child null passed')
    for configs in ([Turns(accuracy=a) for a in (.5,.8,1)], [Branch(m) for m in ('known','hidden')]):
        samples = [p.sample(np.random.default_rng(17),128) for p in configs]
        assert all(np.array_equal(y,samples[0][1]) for x,y in samples)
        for (x,y),p in zip(samples,configs):
            prob = p.laws(x)['bayes']
            assert np.all(np.take_along_axis(prob,y[...,None],-1)>0)
            assert np.allclose(prob.sum(-1),1)
    print('matched colours, normalized laws and positive sampled outcomes OK')
    # Cross-check the balanced control against the neighbouring RHM implementation.
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent/'../../../circuit-race/rhm'))
    from rhm_race import Grammar
    from cluster.branch.run import Model, MODES, process, laws
    import torch
    worst = 0.
    for seed in range(3):
        p = Branch('fixed',grammar=seed)
        ref = Grammar(4,4,2,0.,seed)
        assert np.array_equal(p.rules[::-1],ref.rules)
        x,y = p.sample(np.random.default_rng(42),128)
        pred = laws(p,x,(0,1,3,7))
        for level in range(5):
            obs = 2**level-1 if level<4 else 'bayes'
            worst = max(worst,abs(pred[obs][:,-1]-ref.posterior_last(y,level)).max())
    assert worst<1e-12
    print('rhm_race.Grammar rules and 5 last-leaf observers, seeds 0/1/2, max error',worst)
    torch.manual_seed(0)
    with torch.no_grad():
        for mode in MODES:
            p = process(mode,0)
            x,y = p.sample(np.random.default_rng(98),8)
            prev = x[:,p.offset+1:]
            assert np.array_equal(prev if p.offset else prev//2,y[:,:-1])
            model = Model(p,32,2,4).eval()
            z = torch.from_numpy(x)
            ref = model(z)
            for i in range(p.t-1):
                u = z.clone()
                u[:,p.offset+i+1:] = (u[:,p.offset+i+1:]+1)%p.vocab
                torch.testing.assert_close(ref[:,:i+1],model(u)[:,:i+1],rtol=0,atol=1e-6)
    print('all query shifts and causal masks passed')
    for mode in ('fixed','known'):
        p = Branch(mode,t=8)
        x,y = p.sample(np.random.default_rng(413),64)
        levels = range(1,p.t)
        res = p.laws(x,range(p.t),levels)
        # Reconstruct each path from the root, compare with the appropriate suffix law.
        for b in range(len(x)):
            sizes = x[b,:p.offset]-p.k+2
            for t in range(p.t):
                lo,hi,starts = 0,p.t,[]
                while hi-lo>1:
                    starts.append(lo)
                    split = (lo+hi)//2 if mode=='fixed' else lo+1+sizes[lo:hi-1].argmax()
                    if split<=t:
                        lo = split
                    else:
                        hi = split
                for j in levels:
                    width = t-(starts[-j] if j<=len(starts) else 0)
                    assert np.allclose(res[f'up{j}'][b,t],res[width][b,t])
    print('ancestor windows vs independent root-down paths and suffix laws passed')
