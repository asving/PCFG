"""Fresh reference distributions and checkpoint scores. See branch_command.py."""
import sys
import os
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
if 'MODES' not in globals():
    import torch
    import numpy as np
    from cluster.branch.run import MODES, process, Model, loglaw

N = 2048
seed = 91219
shared = Path('/mnt/simplex-shared/pcfg-beyond-vpa')
cache = shared/'branch-reference-91219'

def generate(g):
    previous = None
    for m in (('blind','visible','partial') if g<0 else ('hidden','known','fixed')):
        p = process(m,max(0,g))
        x,y = p.sample(np.random.default_rng(seed),N)
        def chunk(z):
            if m in ('fixed','known'):
                return p.laws(z,(0,4,8),range(1,4 if m=='fixed' else 6))
            return p.laws(z,(0,4,8))
        parts = [chunk(z) for z in np.split(x,N//64)]
        ref = {str(k):np.concatenate([z[k] for z in parts]) for k in parts[0]}
        b = ref['bayes']
        assert np.all(np.take_along_axis(b,y[...,None],-1)>0)
        if m in ('known','fixed'):
            assert np.allclose(-np.log(np.take_along_axis(b,y[...,None],-1)).sum(1),17*np.log(2))
        if m in ('blind','hidden'):
            previous = (y,b,ref['0'])
        elif m!='fixed':
            assert np.array_equal(previous[0],y)
            ref['less'] = previous[1]
            ref['prior'] = previous[2]
        stem = cache/f'{m}{max(0,g)}'
        np.savez(stem.with_suffix('.tmp.npz'),x=x,**ref)
        stem.with_suffix('.tmp.npz').replace(stem.with_suffix('.npz'))
        print('references',m,g,'elapsed',round(time.monotonic()-start,1),flush=True)

if __name__=='__main__' and sys.argv[1]=='refs':
    import time
    start = time.monotonic()
    cache.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(generate,[-1,0,1,2]))


def se(z):
    return [float(z.mean()),float(z.std(ddof=1)/np.sqrt(len(z)))]

def kl(p,lp):
    return 1000*(p*(loglaw(p)-lp)).sum(-1)

def gain_se(q,v,u):
    d = v-u
    num = ((q-u)*d).sum((1,2))
    den = (d*d).sum((1,2))
    b = num.mean()/den.mean()
    return [float(b),se((num-b*den)/den.mean())[1]]

def metrics(m,ref,lp):
    full = ref['bayes']
    loss = kl(full,lp)
    late = np.s_[:,full.shape[1]//2:]
    cost = loss[late].mean(1)
    p = full[late]
    q = np.exp(lp[late])
    r = dict(all=se(loss.mean(1)),late=se(cost),last=se(loss[:,-1]))
    for key in ('0','4','8','less'):
        if key not in ref:
            continue
        v = ref[key][late]
        price = kl(p,loglaw(v)).mean(1)
        r['price'+key] = se(price)
        r['save'+key] = se(price-cost)
        r['gain'+key] = gain_se(q,p,v)
    if m in ('known','fixed'):
        if m=='known':
            r['shape'] = gain_se(q,ref['0'][late],ref['prior'][late])
        levels = ['0']+['up'+str(j) for j in range(1,4 if m=='fixed' else 6)]+['bayes']
        for j,(prev,nxt) in enumerate(zip(levels,levels[1:]),1):
            u,v = ref[prev][late],ref[nxt][late]
            r[f'level{j}'] = gain_se(q,v,u)
            r[f'value{j}'] = se(kl(v,loglaw(u)).mean(1))
            if j<=2:
                width = 2**j
                keep = np.zeros_like(q[:,:,:1],bool)
                for i in range(8,16,width):
                    keep[:,i+width//2-8:i+width-8,0] = True if m=='fixed' else (
                        ref['x'][:,i:i+width-1]-2==([2] if j==1 else [2,4,2])).all(1)[:,None]
                r[f'matched{j}'] = gain_se(q*keep,v*keep,u*keep)
    return r


@torch.inference_mode()
def score(root,out,device,limit):
    out.mkdir(parents=True,exist_ok=True)
    data = {}
    seen = set()
    for _ in range(600):
        for marker in sorted(root.glob('*/*/done.json')):
            if marker in seen:
                continue
            desc = json.loads(marker.read_text())
            f = desc['fit']
            m,g = f['group'],f['grammar']
            key = f'{m}{g}'
            if key not in data:
                fname = cache/(key+'.npz')
                if not fname.exists():
                    continue
                with np.load(fname) as z:
                    data[key] = dict(z)
            ref = data[key]
            x = torch.from_numpy(ref['x']).to(device)
            model = Model(process(m,g),128,f['layers'],4).to(device).eval()
            results = {}
            for file in desc['files']:
                if file.endswith('.pt'):
                    state = torch.load(marker.parent/file,weights_only=True,map_location='cpu')
                    a = state['args']
                    assert (state['mode'],a['grammar'],a['layers'],a['seed'])==(m,g,f['layers'],f['seed'])
                    model.load_state_dict(state['model'])
                    lp = torch.cat([model(z) for z in x.split(128)]).cpu().double().log_softmax(-1).numpy()
                    results[state['step']] = metrics(m,ref,lp)
            assert set(results)=={1500,3000,6000,12000}
            name = m+'_'+marker.parent.name
            (out/(name+'.json')).write_text(json.dumps(results,allow_nan=False))
            print(name,results[12000]['late'],flush=True)
            seen.add(marker)
        if len(seen)>=limit:
            print('complete',len(seen),flush=True)
            return
        time.sleep(5)
    raise RuntimeError('timed out waiting for fits')

if __name__=='__main__' and sys.argv[1]=='score':
    import time
    score(Path('/home/dev/out/branch'),Path('/home/dev/out/measure'),'cuda',int(sys.argv[2]))
