"""Audit and compare the source-context fits. python context_eval.py"""
from pathlib import Path
import json
import numpy as np
import torch
from cluster.source_context.grid import grid
from cluster.source_context.turn import network, kl, sample, filter_laws
from scale import batches, fit_path, Fit
from evidence import mean_se, gain

ROOT = Path('cluster/out/source_context')
R = [0,1,2,4,8,-1]


def audit():
    paths, fits = set(),{}
    for f in grid():
        folder = ROOT/f.name
        marker = folder/'done.json'
        paths.add(marker)
        m = json.loads(marker.read_text())
        assert not m['smoke'] and m['fit']==vars(f)
        assert m['cmd'][3:]==f.command(m['cmd'][m['cmd'].index('--out')+1],'cuda')[3:]
        for name,size in m['files'].items():
            path = folder/name
            assert path.stat().st_size==size and size>0
            paths.add(path)
        log = (folder/'train.txt').read_text().split('seconds\n')[-1].splitlines()
        a = np.array([line.split() for line in log],float)
        assert np.isfinite(a).all() and np.array_equal(a[:,0],np.arange(0,12001,500))
        checkpoints = {int(p.stem.split('_')[-1]):p for p in folder.glob('*.pt')}
        assert set(checkpoints)=={3000,6000,12000}
        fits[f.radius,f.group,f.seed] = (checkpoints[12000],a[-1,3])
    assert paths=={p for p in ROOT.rglob('*') if p.is_file()}
    print('validated',len(fits),'fits and logs,',len(paths),'files')
    return fits


@torch.no_grad()
def main():
    fits = audit()
    for seed in range(3):
        fits[-1,'fifo',seed] = (fit_path(Fit('fifo',seed,2,'hid'),12000),None)
    x,laws = batches(32,'hid')
    p = laws['bayes'][:,16:]
    fifo = x.clone()
    fifo[:,:32] = x[:,:32].flip(1)
    old = np.load('runs/scale_losses.npz')
    scores, vals, errors = {},{},[]
    print('late KL mnat/read (SE), older-evidence gain (SE), N',len(p))
    for (r,order,s),(path,logged) in sorted(fits.items()):
        state = torch.load(path,weights_only=True,map_location='cpu')
        args = state['args']
        assert state['step']==12000 and not state['visible'] and state['cfg']==(32,4,128,2,4)
        assert (args['radius'] if logged is not None else -1)==r
        assert (args['fifo'],args['seed'],args['noise'])==(order=='fifo',s,.1)
        m = network(*state['cfg'],radius=r).eval()
        m.load_state_dict(state['model'])
        mask = m.blocks[0].mask
        if r>=0:
            assert mask.sum(1).tolist()==[min(i+1,r+1) if i<32 else i+1 for i in range(64)]
        else:
            assert mask is None
        def predict(z):
            return torch.cat([m(t)[:,16:] for t in z.split(128)]).double().softmax(-1).numpy()
        if logged is not None:
            xx,y,src,bit = sample(np.random.default_rng(20261),512,32,4,.1,False,args['fifo'])
            pp = filter_laws(src,bit,y,4,.1,False,())[0]['bayes'][:,16:]
            errors.append(abs(kl(pp,predict(torch.as_tensor(xx))).mean()-logged))
        q = predict(fifo if args['fifo'] else x)
        if r==0:
            m.pos.weight[:32].copy_(m.pos.weight[:32].flip(0))
            assert np.max(abs(predict(x)-q))<1e-5
        loss = kl(p,q).mean(1)
        if logged is None:
            assert np.allclose(loss,old[f'fifo_hid_2_{s}_12000'][:,16:].mean(1))
        scores[r,order,s] = loss
        vals[r,order,s] = gain(q,p,laws[8][:,16:])
        if r==0:
            scores[r,'stack',s] = loss
            vals[r,'stack',s] = vals[r,order,s]
        print(r,order,s,mean_se(loss),vals[r,order,s])
    print('max absolute replay discrepancy from rounded 512-sequence logs',max(errors))
    assert max(errors)<.01
    for r in R:
        print('r',r,'fifo minus stack',*[mean_se(scores[r,'fifo',s]-scores[r,'stack',s]) for s in range(3)])
        for order in ['fifo','stack']:
            print(order,'minus full',*[mean_se(scores[r,order,s]-scores[-1,order,s]) for s in range(3)])
    print('matched stack minus original',*[mean_se(scores[-1,'stack',s]-old[f'anchor_hid_2_{s}_12000'][:,16:].mean(1)) for s in range(3)])
    np.savez('runs/context_eval.npz',r=R,
             scores=np.array([[[scores[r,o,s] for s in range(3)] for o in ('fifo','stack')] for r in R]),
             gain=np.array([[[float(vals[r,o,s].split('(')[0]) for s in range(3)] for o in ('fifo','stack')] for r in R]))


if __name__=='__main__':
    main()
