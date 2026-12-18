"""Audit the turn_scale return, run all planned comparisons on paired samples.
python -u scale.py > runs/scale.txt. Values in mnat/read unless noted.
"""
from pathlib import Path
import json
import numpy as np
import torch
from cluster.turn_scale.grid import grid, Fit
from cluster.turn import sample, filter_laws, kl, network
from evidence import mean_se, gain

ROOT = Path('cluster/out')
SCALE = ROOT / 'turn_scale'
N = 2048
torch.set_num_threads(2)


def audit():
    files = set()
    for f in grid():
        folder = SCALE / f.name
        marker = folder/'done.json'
        files.add(marker)
        m = json.loads(marker.read_text())
        assert m['fit']==vars(f) and not m['smoke']
        assert m['cmd'][3:]==f.command(m['cmd'][m['cmd'].index('--out')+1], 'cuda')[3:]
        for name, size in m['files'].items():
            p = folder/name
            assert p.stat().st_size==size and size>0
            files.add(p)
        rows = (folder/'train.txt').read_text().split('seconds\n')[-1].splitlines()
        data = np.array([line.split() for line in rows],dtype=float)
        assert np.isfinite(data).all() and np.array_equal(data[:,0],np.arange(0,f.steps+1,500))
        expected = {s for s in (3000,6000,12000,18000,24000,36000) if s<=f.steps}
        assert {int(p.stem.split('_')[-1]) for p in folder.glob('*.pt')}==expected
    assert {p for p in SCALE.rglob('*') if p.is_file()}==files
    print('validated fits/logs',len(list(grid())), 'files',len(files),'weights',sum(p.suffix=='.pt' for p in files))


def batches(n, cue):
    rng = np.random.default_rng(97417)
    windows = () if cue=='vis' else ((8,16) if n==64 else (8,))
    xs, refs = [], []
    for _ in range(N//128):
        _, read, src, bit = sample(rng,128,64,4,.1,visible=cue=='vis')
        read,src,bit = [a[:,:n] for a in (read,src,bit)]
        law,_,_ = filter_laws(src,bit,read,4,.1,cue=='vis',windows)
        xs.append(np.concatenate([src[:,::-1],np.full((len(src),1),4),5+2*read[:,:-1]+bit[:,:-1]],1))
        refs.append(law)
    return torch.as_tensor(np.concatenate(xs)), {w:np.concatenate([r[w] for r in refs]) for w in ('bayes',*windows)}


def fit_path(f, step):
    order = 'fifo' if f.group=='fifo' else 'stack'
    name = f'{f.cue}_{order}_n{f.n}_d{f.d}_L{f.layers}_s{f.seed}_{step}.pt'
    folder = ROOT if f.group=='anchor' and f.seed<2 else SCALE/f.name
    return folder/name


@torch.no_grad()
def evaluate():
    fits = list(grid())+[Fit('anchor',s,l,c) for s in (0,1) for l in (2,4,6) for c in ('hid','vis')]
    losses = {}
    print('N', N, 'sequence SE in parentheses. order by group/cue/layers/seed/step')
    for cue in ('hid','vis'):
        for n in (32,64):
            x,laws = batches(n,cue)
            late = np.s_[:,n//2:]
            p = laws['bayes']
            if n==32:
                short_p = p
            else:
                assert np.allclose(p[:,:32],short_p)
            print('n',n,cue)
            for w in laws:
                if isinstance(w,int):
                    print('restricted',w,mean_se(kl(p,laws[w])[late].mean(1)))
            fifo = x.clone()
            fifo[:,:n] = x[:,:n].flip(1)
            for f in sorted(fits,key=lambda a:a.name):
                if (f.n,f.cue)!=(n,cue):
                    continue
                for step in ([f.steps,6000] if n==64 else [f.steps]):
                    s = torch.load(fit_path(f,step),map_location='cpu',weights_only=True)
                    assert s['cfg']==(n,4,f.d,f.layers,f.d//32) and s['step']==step
                    args = s['args']
                    assert (args['seed'],args['steps'],args['fifo'],args['noise'],s['visible'])==(
                        f.seed,f.steps,f.group=='fifo',.1,cue=='vis')
                    model = network(*s['cfg']).eval()
                    model.load_state_dict(s['model'])
                    inp = fifo if args['fifo'] else x
                    q = torch.cat([model(xb) for xb in inp.split(128)]).double().softmax(-1).numpy()
                    loss = kl(p,q)
                    assert np.isfinite(loss).all()
                    losses[f.group,cue,f.layers,f.seed,step] = loss
                    print(f.name,step,'all',mean_se(loss.mean(1)),'first32',mean_se(loss[:,:32].mean(1)),
                          'late',mean_se(loss[late].mean(1)), *[
                            f'gain{w} {gain(q[late],p[late],laws[w][late])} gap{w} {mean_se((loss-kl(p,laws[w]))[late].mean(1))}'
                            for w in laws if isinstance(w,int)])
    np.savez_compressed('runs/scale_losses.npz',**{'_'.join(map(str,k)):v for k,v in losses.items()})
    return losses


def differences(losses):
    print('Paired differences per seed (0, 1, 2). Positive means worse.')
    for l in (2,4,6):
        by_seed = {}
        for seed in range(3):
            def get(g,c='hid',layers=l,step=12000):
                return losses[g,c,layers,seed,step]
            def late(a):
                return a[:,a.shape[1]//2:].mean(1)
            def save(label,x):
                by_seed.setdefault(label,[]).append(mean_se(x))
            if l!=6:
                final = late(get('long',step=72000//l))
                save('long minus same depth 12k',final-late(get('anchor')))
                save('long minus L6',final-late(get('anchor',layers=6)))
            if l==2:
                save('wide minus L2',late(get('wide'))-late(get('anchor')))
                save('wide minus L6',late(get('wide'))-late(get('anchor',layers=6)))
            diff = {}
            for c in ('hid','vis'):
                base = get('anchor',c)
                diff[c] = late(get('fifo',c))-late(base)
                save('fifo-stack '+c,diff[c])
                for step in (6000,12000):
                    big = get('length64',c,step=step)
                    save(f'n64-n32 {c} {step} late',late(big)-late(base))
                    save(f'n64-n32 {c} {step} first32',(big[:,:32]-base).mean(1))
            save('order interaction hid-vis',diff['hid']-diff['vis'])
        for label, values in by_seed.items():
            print('L',l,label,*values)


if __name__=='__main__':
    audit()
    differences(evaluate())
