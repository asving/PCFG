"""Audit four shard outputs, print per-fit results and summaries."""
from pathlib import Path
import numpy as np
import json
import sys
from cluster.branch.grid import partition
from branch_command import digest


def audit(parts):
    root = Path('cluster/out')
    output = {}
    paths = set()
    for i in parts:
        for f in partition(4)[i]:
            folder = root/'branch'/f.name
            d = json.loads((folder/'done.json').read_text())
            assert d['fit']==vars(f) and not d['smoke']
            cmd = f.command('/home/dev/out/branch/'+f.name,'cuda')
            assert d['cmd'][2:]==['-c',digest]+cmd[3:]
            log = np.array([s.split() for s in (folder/'train.txt').read_text().split('seconds\n')[-1].splitlines()],float)
            assert np.isfinite(log).all() and np.array_equal(log[:,0],np.arange(0,12001,500))
            assert {int(Path(k).stem.split('_')[-1]) for k in d['files'] if k.endswith('.pt')}==set(f.checkpoints(False))
            for name,size in d['files'].items():
                assert (folder/name).stat().st_size==size>0
                paths.add(folder/name)
            paths.add(folder/'done.json')
            path = root/'measure'/(f.name.replace('/','_')+'.json')
            results = json.loads(path.read_text())
            assert sorted(map(int,results))==f.checkpoints(False)
            for s,z in results.items():
                assert np.isfinite(list(z.values())).all()
                output[f.group,f.grammar,f.layers,f.seed,int(s)] = z
    if len(parts)==4:
        assert paths==set(p for p in (root/'branch').rglob('*') if p.is_file())
    print('audited',len(paths),'files,',len(output),'checkpoint evaluations')
    return output


def report(results):
    def select(m,l,s=12000):
        return [v for (mode,g,layer,seed,t),v in sorted(results.items()) if (m,l,s)==(mode,layer,t)]
    def val(r,k):
        return np.array([z[k][0] for z in r])
    def series(r,k):
        return '/'.join(f'{v:.3f}' for v in val(r,k))
    for m in ['visible','partial','blind','fixed','known','hidden']:
        for l in [2,4,6]:
            r = select(m,l)
            if not r:
                continue
            print(m,l,'late',series(r,'late'),'se','/'.join(f"{z['late'][1]:.3f}" for z in r))
            for s in (1500,3000,6000,12000):
                t = select(m,l,s)
                print(' ',s,'per-fit',' '.join(k+'='+series(t,k) for k in ['all','late','last','gain4','gain8','save8','saveless','shape','level1','level2','level3','level4','matched1','matched2'] if k in t[0]))
            if l==6:
                print('  means', ' '.join(k+'='+str(round(val(r,k).mean(),3)) for k in r[0]))
                for k in ('price4','price8','gain4','gain8','priceless','saveless','gainless','shape','level1','level2','level3','level4','matched1','matched2','last'):
                    if k in r[0]:
                        print(' ',k,series(r,k))
            if m in ('known','fixed'):
                for s in (1500,3000,6000,12000):
                    t = select(m,l,s)
                    print(' ',s,'mean late and gains',' '.join(k+'='+str(round(val(t,k).mean(),3)) for k in ['late','level1','level2','level3','level4','matched1','matched2']+(['shape','gain'+'less'] if m=='known' else [])))
    if len(results)==288:
        for m in ['visible','partial','blind','fixed','known','hidden']:
            print(m,'mean late by layer',*[round(val(select(m,l),'late').mean(),3) for l in (2,4,6)])
        for l in (2,4,6):
            a,b = select('known',l),select('fixed',l)
            print(l,'outline fraction',val(a,'saveless')/val(a,'priceless'))
            print(l,'known vs fixed late ratio',val(a,'late')/val(b,'late'))
            print(l,'hidden beats w4',sum(val(select('hidden',l),'save4')>0))


if __name__=='__main__':
    report(audit(list(map(int,sys.argv[1:])) or range(4)))
