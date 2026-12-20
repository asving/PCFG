"""Audit next-token grid. Entries averaged equally across grammar and seed."""
import numpy as np
from pathlib import Path
import json
root=Path('cluster/out')
def read(p):
    return json.loads(p.read_text())
def fmt(v):
    return ' '.join(f'{x:.4f}' for x in np.atleast_1d(v))
for mode in ('mix','matched','trade','split','rich'):
    if not (root/mode).exists():
        continue
    for kind in (('balanced','latin') if mode in ('mix','matched') else ('latin',)):
        folders=[root/mode/f'{kind}{g}_{s}' for g in range(3) for s in range(2)]
        if not all((p/'stats.json').exists() for p in folders):
            continue
        data=[read(p/'stats.json') for p in folders]
        for i,z in enumerate(data):
            assert (z['g'],z['seed'],z['kind'],z['steps'])==(i//2,i%2,kind,12000)
        print(mode,kind,'6 fits. all/returns KL, tag and label by increasing height')
        for s in ('1000','4000','12000'):
            a=[z['records'][s] for z in data]
            means=np.mean([[z[str(h)] for h in range(3,8)] for z in a],axis=0)
            print(s,fmt(np.mean([[v['all'],v['returns']] for v in a],0)),'T',fmt(means[:,0]),'L',fmt(means[:,1]))
            if (folders[0]/('test'+s+'.json')).exists():
                r=[read(f/('test'+s+'.json')) for f in folders]
                print('fresh T,L',fmt(np.mean([z['slopes'] for z in r],0)),'paired T',fmt(np.mean([z['tag'][0] for z in r])))
                print('conditional effect by path',fmt(np.mean([z['by_path'] for z in r],0)[:,2]))
                if s=='12000':
                    for f,z in zip(folders,r):
                        print(f.name,'T,L',fmt(z['slopes']),'tag-drop',fmt(z['tag_head'][1]),'label-drop',fmt(z['label_head'][1]))
            if s=='12000':
                print('individual eight-leaf L',fmt([np.mean([z[str(h)][1] for h in range(3,8)]) for z in a]))
