"""Summarize paired tag and label acquisition and held-out head effects."""
from pathlib import Path
import numpy as np
root = Path('cluster/out/joint')
for fixed in (0,1):
    print('fixed',fixed)
    d = {}
    for seed in range(2):
        for row in (root/f'{fixed}_{seed}.log').read_text().splitlines():
            if row.startswith(('time','step')):
                continue
            step,key,n,a,b,x,y=row.split()
            d[seed,int(step),key]=np.array([float(x),float(y)])*100
    for key in ['all','span2','span4','span8','span16','quartet2','quartet3','root6','root7','root8']:
        steps=sorted({t for s,t,k in d if k==key})
        if not steps:
            continue
        crossings=[]
        for seed in range(2):
            errors=np.array([d[seed,t,key] for t in steps])
            crossings.append([next((t for i,t in enumerate(steps) if (errors[i:,j]<5).all()),None) for j in range(2)])
        print(key,'sustained <5% tag/label',crossings)
        for t in [250,500,1500,6000]:
            print(t,*['%.3f/%.3f'%tuple(d[s,t,key]) for s in range(2)])
for seed in range(2):
    for line in (root/f'heads{seed}.txt').read_text().splitlines():
        z=line.split()
        if z[0]=='step':
            continue
        v=np.array(z[11:13],float)*100
        e=np.array(z[14:16],float)*100
        print(' '.join(z[:3]),z[5]+'.'+z[6],'pp tag/label',*v.round(3),'se',*e.round(3))
print((root/'address.txt').read_text())
