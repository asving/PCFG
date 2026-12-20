"""Common-test results on unseen heights, outputs at the eight-leaf close."""
import json
from pathlib import Path
import numpy as np
for mode in ('cap','skip'):
    data=[json.loads((Path('cluster/out/depth')/f'{mode}{g}_{s}'/'stats.json').read_text())['records'] for g in range(3) for s in range(2)]
    for t in (1000,4000,12000,24000):
        a=[r[str(t)] for r in data]
        scores=np.array([[z['test'][str(j)] for j in range(3,8)] for z in a])
        print(mode,t,'train KL',round(np.mean([z['all'] for z in a]),4))
        for j,k in enumerate(['tag','label','mnat']):
            print(k,np.round(scores[:,:,j].mean(0),4))
        if t==24000:
            for j in [1,4]:
                print('h',3+j,'individual label',scores[:,j,1].round(4))
