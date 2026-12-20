"""Last-block and intermediate held-out linear probe results."""
import numpy as np
from pathlib import Path
import json
for kind,arms in [('balanced',[0,1]),('latin',[0]),('latin',[1])]:
    print(kind,arms,'R2 rows focus / first sibling leaves, columns tag / high / low')
    files=[Path(f'cluster/out/longmix/{kind}{g}_{s}/probe.json') for g in range(3) for s in arms]
    for step in (0,1000,8000,48000):
        data=np.array([json.loads(f.read_text())[str(step)] for f in files])
        print(step,'last',data.mean(0)[-1].round(4).tolist())
        if step==48000:
            for j,row in enumerate(data.mean(0)):
                print('block',j+1,row.round(4).tolist())
            for f,m in zip(files,data):
                print(f.parent.name,m[-1].round(4).tolist())
