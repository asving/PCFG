import numpy as np
import json
from pathlib import Path
for kind in ['direct','coupled']:
    paths=sorted(Path('cluster/out/attachment').glob(kind+'*/stats.json'))
    rows=[]
    for f in paths:
        z=json.loads(f.read_text())['records']['12000']
        r=np.array([z[k] for k in ('all','last','prior','hard','best','gain')])
        print(f.parent.name,'all,last,prior,hard,best,gain',r.round(4))
        rows.append(r)
    if len(paths)==6:
        print(kind,'mean',np.mean(rows,0).round(4))
        for t in (1000,4000,12000):
            records=[json.loads(f.read_text())['records'][str(t)] for f in paths]
            print(kind,t,'gain',np.mean([z['gain'] for z in records]).round(4),
                  'posterior vs effective weight',np.mean([z['groups'] for z in records],0).round(3).tolist())
