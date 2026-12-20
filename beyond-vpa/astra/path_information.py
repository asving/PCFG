"""Average squared marginal sign and a per-example KL ceiling, exact over orientations."""
import numpy as np
from pathlib import Path
import json
for kind in ['balanced','latin','trade']:
    for i in range(3):
        file=Path('cluster/out')/('trade' if kind=='trade' else 'mix')/f'{"latin" if kind=="trade" else kind}{i}_0/stats.json'
        f=np.array(json.loads(file.read_text())['table'])
        left,right=[np.eye(4)[z].mean(1) for z in (f,f.T)]
        assert np.allclose(left.sum(0),1) and np.allclose(right.sum(0),1)
        v=np.array([-1.,-1.,1.,1.])
        D=np.eye(4)-.25
        alpha=np.linalg.eigvalsh(D@(left.T@left+right.T@right)@D/2).max()
        assert alpha<=.5+1e-10
        squared=[]
        a=v[None]
        for d in range(1,8):
            a=np.vstack([a@left.T,a@right.T])
            squared.append((a*a).mean())
            assert squared[-1]<=.5**d+1e-10
        print(kind,i,'maximum contraction',round(alpha,6),'mean square',np.array(squared))
