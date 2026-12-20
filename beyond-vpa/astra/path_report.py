"""Path learning curves. Each fit contributes equally."""
from pathlib import Path
import numpy as np
import json
steps=[1000,2000,4000,8000,16000,24000,32000,48000]
def fmt(a):
    return ' '.join('%.3f'%v for v in a)
def read(p):
    return json.loads(p.read_text())
for kind,arms in [('balanced',[0,1]),('latin',[0]),('latin',[1])]:
    print(kind,arms)
    paths=[Path(f'cluster/out/longmix/{kind}{g}_{s}') for g in range(3) for s in arms]
    results=[]
    for step in steps:
        a=[read(p/f'path{step}.json') for p in paths]
        gains=np.array([np.array(z['gains'])[:,0] for z in a])
        results.append(gains)
        tag=np.mean([z['tag'] for z in a])
        slope=np.mean([z['slopes'][1] for z in a])
        print(step,'T %.3f L %.3f'%(tag,slope),'path',fmt(gains.mean(0)),'by span',fmt(np.mean([z['span'] for z in a],0)[:,1]))
        if step in (8000,48000) and kind=='balanced':
            for j in range(2,7):
                m=[z['matched'][str(j)] for z in a]
                pairs=np.array([[[u[0],v[0]] for u,v in z.values()] for z in m])
                print('matched d',j,'lags',list(m[0]),fmt(pairs.mean((0,1))),'shallower wins',sum((pairs[:,:,0]-pairs[:,:,1]).mean(1)>0))
        if step==48000:
            for f,z,r in zip(paths,a,gains):
                stats=read(f/'stats.json')['records'][str(step)]
                print(f.name,'KL all / return',fmt([stats['all'],stats['returns']]),'T L',fmt(z['slopes']),'paths',fmt(r))
    for thresh in (.1,.25,.5):
        times=np.array(results)
        def onset(mat):
            return [next((t for j,t in enumerate(steps) if (col[j:]>=thresh).all()),None) for col in mat.T]
        print('sustained',thresh,'mean',onset(times.mean(1)),'individual',[onset(x) for x in times.transpose(1,0,2)])

# Necessary bounds on a constant multiplier for continuous sustained crossings.
# Only impose the lower endpoint if the previous measurement is below threshold.
a=np.array([[np.array(read(f/f'path{t}.json')['gains'])[:,0]
             for f in sorted(Path('cluster/out/longmix').glob('balanced*'))] for t in steps])
print('Necessary multiplier intervals for t_d = c r^d, left open, right limiting')
for level in [.1,.25,.5]:
    for j,M in enumerate([a.mean(1),*a.transpose(1,0,2)]):
        lo,hi=[],[]
        for col in M.T:
            last=max([k for k,x in enumerate(col) if x<level],default=-1)
            lo.append(0 if last<0 else steps[last])
            hi.append(steps[last+1] if last+1<len(steps) else np.inf)
        lower=max([(lo[j]/hi[i])**(1/(j-i)) for i in range(7) for j in range(i+1,7)]+[1])
        upper=min([(hi[j]/lo[i])**(1/(j-i)) for i in range(7) for j in range(i+1,7) if lo[i]]+[np.inf])
        print(level,('mean' if j==0 else j),round(lower,3),round(upper,3),'incompatible' if lower>=upper else 'possible')
