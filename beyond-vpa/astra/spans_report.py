import numpy as np
from pathlib import Path
import json,sys,hashlib
from cluster.spans.tiles import KINDS
root=Path('cluster/out')
def read(kind,file,folder='spans'):
    return json.loads((root/folder/kind/file).read_text())
def fmt(v): return ' '.join(f'{a:.4f}' for a in v)
def fit(k,n,L,s,long=False):
    return read(k,f'n{n}L{L}s{s}/stats.json','longsp' if long else 'spans')['records']
def summary():
    for k in KINDS:
        print(k,'n L2/4/6 L6 seeds, L6 late, all, prior, hard, no_answers, gain')
        for n in (12,24,36):
            a=[[fit(k,n,L,s)['6000'] for s in (0,1)] for L in (2,4,6)]
            print(n,fmt([np.mean([z['target'] for z in col]) for col in a]),fmt([v['target'] for v in a[-1]]),fmt([np.mean([v[f] or 0 for v in a[-1]]) for f in ('late','all','base','hard','no_answers','gain')]))
        for metric in ('target','gain'):
            print('n24 L6 100,250,500,1k,2k,3k,4k,6k',metric,fmt(np.mean([[v[metric] for t,v in fit(k,24,6,s).items() if int(t)>0] for s in range(2)],0)))
        traces=[read(k,f'trace{s}.json') for s in (0,1)]
        print('anchor/item/route/mean/var/top, patch gain, final response-delta vector & mean')
        for key in ['L6_0','L6_500','L6_2000','L2_6000','L4_6000','L6_6000']:
            rows=[r[key]['probe'][-1] for r in traces]
            print(key,fmt([np.mean([v[field]['pooled'] or 0 for v in rows]) for field in ('anchor','item','route','mean','var','top')]),end=' ')
            if 'patch' in traces[0][key]:
                a=[r[key]['patch'] for r in traces]
                print(fmt([np.mean([p['gain'] for p in a])]+[np.mean([p[m][-1] for p in a]) for m in ['delta','mean']]))
            else: print()
def long():
    for k in KINDS:
        a=[fit(k,24,6,s,True)['24000'] for s in (0,1)]
        print(k,'24k KL seeds',fmt([r['target'] for r in a]),'mean KL/gain',fmt([np.mean([r[f] for r in a]) for f in ['target','gain']]))
        results=[read(k,f'route{s}.json','longsp') for s in (0,1)]
        fields=['anchor','item','route','mean','var','top']
        for field in fields:
            print(field,fmt(np.mean([[r[field]['pooled'] or 0 for r in p['24000']['probe']] for p in results],0)))
        for key,t in [('patch','24000'),('isolate','0'),('isolate','6000'),('isolate','24000')]:
            a=[r[t][key] for r in results]
            print(key,t,'gain seeds',fmt([r['gain'] for r in a]),'se',fmt([r['se'] for r in a]),'rms',round(a[0]['rms'],4),'ess',round(a[0]['ess']))
            print('delta R²',fmt(np.mean([r['delta'] for r in a],0)))
            if t=='24000':
                for cut,sh in zip(a[0]['cuts'],np.mean([r['shap'] for r in a],0)): print(' ',cut,fmt(sh))
def audit():
    names=set()
    for prefix in sys.argv[2:]:
        for i in range(3 if prefix=="delay" else 6):
            manifest=Path(f'runs/sp{prefix}{i}.md5')
            for line in manifest.read_text().splitlines():
                h,name=line.split()
                path=root/name
                assert hashlib.md5(path.read_bytes()).hexdigest()==h
                if name.endswith('.txt'): assert path.read_text().strip().endswith('complete'),name
                names.add(name)
    print(len(names),'verified files')
if __name__=='__main__': globals()[sys.argv[1]]()
