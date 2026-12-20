from cluster.weights.law import *
from hashlib import md5
root=Path('cluster/out')
def read(kind,path,folder='weights'):
    return json.loads((root/folder/kind/path).read_text())
def fmt(v):
    return ' '.join(f'{a:.4f}' for a in v)
def fit(kind,n,L,s):
    return read(kind,f'n{n}L{L}s{s}/stats.json')['records']
def summary():
    print('Return KL in mnat, L2/4/6, n=8/16/32. Two-seed means, followed by L6 seeds, full CE excess mean L6, cost of using only local votes')
    for kind in KINDS:
        for n in [8,16,32]:
            values=np.array([[fit(kind,n,L,s)['6000']['ret'] for s in range(2)] for L in (2,4,6)])
            print(kind,n,fmt(values.mean(1)),fmt(values[-1]),fmt([np.mean([fit(kind,n,6,s)['6000'][k] for s in range(2)]) for k in ('all','local_cost')]))
    print('n16 L6 return curves, steps 100 250 500 1000 2000 3000 4000 6000')
    for kind in KINDS:
        for k in ['ret','local','extra','first','last']:
            a=[[m[k] for step,m in fit(kind,16,6,s).items() if int(step)>0 and m[k] is not None] for s in range(2)]
            if a[0]: print(kind,k,fmt(np.mean(a,0)))
    for kind in KINDS:
        p=[read(kind,f'probe{s}.json') for s in range(2)]
        print(kind,'top1/3 mass and excess',fmt(np.mean(p[0]['top'],0)))
        for step in (0,500,2000,6000):
            rows=[r[f'L6_{step}'] for r in p]
            print(kind,step,'frame F/S,turn S,query Q, local',fmt([np.mean([r[-1][k] for r in rows]) for k in ['filt','smooth','turn','query','local']]))
            if step in (0,6000):
                for v in ['turn','last','distributed','pool']:
                    print(v,'mean/marg/full',fmt([np.mean([r[-1][v+'_'+q] for r in rows]) for q in ['mean','marg','full']]))
        for k in ['filt','query']:
            print(kind,k,'by layer',fmt([np.mean([r[l][k] for r in rows]) for l in range(7)]))
def patches():
    for kind in KINDS:
        p=[read(kind,f'patch{s}.json') for s in range(2)]
        for key in p[0]:
            r=[v[key] for v in p]
            print(kind,key,'gains',fmt([j['gain'] for j in r]),'SE',fmt([j['se'] for j in r]),'ESS',round(r[0]['ess']))
            for t,sh in zip(r[0]['cuts'],np.mean([j['shap'] for j in r],0)): print(' ',t,fmt(sh))
def follow():
    for kind in KINDS:
        p=[read(kind,f'polar{s}/test.json','polarity_wt') for s in range(2)]
        print(kind,'polarity KL',fmt([read(kind,f'polar{s}/stats.json','polarity_wt')['records']['6000']['ret'] for s in range(2)]))
        for step in ('0','6000'):
            for k in ('src','qry'):
                print(kind,step,k,'F S Q signed-F signed-S signed-Q mask',fmt(np.mean([r[step][-1][k] for r in p],0)))
        p=[read(kind,f'swap{s}.json','swap_wt') for s in range(2)]
        print(kind,'swap scale',p[0]['base'],'positions 1,2,3,all frame,queries,all')
        for k in ['change','swap','rms']:
            for t,row in zip(p[0]['cuts'],np.mean([v[k] for v in p],0)): print(k,t,fmt(row))
def audit():
    files=set()
    for pat in ['wtmain?.md5','wtmore?.md5']:
        names=list(Path('runs').glob(pat))
        assert len(names)==6
        for manifest in names:
            for line in manifest.read_text().splitlines():
                h,name=line.split()
                assert md5((root/name).read_bytes()).hexdigest()==h
                files.add(name)
    print(len(files),'verified files')
    for kind in KINDS:
        for n in (8,16,32):
            for L in (2,4,6):
                for s in (0,1):
                    assert f'weights/{kind}/n{n}L{L}s{s}/6000.pt' in files
                    assert len(fit(kind,n,L,s))==9
        for s in (0,1):
            for folder,job in [('weights','train'),('weights','probe'),('weights','patch'),('swap_wt','swap'),('polarity_wt','polarity')]:
                assert (root/folder/kind/f'{job}{s}.txt').read_text().strip().endswith('complete')
    print('108 base + 12 polarity fits complete')
if __name__=='__main__':
    for step in sys.argv[1:]: globals()[step]()
