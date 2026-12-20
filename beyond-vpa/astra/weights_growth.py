from weights_report import *
def growth():
    for k in ['switch','block','sqrt']:
        checks=read(k,'check0.json','growth_wt')
        for n in (8,16,32):
            a=checks[str(n)]
            data=[[read(k,f'n{n}L{L}s{s}/stats.json','growth_wt')['records'] for s in (0,1)] for L in (2,4,6)]
            print(k,n,a,'ret L2/4/6',fmt([np.mean([r['6000']['ret'] for r in p]) for p in data]),'L6 seeds',fmt([r['6000']['ret'] for r in data[2]]))
            if n==16: print('L6 n16 return at 100 250 500 1000 2000 3000 4000 6000',fmt(np.mean([[v['ret'] for t,v in p.items() if int(t)>0] for p in data[2]],0)))
        results=[read(k,f'sizedtest{s}.json','sizedtest_wt') for s in range(2)]
        for t in ('0','6000'):
            print(k,t,'F Q full turn/full distributed',fmt([np.mean([p[t][-1][a] for p in results]) for a in ('filt','query','turn_full','distributed_full')]))
        for m in ['own','past']:
            print(k,m,'gain',fmt([r[m]['gain'] for r in results]),'ESS',round(results[0][m]['ess']))
            for t,row in zip(results[0][m]['cuts'],np.mean([r[m]['shap'] for r in results],0)): print(t,fmt(row))
    print('Crossed donor orientation. First, third, whole frame, current query, all.')
    for k in KINDS:
        a=[read(k,f'cross{s}.json','cross_wt') for s in range(2)]
        for t in range(4):
            print(k,a[0]['cuts'][t],'same',fmt(np.mean([r['gain'][0][t] for r in a],0)),'opposite',fmt(np.mean([r['gain'][1][t] for r in a],0)))
        for r in a: print('  third at 2, same/opposite and SE',fmt([r[v][j][1][1] for v in ['gain','se'] for j in [0,1]]))
def verify():
    audit()
    files=set()
    for i,k in enumerate(KINDS):
        for line in Path(f'runs/wtgrowth{i}.md5').read_text().splitlines():
            h,name=line.split()
            assert md5((root/name).read_bytes()).hexdigest()==h
            files.add(name)
        g=['switch','block','sqrt'][i//2]
        s=i%2
        for file in [f'growth_wt/{g}/growth{s}.txt',f'sizedtest_wt/{g}/sizedtest{s}.txt']+[f'cross_wt/{k}/cross{j}.txt' for j in range(2)]:
            assert (root/file).read_text().strip().endswith('complete')
        for n in (8,16,32):
            for L in (2,4,6):
                assert f'growth_wt/{g}/n{n}L{L}s{s}/6000.pt' in files
    print(len(files),'further files verified. Total 174 fits')
if __name__=='__main__':
    verify()
    growth()
