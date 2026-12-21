from spans_report import *
for i,n in enumerate([12,24,36]):
    def delay(s,L): return read(f'shard{i}',f'n{n}L{L}s{s}/stats.json','delay')['records']
    print(n,'L2/4/6 KL and L6 seeds',fmt([np.mean([delay(s,L)['6000']['target'] for s in (0,1)]) for L in (2,4,6)]),fmt([delay(s,6)['6000']['target'] for s in (0,1)]))
    if n==24:
        print('n24 L6 100 250 500 1k 2k 3k 4k 6k',fmt(np.mean([[v['target'] for t,v in delay(s,6).items() if int(t)>0] for s in (0,1)],0)))
        a=[read(f'shard1',f'diag{s}.json','delay') for s in (0,1)]
        print('source before and after confirmation, query route R² by layer')
        for l,v in enumerate(np.mean([r['probe'] for r in a],0)): print(l,fmt(v))
        print('gain',fmt([r['patch']['gain'] for r in a]))
        for cut,sh in zip(a[0]['patch']['cuts'],np.mean([p['patch']['shap'] for p in a],0)): print(cut,fmt(sh))
