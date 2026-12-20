from weights_report import *
for k in KINDS:
    p=[read(k,f'probe{s}.json') for s in range(2)]
    print(k,'seed results')
    for s,r in enumerate(p):
        a=r['L6_6000'][-1]
        print(s,'F/Q/turn vector/frame vector/frame joint',fmt([np.mean(a[m]) for m in ['filt','query','turn_marg','distributed_marg','distributed_full']]))
    print('held-out steps to sustained <10 mnat return at n16, L2/4/6')
    for L in (2,4,6):
        result=[]
        for s in range(2):
            rows=fit(k,16,L,s)
            steps=sorted(map(int,rows))
            result.append(next(t for t in steps if all(rows[str(t1)]['ret']<10 for t1 in steps if t1>=t)))
        print(L,*result)
    for step in (0,6000):
        a=np.mean([r[f'L6_{step}'][3]['smooth_map'] for r in p],0)
        i=np.arange(16)
        query=a[4*16-i]
        print(step,'block 3 smoothed at matched query vs other frames',fmt([np.mean(query[i,i]),np.mean(query[~np.eye(16,dtype=bool)])]))
    cross=[read(k,f'cross{s}.json','cross_wt') for s in range(2)]
    if k=='iid':
        for s,r in enumerate(cross):
            print('orientation seed',s,'cut, third +/−, query +/−')
            for j,t in enumerate(r['cuts']):
                print(t,fmt([r['gain'][u][j][pos] for pos in [1,3] for u in [0,1]]))
        print('first-return KL mnat',fmt([fit(k,16,6,s)['6000']['first'] for s in (0,1)]))
    if k in ['linear','markov','square']:
        for s in range(2):
            p1=read(k,f'patch{s}.json')['L6_6000_past']
            print(s,'earlier evidence via focal at block 2, query at 3, total',fmt([p1['shap'][1][1],p1['shap'][2][-1],p1['gain']]))
