from spans_report import read,fmt,KINDS,root
import numpy as np
from math import log
def fetch(w,i,name): return read(f'shard{i}',name+'.json',w)
def learning():
    for i,k in enumerate([1,2,4,6,8,16]):
        for mode in (['dense'] if k==1 else ['dense','witness','staged']):
            a=[fetch('barrier',i,f'{mode}{j}')['records'] for j in (0,1)]
            print(k,mode,'dense acc',fmt([p['8000']['acc'] for p in a]),'KL',fmt([p['8000']['last'] for p in a]),'singleton',fmt([p['8000']['singleton']['acc'] for p in a]))
    for i in range(6):
        k=[8,16][i//3]
        mode=['dense','staged','shuffled'][i%3]
        print(k,mode,'grammar/init accuracy KL balanced_count_acc selected mean/min ignored mean_abs')
        for g in range(2):
            for seed in range(2):
                key=f'{mode}g{g}s{seed}'
                a=fetch('order',i,key)['records']['8000']
                b=fetch('counttest',i,key)
                print(g,seed,fmt([a['acc'],a['last'],b['balanced'],np.mean(b['perbit']),min(b['perbit']),np.abs(b['ignored']).mean()]))
                if mode=='staged': print('  by count',fmt(b['bycount']))
    print('table bits unseen probability, no-information KL floor mnat, observed coverage, accuracy, unseen acc, test KL')
    for i,b in enumerate([4,8,12,16,20,24]):
        a=[fetch('table',i,f'lookup{s}')['records']['8000'] for s in (0,1)]
        miss=(1.-2.**-b)**640000
        print(b,fmt([miss,1000*miss*log(2)]),*[fmt([r.get(k,float('nan')) for r in a]) for k in ['coverage','acc','unseen_acc','last']])

def boundary():
    for kind in KINDS:
        a=[read(kind,f'shuffle{s}.json','shuffle') for s in (0,1)]
        for t in ('6000','24000'):
            print(kind,t,'gain seeds',fmt([p[t]['gain'] for p in a]),'SE',fmt([p[t]['se'] for p in a]),'rms',round(a[0][t]['rms'],5),'ESS',round(a[0][t]['ess']))
            if t=='24000':
                print('delta R²',fmt(np.mean([p[t]['delta'] for p in a],0)))
                for cut,sh in zip(a[0][t]['cuts'],np.mean([p[t]['shap'] for p in a],0)): print(' ',cut,fmt(sh))
if __name__=='__main__':
    learning()
    boundary()
