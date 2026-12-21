"""Summarize paired training curves and interventions. See cluster/compose."""
from cluster.compose.law import *
root=Path('cluster/out')
def read(path):return json.loads((root/path).read_text())
def data(group,i):
    ans=[]
    for g in range(3):
        for s in range(2):
            path=f'{group}/{MODES[i]}/g{g}s{s}'
            if group=='longkey':
                path=f'{group}/{MODES[g+3*s]}/{MODES[i]}'
            if group in ['compose','warm','longkey']:
                fit=read(path+'/stats.json')
                assert fit['gid']==g and fit['seed']==s
                ans.append({int(t):d for t,d in fit['records'].items()})
            else:ans.append(read(path+'.json'))
    return ans

def curve(fits,field,kind='all'):
    return np.array([[x[kind][field] for x in f.values()] for f in fits])

def crossing(fits,field='gain',threshold=.8,kind='all'):
    v=curve(fits,field,kind)
    ok=np.minimum.accumulate(v[:,::-1],axis=1)[:,::-1]>=threshold
    t=np.array(list(fits[0]))
    return np.where(ok.any(1),t[ok.argmax(1)],np.inf)

def base():
    for i,mode in enumerate(MODES):
        f=data('compose',i)
        print(mode,'12k full,leaf,last,echo means and ranges')
        for k in ['full','leaf','last','echo']:
            a=curve(f,k)[:,-1]
            print(k,np.round([a.mean(),a.min(),a.max()],4))
        print('tag at .8',crossing(f,'tag'),'tagacc at .95',crossing(f,'tagacc',.95))
        if i not in (2,5):
            print('gains 12k',curve(f,'gain')[:,-1].round(3))
            for kind in f[0][0]:
                print(kind,'sustained .8',crossing(f,kind=kind).T)
    for th in [.8,.9]:
        tag=crossing(data('compose',2),'tag',th)
        print('threshold',th,'route',tag)
        for i in [0,3]:
            a=crossing(data('compose',i),threshold=th)
            for kind in ['same','all']:
                b=crossing(data('compose',i+1),threshold=th,kind=kind)
                print(MODES[i+1],kind,'fixed, variable, sum medians. inf denotes censoring')
                print(np.round(np.array([np.median(x,axis=0) for x in [a,b,a+tag[:,None]]]),2))
                ok=np.isfinite(a)&np.isfinite(b)
                diff=np.subtract(b,a+tag[:,None],where=ok,out=np.zeros_like(a))
                if ok.all(): print('paired median residuals',np.median(diff,axis=0))
                print('4th residuals',[int(d) if valid else 'censored' for d,valid in zip(diff[:,-1],ok[:,-1])])
def follow():
    for i in [3,4]:
        f=data('longkey',i)
        print(MODES[i],curve(f,'leaf')[:,-1].round(3),'gains',curve(f,'gain')[:,-1].round(3))
        for kind in f[0][0]:
            print(kind,'sustained .8',crossing(f,kind=kind).T)
    for i in range(6):
        f=data('warm',i)
        print(i,'median leaf at 0,500,1500,3000,6000',np.median([[r[t]['all']['leaf'] for t in (0,500,1500,3000,6000)] for r in f],axis=0).round(2))
        print('tag at 0',curve(f,'tag')[:,0].round(3),'gain .8',crossing(f).T)
        print('last',curve(f,'leaf')[:,-1].round(2))
def causal():
    for i in [1,2,4,0,3]:
        print(MODES[i])
        fits=data('heads',i)
        if i==2: fits=fits[:2]
        print('base echo, flip gain, flip RMS, position optimum, amb rate, signal')
        print(np.round([f['test']['base']+[f['test'][k] for k in ['pos','amb','energy']] for f in fits],4))
        for kind in (['addr','echo','flip'] if i in (3,4) else ['addr','echo']):
            rows=[]
            for f in fits:
                v,t=f['val'],f['test']
                best=np.argmin(np.asarray(v['ab'])[:,0])
                h={'addr':np.argmax(v['matched']),'echo':best,'flip':np.argmin(v['cut']) if v['cut'] else -1}[kind]
                rows.append([h,t['matched'][h],t['mass'][h],t['base'][0]-t['ab'][h][0],t['right'][h],
                              t['base'][1]-t['cut'][h] if t['cut'] else 0,t['base'][1]-t['ab'][h][1]])
            print(kind,'id, match, mass, echo drop, right match, flip cut drop, flip ablation drop')
            print(np.round(rows,3))
        if i==2:continue
        for r in (0,1):
            z=[f[r] for f in data('sibling',i) if f[r]]
            if not z:continue
            print('parent',[1,0][r],'energy, response and sham RMS')
            print(np.round([[t['energy'],t['align'][0][-1],t['sham'][0]] for t in z],4))
            print('layer means R2 open, previous, close, query, shuffled, shares until close, close, right')
            print(np.round(np.mean([np.column_stack((t['r2'],t['shares'])) for t in z],0),3))
    u=data('sibling',5)
    for j in range(3):
        print('rotation',j)
        for k in u[0][j] or {}:
            a=[t[j][k] for t in u if t[j]]
            print(k,np.mean(a).round(5),np.round(a,4))
def unseen():
    for i in [0,1,2,3,4]:
        f=[z for g in range(3) for z in read(f'extrapolate/{MODES[i]}/g{g}.json').values()]
        for j in [0,1]:
            print(MODES[i],f[0][j]['n'],'layouts')
            for k in ['tag','leaf','full','each','byecho']:
                print(k,np.mean([z[j][k] for z in f],axis=0).round(4))
def crossed():
    for dst in ['fixedkey','variablekey']:
        rows=[]
        for i in [0,3,1,4,2,5]:
            f=read('crossed/'+MODES[i]+'/'+dst+'.json')
            v,t=f['val'],f['test']
            h=np.argmin(np.array(v['head']['ab'])[:,0])
            best=np.argmin(np.array(v['cross']['cut'])[:,2])
            c=t['cross']
            drop=c['base'][2]-np.array(c['cut'])[:,2]
            rows.append([h,t['head']['matched'][h],*c['base'],drop[h],np.median(np.delete(drop,h)),best,drop[best]])
        print(dst,'echo head, hit, tag, sibling, interaction, drop echo, median other, best id, drop best')
        print(np.round(rows,4))
def recombine():
    for dst in ['variable','variablekey','route']:
        f=[read(f'recombine/{mode}/{dst}/stats.json')['records']['12000'] for i,mode in enumerate(MODES) if dst!='route' or i%3==0]
        for kind in ['all','new']:
            print(dst,kind)
            for k in ['tagacc','leaf','full','last','echo']:
                a=np.array([r[kind][k] for r in f])
                print(k,round(np.mean(a),4),a.round(4))
def strata():
    for t in (12000,32000):
        print('steps',t,'echo id, power, gains by depth, blocked drop by depth, crossed gain and drop')
        rows=[]
        for i in [0,3,1,4,2,5]:
            a=read(f'strata/{MODES[i]}/effects.json')[str(t)]
            h=np.array(a['val']['ab'])[:,0].argmin()
            b=a['test']
            c=a['cross']
            rows.append([h,*b['power'],*b['base'],*(np.array(b['base'])-b['cut'][h]),c['base'][2],c['base'][2]-c['cut'][h][2]])
        print(np.round(rows,4))
        print('medians',np.median(rows,0).round(4))
def outside():
    for i in [0,3]:
        fits=[read(f'outside/{s}/result.json') for s in MODES[i:i+3]]
        print('hidden' if i else 'visible')
        for t in fits[0]:
            print(t,'all, t=1–11,12–23,24–47',np.mean([[z[t][k] for k in ['kl','1','12','24']] for z in fits],axis=0).round(4))
        print('per seed final',np.round([z['12000']['kl'] for z in fits],4))
        if i:
            for a in 'bc':
                for k in fits[0]['12000'][a]:
                    print(a,k,np.round([z['12000'][a][k] for z in fits],5))
def audit():
    import hashlib
    count=0
    files=set()
    for prefix in ['compose','compcausal','compextra','compcross','comptransfer','compoutside']:
        n=0
        for i in range(6):
            manifest=Path(f'runs/{prefix}{i}.md5')
            for line in manifest.read_text().splitlines():
                digest,name=line.split('  ',1)
                assert hashlib.md5((root/name).read_bytes()).hexdigest()==digest,name
                assert name not in files
                files.add(name)
                n+=1
        print(prefix,n)
        count+=n
    print(count,'unique files verified')
if __name__=='__main__':
    for action in sys.argv[1:]: globals()[action]()
