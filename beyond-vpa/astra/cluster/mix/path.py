"""Estimate conditional leaf effects at fixed subtree height, span and location distribution."""
def paths(g):
    rng=np.random.default_rng(11604)
    idx=np.tile(g.groups[4],8)
    b=len(idx)
    # For every comb and context, change one leaf at each depth.
    x,ref,m=g.encode(idx,rng.integers(4,size=(b,10)),rng.integers(2,size=(9,b)),rng.random((9,b)))
    k,q,h,T,L=focus(g,m)
    i=np.arange(b)
    o=m['rec'][0,k,i]
    start=(g.leaves[idx]<o[:,None]).sum(1)
    assert (h==7).all()
    ps=[]
    for offset in range(8):
        j=start+offset
        pos=g.leaves[idx,j]
        starts,ends=m['rec'][0],m['rec'][3]
        below=(starts<pos)&(ends>pos)&(ends<=q)
        depth=below.sum(0)
        prob=[]; label=[]; seq=[]
        for a in range(4):
            leaf=m['leaves'].copy()
            leaf[i,j]=a
            _,r,other=g.encode(idx,leaf,m['tags'],m['coins'])
            prob.append(np.where(below&(ends<q),r[i,ends,x[i,ends+1]],1.).prod(0))
            label.append(focus(g,other)[4])
            z=x.copy()
            z[i,pos+1]=a
            seq.append(z)
        p=np.stack(prob)
        p/=p.sum(0)
        lab=np.stack(label)
        d=lab-(p*lab).sum(0)
        ps.append((np.stack(seq),p,d,depth,q-pos))
    z,p,d,depth,lag=[np.concatenate(a,axis=-2 if j==0 else -1) for j,a in enumerate(zip(*ps))]
    assert np.array_equal(np.sort(depth.reshape(8,b),axis=0)[:,0],[1,2,3,4,5,6,7,7])
    v=(p*d*d).sum(0)
    return z.reshape(-1,38),np.tile(q,32),p*d,v,depth,lag,x,q,T,L,o

def effects(net,inputs):
    z,t,w,den,depth,lag,x,q,T,L,o=inputs
    v=predict(net,z,t).reshape(4,-1)
    num=(w*v).sum(0)
    def gain(mask):
        return [float(num[mask].sum()/max(1e-12,den[mask].sum())),float(den[mask].mean()),int(mask.sum())]
    gains=[gain(depth==i) for i in range(1,8)]
    matched={}
    for i in range(2,7):
        common=np.intersect1d(lag[depth==i],lag[depth==i+1])
        matched[i]={int(k):[gain((depth==j)&(lag==k)) for j in (i,i+1)] for k in common}
    y=x.copy()
    y[np.arange(len(y)),o+1]=9-y[np.arange(len(y)),o+1]
    obs=predict(net,x,q)
    tag=float(((obs-predict(net,y,q))*T/2).mean())
    return dict(gains=gains,matched=matched,slopes=slopes(obs,T,L),tag=tag)

def loadfit(folder,s,g):
    model=Model(g,96,4,4).cuda().eval()
    model.load_state_dict(torch.load(folder/f'{s}.pt',map_location='cpu',weights_only=True))
    return model

def by_size(model,g):
    # Compare response for each span across all trees.
    x,r,m=g.draw(np.random.default_rng(2212),6000,True)
    with torch.no_grad():
        lp=torch.cat([model(xb) for xb in torch.as_tensor(x[:,:-1],device='cuda').split(256)]).double().softmax(-1).cpu().numpy()
    q,n=m['rec'][3:5]
    y=lp[np.arange(len(x)),q]
    v=(y[:,:,8]-y[:,:,7])/.44
    T,L=2*m['tags']-1,2*m['label']-1
    return [slopes(v[n==i],T[n==i],L[n==i]) for i in range(2,11)]

def measure_paths(i):
    kind=['balanced','latin'][i//3]
    g=Grammar(i%3,kind)
    inputs=paths(g)
    for step in (1000,2000,4000,8000,16000,24000,32000,48000):
        for seed in range(2):
            out=Path('out/longmix')/f'{kind}{i%3}_{seed}'
            for _ in range(300):
                if (out/f'{step}.pt').exists():
                    break
                time.sleep(2)
            model=loadfit(out,step,g)
            r=effects(model,inputs)
            r['span']=by_size(model,g)
            (out/f'path{step}.json').write_text(json.dumps(r,allow_nan=False))
            print(out,step,r['slopes'],[round(z[0],3) for z in r['gains']],flush=True)

if __name__=='__main__':
    measure_paths(int(sys.argv[1]))
