def designs(g,b,mode):
    n=g.n
    rng=np.random.default_rng(180690+(mode=='past'))
    i=rng.integers(1 if mode=='past' else 0,n,size=b)
    x=g.draw(rng,b)
    y=x.copy()
    row=np.arange(b)
    if mode=='own':
        pos=3*i+(3 if g.kind=='reveal' else 1)
        y[row,pos]=1-y[row,pos]
    else:
        # Draw new noisy early votes from exactly the same latent path.
        # Recover sampled bits by replaying the uniform variates.
        rng2=np.random.default_rng(180691)
        rng2.integers(1,n,size=b)
        rng2.random((b,n-1))
        rng2.integers(2,size=b)
        error=rng2.random((b,n,3))>=g.votes
        z=x[:,1:3*n+1].reshape(b,n,3)^error
        assert np.all(z==z[:,:,:1])
        new=z^(rng.random((b,n,3))>=g.votes)
        y[:,1:3*n+1]=np.where(np.arange(3*n)<3*i[:,None],new.reshape(b,-1),x[:,1:3*n+1])
    q=4*n-i
    d=g.exact(y)[0][row,q,4]-g.exact(x)[0][row,q,4]
    idx=np.arange(g.t)
    group=(idx>=(3*i[:,None]+(2 if mode=='own' else 1))).astype(int)
    if mode=='own' and g.kind=='reveal': group[:]=0
    group+=0
    group=np.where(idx>3*i[:,None]+3,2,group)
    group=np.where(idx>=3*n+1,3,group)
    group=np.where(idx>=q[:,None],4,group)
    assert np.all(group[x[:,:-1]!=y[:,:-1]]==0)
    return (torch.as_tensor(z,device='cuda') for z in (x[:,:-1],y[:,:-1],q,d,group))

@torch.no_grad()
def patch(m,g,mode,b=4096):
    X,Y,Q,D,G=designs(g,b,mode)
    L=len(m.blocks)
    def states(x):
        h=m.tok(x)+m.pos.weight
        res=[h]
        for block in m.blocks:
            h=block(h)
            res.append(h)
        return res
    def output(h,q):
        p=m.readout(h[torch.arange(len(q),device='cuda'),q]).softmax(-1)
        return (1+p[:,4]-p[:,3])*.5
    cuts=sorted(set([1,2,L//2,L-1]))
    subsets=torch.arange(32,device='cuda')
    values=torch.zeros((len(cuts),32,b),device='cuda')
    paired=[]
    for j in range(0,b,128):
        r=slice(j,j+128)
        a,c=states(X[r]),states(Y[r])
        q=Q[r]
        base=output(a[-1],q)
        paired.append(output(c[-1],q)-base)
        for k,t in enumerate(cuts):
            for chunk in subsets.split(4):
                mask=((chunk[:,None,None]>>G[r])&1).bool()
                h=torch.where(mask[:,:,:,None],c[t],a[t]).flatten(0,1)
                for block in list(m.blocks)[t:]: h=block(h)
                values[k,chunk,r]=output(h,q.repeat(len(chunk))).reshape(len(chunk),-1)-base
    obs=torch.cat(paired)
    assert (values[:,0].abs().max()<1e-5 and (values[:,-1]-obs).abs().max()<1e-5)
    scale=(D*D).sum()
    assert scale>1e-6
    gain=(D@obs.double())/scale
    v=values.double()@D/scale
    shares=[]
    for i in range(5):
        tot=sum((v[:,s+(1<<i)]-v[:,s])/(5*math.comb(4,bin(s).count('1'))) for s in range(32) if not s&(1<<i))
        shares.append(tot)
    A=torch.stack(shares,1)
    assert (A.sum(1)-gain).abs().max()<1e-4
    return dict(cuts=cuts,shap=A.tolist(),alone=v[:,[1,2,4,8,16]].tolist(),gain=float(gain),
                se=float((D*(obs-gain*D)).norm()/scale),rms=float((scale/b).sqrt()),ess=float(scale**2/D.pow(4).sum()))
if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    g=Law(kind,16)
    rec={}
    for L,step in [(6,6000),(2,6000),(6,500)]:
        m=net_at(g,home,seed,L,step)
        for mode in ['own','past']:
            if mode=='past' and kind in ('iid','reveal'): continue
            r=patch(m,g,mode)
            print(L,step,mode,round(r['gain'],3),round(r['se'],3),round(r['ess']),np.round(r['shap'],3).tolist())
            rec[f'L{L}_{step}_{mode}']=r
    (home/f'patch{seed}.json').write_text(json.dumps(rec,allow_nan=False))
    print('complete')
