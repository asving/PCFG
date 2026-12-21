def tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x),device='cuda',dtype=torch.float32)
def loadnet(g,L,s,home,t):
    torch.manual_seed(s)
    m=Model(g,64,L,4).cuda().eval()
    if t:
        m.load_state_dict(torch.load(home/f'n24L{L}s{s}'/f'{t}.pt',map_location='cuda',weights_only=True))
    return m

def targets(g,x):
    n=g.n
    data=g.exact(x)
    ref=data[0]
    if g.kind=='catalan':
        # height after t endpoints, available at token t. The last query is t=n-1.
        item=data[2][:,1:n]
        route=data[1][:,n//2:,:]
        prob=data[1][:,1:,-1]
        q=np.arange(n//2,n)
        t=np.arange(1,n)
        anchor=prob
        smoothed=None
    else:
        # A at consumed index t relative to the likelihood of marks through t.
        # If t is a boundary then the last tile has ended and a new one starts.
        _,smooth,post,A=data
        b=len(x)
        item=np.zeros((b,n-1,g.d+1))
        mass=(4*ref[np.arange(b)[:,None],np.arange(n),x[:,1:n+1]]).cumprod(1)
        for i in range(1,g.m):
            for j in range(g.d+1):
                if i+j<n: item[:,i+j-1,j]=A[i,j]/mass[:,i+j-1]
        anchor=item.sum(2)
        assert np.all(anchor<1+1e-8)
        item=np.concatenate([item,(1-anchor)[:,:,None]],2)
        smoothed=np.zeros_like(anchor)
        for i in range(1,g.m):
            for j in range(g.d+1): smoothed[:,i+j-1]+=smooth[:,i,j]
        t=np.arange(1,n)
        # Exclude first tile (fixed address)
        q=np.arange(n+1,n+g.m)
        route=post[:,1:][:,::-1]
    return (t,q,tensor(item.transpose(1,0,2)),tensor(route.transpose(1,0,2)),
            tensor(anchor.T[:,:,None]),None if smoothed is None else tensor(smoothed.T[:,:,None]))

def r2(X,Y):
    k=X.shape[1]//2
    X=X-X[:,:k].mean(1,keepdim=True)
    Y=Y-Y[:,:k].mean(1,keepdim=True)
    a=X[:,:k]
    cov=a.mT@a
    penalty=.001*cov.diagonal(dim1=-1,dim2=-2).mean(-1)[:,None,None]+1e-5
    w=torch.linalg.solve(cov+torch.eye(X.size(-1),device='cuda')*penalty,a.mT@Y[:,:k])
    var=Y[:,k:].square().sum((1,2))
    err=(X[:,k:]@w-Y[:,k:]).square().sum((1,2))
    good=var>1e-3
    return dict(pooled=float(1-err[good].sum()/var[good].sum()) if good.any() else None,
                bypos=[float(s) if ok else None for s,ok in zip((1-err/var.clamp_min(1e-6)).cpu(),good.cpu())])

@torch.no_grad()
def probe(g,m,x,tar):
    t,q,item,route,anchor,smooth=tar
    h=m.tok(torch.as_tensor(x[:,:-1],device='cuda'))+m.pos.weight
    idx=torch.arange(route.size(-1),device='cuda').float()
    mean=(route@idx).unsqueeze(-1)
    var=(route@idx.square()).unsqueeze(-1)-mean.square()
    rows=[]
    for l in range(len(m.blocks)+1):
        if l: h=torch.cat([m.blocks[l-1](u) for u in h.split(256)])
        T=h[:,t].transpose(0,1).contiguous()
        Q=h[:,q].transpose(0,1).contiguous()
        row={'item':r2(T,item),'anchor':r2(T,anchor),'route':r2(Q,route),'mean':r2(Q,mean),
             'var':r2(Q,var),'top':r2(Q,F.one_hot(route.argmax(-1),route.size(-1)).float())}
        if smooth is not None: row['smooth']=r2(T,smooth)
        rows.append(row)
    return rows

def paired(g,b):
    rng=np.random.default_rng(21675)
    n=g.n
    x=g.draw(rng,b)
    y=x.copy()
    pos=np.arange(g.t)
    if g.kind=='catalan':
        # Last close must attach to one of n/2 previous tokens. Only change the first third.
        q=n-1
        y[:,1:n//3+1]=1-x[:,1:n//3+1]
        # All pairings internal to the flipped segment have unchanged likelihood.
        regions=np.where(pos<=n//3,0,np.where(pos<2*n//3,1,np.where(pos<q,2,4)))
        sel=lambda d:d[1][:,-1]
    else:
        i=g.m//2
        q=n+g.m-i
        if g.kind=='visible':
            y[:,1:n+1]=x[:,1:n+1]%2+2*(g.draw(rng,b)[:,1:n+1]//2)
        else:
            y[:,1:i+1]=2*rng.integers(2,size=(b,i))+x[:,1:i+1]%2
        regions=np.select([pos<=i,pos<=i+g.d+1,pos<=n,pos<q],[0,1,2,3],4)
        sel=lambda d:d[2][:,i]
    a,c=g.exact(x),g.exact(y)
    change=c[0][:,q,-1]-a[0][:,q,-1]
    return x,y,q,regions,tensor(change),tensor(sel(c)-sel(a))

@torch.no_grad()
def patch(m,g,pair):
    x,y,q,regions,D,dp=pair
    b=len(x)
    L=len(m.blocks)
    cuts=sorted(set([1,2,L//2,L-1]))
    G=torch.as_tensor(regions,device='cuda')
    subsets=torch.arange(32,device='cuda')
    masks=((subsets[:,None]>>G)&1).bool()
    v=torch.zeros((len(cuts),32,b),device='cuda')
    probe_inputs=[[] for _ in range(L+1)]
    def score_query(h):
        p=m.readout(h[:,q]).softmax(-1)
        return p[:,-1] if g.kind=='catalan' else (1+p[:,6]-p[:,5])*.5
    for start in range(0,b,128):
        r=slice(start,start+128)
        h=m.tok(torch.as_tensor(np.vstack([x[r,:-1],y[r,:-1]]),device='cuda'))+m.pos.weight
        for t in range(L+1):
            if t: h=m.blocks[t-1](h)
            a,c=h.chunk(2)
            probe_inputs[t].append(c[:,q]-a[:,q])
            if t not in cuts: continue
            for chunk in subsets.split(4):
                z=torch.where(masks[chunk,None,:,None],c,a).flatten(0,1)
                for block in list(m.blocks)[t:]: z=block(z)
                v[cuts.index(t),chunk,r]=score_query(z).view(-1,len(a))
        v[:,:,r]-=score_query(a)
        assert (v[:,0,r].abs().max()<1e-5 and (v[:,-1,r]-score_query(c)+score_query(a)).abs().max()<1e-5)
    scale=D@D
    coef=(v@D)/scale
    shap=[]
    for j in range(5):
        shap.append(sum((coef[:,a+(1<<j)]-coef[:,a])/(5*math.comb(4,bin(a).count('1'))) for a in range(32) if not a&(1<<j)))
    H=torch.stack([torch.cat(u) for u in probe_inputs])
    idx=torch.arange(dp.shape[1],device='cuda').float()
    return dict(cuts=cuts,shap=torch.stack(shap,1).tolist(),gain=float(coef[0,-1]),
                se=float(((v[0,-1]-D*coef[0,-1])*D).norm()/scale),rms=float((scale/b).sqrt()),
                ess=float(scale.square()/D.pow(4).sum()),delta=r2(H,dp[None].expand(L+1,-1,-1))['bypos'],
                mean=r2(H,(dp@idx)[None,:,None].expand(L+1,-1,-1))['bypos'])

if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    g=law(kind,24)
    x=g.draw(np.random.default_rng(3801),8192)
    tar=targets(g,x)
    pair=paired(g,4096)
    record={}
    for L,step in [(6,6000),(6,0),(6,500),(6,2000),(2,6000),(4,6000)]:
        m=loadnet(g,L,seed,home,step)
        rows=probe(g,m,x,tar)
        rec=dict(probe=rows)
        print(L,step,{k:r['pooled'] for k,r in rows[-1].items()})
        if step==6000 or (L==6 and step in (0,500)):
            rec['patch']=patch(m,g,pair)
            print('patch',rec['patch'])
        record[f'L{L}_{step}']=rec
    (home/f'trace{seed}.json').write_text(json.dumps(record,allow_nan=False))
    print('complete')
