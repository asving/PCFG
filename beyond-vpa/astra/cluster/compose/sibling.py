def probe(x,y):
    # Train and test on disjoint independent inputs.
    n=len(x)//2
    x=x-x[:n].mean(0)
    y=y-y[:n].mean(0)
    A=x[:n].astype(float)
    reg=np.eye(x.shape[1])*1.e-4*(A*A).sum()/x.shape[1]
    w=np.linalg.solve(A.T@A+reg,A.T@y[:n])
    return float(1-((x[n:]@w-y[n:])**2).sum()/(y[n:]**2).sum())

def states(model,x):
    h=model.tok(torch.as_tensor(x[:,:-1],device='cuda'))+model.pos.weight
    yield h
    for block in model.blocks:
        h=block(h)
        yield h

def sibling(model,g,root,b=4096):
    # Resample all labels conditional on the original tags and layout.
    # Up through the first leaf of the right child only the left subtree varies.
    rng=np.random.default_rng(1083)
    x,m=g.draw(rng,b,True)
    y=x.copy()
    idx=m['idx']; row=np.arange(b)
    lab=np.zeros_like(m['labels'])
    lab[:,0]=rng.integers(4,size=b)
    sym=rng.integers(2,size=(b,15))
    for a in range(15):
        d=(a+1).bit_length()-1
        z=g.rules[d,lab[:,a],sym[:,a]]
        lab[:,2*a+1]=z[:,0]
        lab[:,2*a+2]=z[:,1]^(2*m['tags'][:,a] if g.key else 0)
    y[row[:,None],g.leaf[idx]+1]=lab[row[:,None],g.lnode[idx]]
    q=g.leaf[idx,(g.leaf[idx]>=g.start[idx,2*root+2][:,None]).argmax(1)]
    obs=g.node[idx,q]
    p=g.prior(m)[row,obs]
    p2=g.prior(dict(m,labels=lab))[row,obs]
    a=2*root+1
    same=m['labels'][:,a]==lab[:,a]
    assert np.allclose(p2[same],p[same])
    d=p2-p
    if (d*d).sum()<1.e-10: return None
    t=g.cl[idx,a]+1
    k=g.op[idx,a]+1
    assert (q>t).all()
    pos=np.arange(34)
    # Patching x to y. Future positions cannot matter by causality.
    code=np.select([(k[:,None]<=pos)&(pos<t[:,None]),pos==t[:,None],
                    (t[:,None]<pos)&(pos<=q[:,None])],[1,2,4],0)
    assert np.all((x[:,:-1]==y[:,:-1]) | (code!=0) | (pos>q[:,None]))
    flags=torch.as_tensor(code,device='cuda')
    label=np.eye(4)[m['labels'][:,a]]
    ctrl=np.eye(4)[m['labels'][:,a][rng.permutation(b)]]
    scores=[]; sham=[]; r2=[]; cuts=[]
    def prob(z): return norm(z[row,q,:4].cpu().numpy().astype(float))
    for l,h in enumerate(states(model,np.concatenate([x,y]))):
        u,v=h.chunk(2)
        def feature(index): return u[row,index].cpu().numpy()
        r2.append([probe(feature(j),label) for j in [k,t-1,t,q]]+[probe(feature(t),ctrl)])
        if l==0:
            baseline=prob(model.readout(model.blocks(u)))
        z=[]
        for subset in range(8):
            h2=torch.where(((flags&subset)>0)[:,:,None],v,u)
            dz=prob(model.readout(model.blocks[l:](h2)))-baseline
            z.append(float((dz*d).sum()/(d*d).sum()))
            if subset==7:
                sham.append(float(np.sqrt(np.mean((dz[same]**2).sum(1)))))
        assert abs(z[0])<1.e-4
        scores.append(z)
        cuts.append([sum((z[s+i]-z[s])/[3,6,3][bin(s).count('1')] for s in range(8) if not s&i) for i in [1,2,4]])
    assert np.ptp(np.array(scores)[:,7])<.0001
    return dict(r2=r2,sham=sham,align=scores,shares=cuts,energy=float((d*d).sum()/b))

def uncertain(model,g,b=8192):
    x,m=g.draw(np.random.default_rng(7290),b,True)
    logits=torch.cat([model(z) for z in torch.as_tensor(x[:,:-1],device='cuda').split(1024)]).cpu().numpy().astype(float)
    ref=g.exact(x,m)
    idx=m['idx']; row=np.arange(b)
    weights=np.where((idx[:,None]%2)==np.arange(2),.75,.25)
    cube=np.einsum('ba,iacde->bicde',g.prior(m)[:,6],g.completions)
    out=[]
    for j in g.leaf[idx,-3:].T:
        z=cube.reshape(b,2,4,-1).sum(-1)
        w=z.sum(-1)*weights
        w=w/w.sum(1,keepdims=True)
        a=z/z.sum(-1,keepdims=True).clip(min=1e-50)
        p=(a*w[:,:,None]).sum(1)
        exact=ref[row,j,:4]
        assert np.allclose(p,exact/exact.sum(1,keepdims=True))
        ok=(w.min(-1)>0)&(((a[:,0]-a[:,1])**2).sum(1)>1.e-8)
        prior=(a*weights[:,:,None]).sum(1)
        h=norm(logits[row,j,:4])
        mse=lambda y:float(((y[ok]-p[ok])**2).sum(1).mean()*1000)
        if ok.any():
            diff=(p-prior)[ok]
            out.append(dict(rate=ok.mean(),network=mse(h),visible=mse(a[row,idx%2]),prior=mse(prior),
                            closest=float(((a[ok]-p[ok,None])**2).sum(2).min(1).mean()*1000),
                            update=float(((h-prior)[ok]*diff).sum()/max(1e-10,(diff*diff).sum()))))
        else: out.append(None)
        cube=cube[row,:,x[row,j+1]]
    return out

@torch.no_grad()
def main(mode,gid,home):
    g=Grammar(int(gid),mode)
    for s in [0,1]:
        name=f'g{gid}s{s}'
        model=load(g,s,Path('out/compose')/mode/name,'12000.pt')
        out=uncertain(model,g) if mode=='uncertain' else [sibling(model,g,r) for r in [1,0]]
        (Path(home)/(name+'.json')).write_text(json.dumps(out,allow_nan=False))
        print(s,'done')
    print('complete')
main(*sys.argv[1:])
