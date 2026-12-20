# Paired-vote test. Fix third vote. Swap 01 <-> 10 (Bayes invariant)
# or change 01 -> 11, 10 -> 00 (Bayes sensitive).
@torch.no_grad()
def swap(m,g,b=4096):
    n=g.n
    rng=np.random.default_rng(7633)
    x=g.draw(rng,b)
    i=rng.integers(n,size=b)
    row=np.arange(b)
    if g.kind=='constant':
        # Conditional on a tie among 3n votes at deepest query.
        i[:]=n-1
        other=np.r_[np.arange(1,3*n-2),3*n]
        x[:,other]=rng.random((b,3*n-2)).argsort(1)<(3*n-2)//2
    j=3*i+1
    x[row,j]=rng.integers(2,size=b)
    x[row,j+1]=1-x[row,j]
    y=x.copy()
    y[row,j]=1-y[row,j]
    z=y.copy()
    z[row,j+1]=1-z[row,j+1]
    q=4*n-i
    def p(X): return g.exact(X)[0][row,q,4]
    delta=p(y)-p(x)
    assert np.max(abs(p(z)-p(x)))<1e-10
    if g.kind=='reveal':
        y[row,j]=x[row,j]
        y[row,j+2]=1-y[row,j+2]
        delta=p(y)-p(x)
    d=tensor(delta)
    Q=torch.as_tensor(q,device='cuda')
    # Individual votes, all three together, past query sites incl. current, all change.
    r=torch.arange(g.t,device='cuda')[None,:]
    j=torch.as_tensor(j,device='cuda')[:,None]
    masks=torch.stack([r==j,r==j+1,r==j+2,(r>=j)&(r<=j+2),r.expand(b,-1)>3*n,r.expand(b,-1)>=0])
    cuts=[1,2,3,5]
    u=torch.zeros((2,len(cuts),len(masks),b),device='cuda')
    def embed(x): return m.tok(torch.as_tensor(x,device='cuda'))+m.pos.weight
    for start in range(0,b,128):
        sl=slice(start,start+128)
        h=embed(np.vstack([v[sl,:-1] for v in [x,y,z]]))
        for t,block in enumerate(m.blocks,1):
            h=block(h)
            if t not in cuts: continue
            a,change,same=h.chunk(3)
            for k,donor in enumerate([change,same]):
                v=torch.where(masks[:,sl,:,None],donor,a).flatten(0,1)
                for op in list(m.blocks)[t:]: v=op(v)
                logits=m.readout(v[torch.arange(len(v),device='cuda'),Q[sl].repeat(len(masks))])
                u[k,cuts.index(t),:,sl]=logits.softmax(-1)[:,4].view(len(masks),-1)
        orig=m.readout(h[:128][torch.arange(128,device='cuda'),Q[sl]]).softmax(-1)[:,4]
        u[:,:,:,sl]-=orig
    return dict(cuts=cuts,change=(u[0]@d/(d@d)).tolist(),swap=(u[1]@d/(d@d)).tolist(),
        rms=(u[1].square().sum(-1)/(d@d)).sqrt().tolist(),base=float(d.square().mean().sqrt()),
        se=((u[0]*d-((u[0]@d)/(d@d))[...,None]*d.square()).norm(dim=-1)/(d@d)).tolist())

if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    g=Law(kind,16)
    m=net_at(g,Path('out/weights')/kind,seed,6,6000)
    result=swap(m,g)
    print(result)
    (home/f'swap{seed}.json').write_text(json.dumps(result,allow_nan=False))
    print('complete')
