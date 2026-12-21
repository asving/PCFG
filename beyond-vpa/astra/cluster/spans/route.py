def isolate(g,b):
    # Pure boundary change with every possible payload identical in the pair.
    rng=np.random.default_rng(907257)
    n=g.n
    x=g.draw(rng,b)
    y=x.copy()
    pos=np.arange(g.t)
    if g.kind=='catalan':
        q=n-1
        # The last endpoint can only match an even zero-based endpoint.
        # Flip a subset of odd endpoints, leaving even payloads unchanged.
        y[:,2:n//2+1:2]=1-y[:,2:n//2+1:2]
        regions=np.where(pos%2==0,np.where(pos<=n//2,0,3),np.where(pos<=n//2,1,2))
        regions[pos>=q]=4
        def sel(d): return d[1][:,-1,0:n:2]
        vals=.1+.8*x[:,1:n:2]
    else:
        i=g.m//2
        q=n+g.m-i
        if g.kind=='visible':
            y[:,1:n+1]=x[:,1:n+1]%2+2*(g.draw(rng,b)[:,1:n+1]//2)
        else:
            y[:,i+1:i+g.d+2]=2*rng.integers(2,size=(b,g.d+1))+x[:,i+1:i+g.d+2]%2
        regions=np.select([pos<=i,pos<=i+g.d+1,pos<=n,pos<q],[0,1,2,3],4)
        def sel(d): return d[2][:,i]
        vals=.1+.8*(x[:,i+1:i+g.d+2]%2)
    a,c=g.exact(x),g.exact(y)
    change=c[0][:,q,-1]-a[0][:,q,-1]
    diff=sel(c)-sel(a)
    assert np.allclose((diff*vals).sum(1),change)
    return x,y,q,regions,tensor(change),tensor(diff)

if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    g=law(kind,24)
    x=g.draw(np.random.default_rng(3801),8192)
    tar=targets(g,x)
    iso=isolate(g,4096)
    past=paired(g,4096)
    record={}
    for step in (0,6000,24000):
        m=loadnet(g,6,seed,home if step==24000 else Path('out/spans')/kind,step)
        rec=dict(isolate=patch(m,g,iso))
        print(step,rec)
        if step==24000:
            rec['probe']=probe(g,m,x,tar)
            rec['patch']=patch(m,g,past)
        record[step]=rec
    (home/f'route{seed}.json').write_text(json.dumps(record,allow_nan=False))
    print('complete')
