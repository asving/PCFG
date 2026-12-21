def reordered(g,b):
    rng=np.random.default_rng(46381)
    n=g.n
    x=g.draw(rng,b)
    y=x.copy()
    pos=np.arange(g.t)
    if g.kind=='catalan':
        q=n-1
        z=x[:,2:n//2+1:2]
        y[:,2:n//2+1:2]=np.take_along_axis(z,rng.random(z.shape).argsort(1),axis=1)
        assert np.all(y[:,2:n:2].sum(1)==x[:,2:n:2].sum(1))
        regions=np.where(pos%2==0,np.where(pos<=n//2,0,3),np.where(pos<=n//2,1,2))
        regions[pos>=q]=4
        def sel(d): return d[1][:,-1,0:n:2]
        vals=.1+.8*x[:,1:n:2]
    else:
        i=g.m//2
        q=n+g.m-i
        mark=x[:,1:n+1]//2
        if g.kind=='visible':
            # Reverse tile order with deterministic marks. Reverse endpoint roles too.
            new=np.column_stack([mark[:,n-2::-1],np.zeros(b,int)])
        else: new=mark[:,::-1]
        y[:,1:n+1]=x[:,1:n+1]%2+2*new
        assert np.all(mark.sum(1)==new.sum(1))
        if g.kind!='visible': assert np.all((np.diff(mark)!=0).sum(1)==(np.diff(new)!=0).sum(1))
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
    iso=reordered(g,4096)
    record={}
    for step in (6000,24000):
        m=loadnet(g,6,seed,Path('out/longsp' if step==24000 else 'out/spans')/kind,step)
        record[step]=patch(m,g,iso)
        print(step,record[step])
    (home/f'shuffle{seed}.json').write_text(json.dumps(record,allow_nan=False))
    print('complete')
