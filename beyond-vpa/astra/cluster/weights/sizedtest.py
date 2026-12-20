def joint(g,x):
    n=g.n
    if g.kind=='switch':
        paths=np.arange(n)>=np.arange(1,n+1)[:,None]
        paths=np.vstack([paths,~paths]).astype(int)
    else:
        paths=(np.arange(g.support)[:,None]>>g.index)%2
    state=tensor(paths)
    field=math.log(.68/.32)*(2*tensor(x[:,1:3*n+1]).reshape(len(x),n,3).sum(2)-3)
    return (field@state.T).softmax(-1),state

if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    g=Sized(kind,16)
    x=g.draw(np.random.default_rng(814903),8192)
    tar=targets(g,x)
    result={'top':tar[-1].tolist()}
    for step in (0,6000):
        m=net_at(g,Path('out/growth_wt')/kind,seed,6,step)
        rows=probe(g,x,m,tar,True)
        result[str(step)]=rows
        print(step,'frame,query,full',[(np.mean(r['filt']),np.mean(r['query']),r.get('distributed_full')) for r in rows])
    result['own']=patch(m,g,'own')
    result['past']=patch(m,g,'past')
    print(result['past'])
    (home/f'sizedtest{seed}.json').write_text(json.dumps(result,allow_nan=False))
    print('complete')
