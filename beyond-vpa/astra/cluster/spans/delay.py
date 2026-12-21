class Delay(Tiles):
    def __init__(self,kind,n):
        super().__init__('visible',n)
    def draw(self,rng,b):
        x=super().draw(rng,b)
        n=self.n
        mark=x[:,1:n+1]//2
        assert np.all(mark[:,-1]==0)
        x[:,1:n+2]%=2
        x[:,3:n+2]+=2*mark[:,:-1]
        return x
    def exact(self,x):
        z=x.copy()
        n=self.n
        z[:,1:n+1]%=2
        z[:,1:n]+=2*(x[:,3:n+2]//2)
        z[:,n+1]=4
        old,s,q,a=super().exact(z)
        p=old.copy()
        p[:,:2,:4]=[.5,.5,0,0]
        p[:,2:n,:4]=old[:,:n-2,:4]
        p[:,n]=0
        p[:,n,0]=old[:,n-2,:2].sum(1)
        p[:,n,2]=old[:,n-2,2:4].sum(1)
        assert np.allclose(p.sum(2),1)
        b=np.arange(len(x))[:,None]
        assert np.allclose(p[b,np.arange(self.t),x[:,1:]].prod(1),old[b,np.arange(self.t),z[:,1:]].prod(1),rtol=1e-10,atol=0.)
        return p,s,q,a

@torch.no_grad()
def diag(m,g):
    b=8192
    n=g.n
    x=g.draw(np.random.default_rng(81527),b)
    # Position j is a tile start iff j-1 did not begin a doubleton.
    # This flag arrives at j+1. A causal representation at j cannot see it.
    start=1-x[:,3:n+2]//2
    route=g.exact(x)[2][:,1:][:,::-1].transpose(1,0,2).copy()
    h=m.tok(torch.as_tensor(x[:,:-1],device='cuda'))+m.pos.weight
    vals=[]
    for t in range(len(m.blocks)+1):
        if t: h=torch.cat([m.blocks[t-1](v) for v in h.split(256)])
        vals.append([r2(h[:,2+k:n+1+k].transpose(0,1),tensor(start.T[:,:,None]))['pooled'] for k in (0,1)]+
                    [r2(h[:,n+1:n+g.m].transpose(0,1),tensor(route))['pooled']])
    return vals

def contrast(g):
    b=4096
    n=g.n
    rng=np.random.default_rng(654332)
    x=g.draw(rng,b)
    y=x.copy()
    y[:,3:n+2]=x[:,3:n+2]%2+2*(g.draw(rng,b)[:,3:n+2]//2)
    i=g.m//2
    q=n+g.m-i
    pos=np.arange(g.t)
    regions=np.select([pos<=i,pos<=i+g.d+1,pos<=n+1,pos<q],[0,1,2,3],4)
    a,c=g.exact(x),g.exact(y)
    change=c[0][:,q,-1]-a[0][:,q,-1]
    return x,y,q,regions,tensor(change),tensor(c[2][:,i]-a[2][:,i])

if __name__=='__main__':
    i,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    n=[12,24,36][int(i)]
    law=Delay
    with torch.cuda.stream(torch.cuda.Stream()):
        for L in (6,2,4):
            path=home/f'n{n}L{L}s{seed}'
            if not (path/'stats.json').exists(): train('delay',seed,n,L,path)
    torch.cuda.synchronize()
    if n==24:
        g=Delay('delay',24)
        m=loadnet(g,6,seed,home,6000)
        result=dict(probe=diag(m,g),patch=patch(m,g,contrast(g)))
        (home/f'diag{seed}.json').write_text(json.dumps(result,allow_nan=False))
        print(result)
    print('complete')
