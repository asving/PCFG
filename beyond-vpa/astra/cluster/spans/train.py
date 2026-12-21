torch.set_num_threads(1)
def law(kind,n):
    return Catalan(n) if kind=='catalan' else Tiles(kind,n)

def score(g,x,data,lp):
    ref=data[0]
    kl=1000*(ref*(np.log(ref.clip(min=1e-99))-lp)).sum(2)
    if g.kind=='catalan':
        pred=np.exp(lp[:,:,1])
        p=ref[:,:,1]
        z=.1+.8*x[:,1:]
        post=data[1]
        vals=np.column_stack([z,np.full(len(x),.5)])
        # Exact prefix prior when all completed edges have likelihood ratio one.
        base=g.prior@vals.T
        base=base.T
        hard=vals[np.arange(len(x))[:,None],post.argmax(2)]
        ablate=None
    else:
        pred=(1+np.exp(lp[:,-g.m:,6])-np.exp(lp[:,-g.m:,5]))*.5
        p=ref[:,-g.m:,6]
        i=np.arange(g.m)[None,::-1]
        z=.1+.8*(x[:,1:g.n+1]%2)
        vals=z[:,np.arange(g.m)[:,None]+np.arange(g.d+1)]
        post=data[2][:,::-1]
        hard=z[np.arange(len(x))[:,None],i+post.argmax(2)]
        base=(g.prior*vals).sum(2)[:,::-1]
        ablate=(data[1]*vals).sum(2)[:,::-1]
    def cost(q):
        return 1000*(p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q))).mean()
    def gain(d):
        return ((pred-base)*d).sum()/max(1e-10,(d*d).sum())
    err=kl[:,-p.shape[1]:]
    return dict(all=kl.mean(),target=err.mean(),late=err[:,err.shape[1]//2:].mean(),
                base=cost(base),hard=cost(hard),gain=gain(p-base),bypos=err.mean(0).tolist(),
                no_answers=cost(ablate) if ablate is not None else None)

def prior(g):
    if g.kind=='catalan':
        n=g.n
        w=np.zeros((n,n+1))
        for r in range(n):
            w[r,n]=g.count[r,:-1]@g.count[n-r-1,1:]
            for l in range(r-1,-1,-2):
                w[r,l]=(g.count[l]@g.count[n-r-1])*g.count[r-l-1,0]
        assert np.allclose(w.sum(1),g.count[n,0])
        return w/g.count[n,0]
    a=np.zeros((g.m+1,g.d+1))
    a[0,0]=1
    for i,j,z,p in g.edges: a[i+1,j+z]+=a[i,j]*p
    return a[:-1]

def train(kind,seed,n,L,out,steps=6000,device='cuda'):
    torch.manual_seed(seed)
    g=law(kind,n)
    g.prior=prior(g)
    model=Model(g,64,L,4).to(device)
    cuda=device=='cuda'
    lr=torch.tensor(.0015,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.98),fused=cuda,capturable=cuda)
    rng=np.random.default_rng(seed+907)
    x=g.draw(np.random.default_rng(815),2048 if cuda else 64)
    ref=g.exact(x)
    ex=torch.as_tensor(x[:,:-1],device=device)
    graph=None
    def update(z):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(z[:,:-1]).reshape(-1,g.k),z[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    out.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    record={}
    for s in range(steps+1):
        if s in [0,100,250,500,1000,2000,3000,4000,steps]:
            with torch.no_grad():
                logits=torch.cat([model(z) for z in ex.split(256)])
                lp=logits.cpu().double().log_softmax(-1).numpy()
                record[s]=m=score(g,x,ref,lp)
                print(s,round(m['target'],3),round(m['base'],3),round(m['gain'] or 0,3),round(time.monotonic()-start,1),flush=True)
                if s==steps or (n==24 and L==6 and s in [500,2000]):
                    torch.save(model.state_dict(),out/f'{s}.pt')
        if s==steps: break
        lr.fill_(.0015*min(1,(s+1)/250)*(.5+.5*math.cos(math.pi*s/steps)))
        if s%32==0:
            samples=torch.as_tensor(g.draw(rng,64*32),device=device).split(64)
        z=samples[s%32]
        if not cuda or s<8:
            update(z)
        else:
            if graph is None:
                static=z.clone()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update(static)
            static.copy_(z)
            graph.replay()
    (out/'stats.json').write_text(json.dumps(dict(kind=kind,seed=seed,n=n,L=L,records=record),allow_nan=False))

if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in [24,12,36]:
            for L in [6,2,4]:
                path=Path(home)/f'n{n}L{L}s{seed}'
                if (path/'stats.json').exists(): continue
                print(kind,path)
                train(kind,int(seed),n,L,path)
    torch.cuda.synchronize()
    print('complete')
