if 'Law' not in globals():
    from law import *
    from blocks import Model
    import torch
    from torch.nn import functional as F
torch.set_num_threads(1)

def local_post(g,x):
    bits=x[:,1:3*g.n+1].reshape(len(x),-1,3)
    a=np.where(bits,g.votes,1-g.votes).prod(2)
    b=np.where(bits,1-g.votes,g.votes).prod(2)
    return a/(a+b)

def score(g,x,ref,lp):
    kl=1000*(ref*(np.log(ref.clip(min=1e-99))-lp)).sum(2)
    p=ref[:,-g.n:,4]
    pred=(1+np.exp(lp[:,-g.n:,4])-np.exp(lp[:,-g.n:,3]))/2
    base=.1+.8*local_post(g,x)[:,::-1]
    def gain(d):
        return float(((pred-.5)*d).sum()/max(1e-9,(d*d).sum()))
    result=dict(all=kl.mean(),votes=kl[:,:3*g.n].mean(),ret=kl[:,-g.n:].mean(),
                first=kl[:,-g.n],last=kl[:,-1],local=gain(base-.5),
                extra=gain(p-base) if g.kind not in ('iid','reveal') else None,
                local_cost=1000*(p*np.log(p/base)+(1-p)*np.log((1-p)/(1-base))).mean(),
                by_frame=kl[:,-g.n:].mean(0).tolist())
    for k in ('first','last'): result[k]=result[k].mean()
    return result

def train(kind,seed,n,L,out,steps=6000,device='cuda'):
    torch.manual_seed(seed)
    g=Law(kind,n)
    model=Model(g,64,L,4).to(device)
    cuda=device=='cuda'
    lr=torch.tensor(.0015,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.98),fused=cuda,capturable=cuda)
    rng=np.random.default_rng(seed+907)
    x=g.draw(np.random.default_rng(815),2048 if cuda else 64)
    ref=g.exact(x)[0]
    ex=torch.as_tensor(x[:,:-1],device=device)
    graph=None
    def update(z):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(z[:,:-1]).reshape(-1,5),z[:,1:].reshape(-1))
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
                print(s,round(m['ret'],3),round(m['local'],3),round(m['extra'] or 0,3),round(time.monotonic()-start,1),flush=True)
                if s==steps or (n==16 and L==6 and s in [500,2000]):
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
        for n in [16,8,32]:
            for L in [6,2,4]:
                path=Path(home)/f'n{n}L{L}s{seed}'
                if (path/'stats.json').exists(): continue
                print(kind,path)
                train(kind,int(seed),n,L,path)
    torch.cuda.synchronize()
    print('complete')
