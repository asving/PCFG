# Execute concatenated after blocks.py, law.py and train.py definitions.
def net_at(g,home,seed,L,step):
    torch.manual_seed(seed)
    m=Model(g,64,L,4).cuda().eval()
    if step:
        path=home/f'n{g.n}L{L}s{seed}'/f'{step}.pt'
        m.load_state_dict(torch.load(path,map_location='cuda',weights_only=True))
    return m

def tensor(a):
    return torch.as_tensor(a,device='cuda',dtype=torch.float32)

def ridge(x,y,lam=.001,columns=False):
    # Batch over positions. Data axis is penultimate.
    k=x.size(-2)//2
    x=x-x[...,:k,:].mean(-2,keepdim=True)
    y=y-y[...,:k,:].mean(-2,keepdim=True)
    a=x[...,:k,:]
    cov=a.mT@a
    penalty=lam*cov.diagonal(dim1=-1,dim2=-2).mean(-1,keepdim=True).unsqueeze(-1)
    eye=torch.eye(x.size(-1),device=x.device)
    w=torch.linalg.solve(cov+(penalty+1e-6)*eye,a.mT@y[...,:k,:])
    err=(x[...,k:,:]@w-y[...,k:,:]).square().sum(-2)
    var=y[...,k:,:].square().sum(-2)
    if not columns: err,var=err.sum(-1),var.sum(-1)
    return (1-err/var.clamp_min(1e-7)).cpu().numpy()

def joint(g,x):
    n=g.n
    states=(torch.arange(1<<n,device='cuda')[:,None]>>torch.arange(n,device='cuda'))%2
    flips=(states[:,1:]!=states[:,:-1]).sum(1)
    if g.limit is not None:
        states=states[flips==g.limit]
        logprior=0.
    else:
        logprior=math.log(.12/.88)*flips if g.kind=='markov' else 0.
    if g.kind=='reveal':
        field=100*(2*tensor(x[:,3:3*n+1:3])-1)
    else:
        field=math.log(.68/.32)*(2*tensor(x[:,1:3*n+1]).reshape(len(x),n,3).sum(2)-3)
    p=(field@states.float().T+logprior).softmax(-1)
    return p,states.float()

def targets(g,x):
    n=g.n
    _,a,b,c=g.exact(x)
    f,s,q=[tensor(z@g.bits) for z in (a,b,c)]
    local=tensor(local_post(g,x))
    post,states=joint(g,x)
    err=(post.double()@states.double()-s).abs().max().item()
    print("path check",err)
    assert err<1e-5
    # Rank by the *current* posterior at each return, not just at the turn.
    w=post.clone()
    k=min(3,w.size(1))
    top=[]
    for i in reversed(range(n)):
        vals,idx=w.topk(k)
        z=states[idx,i]
        hard=z[:,0]
        trunc=(vals*z).sum(1)/vals.sum(1)
        p=q[:,i]
        assert (w.double()@states[:,i].double()-p).abs().max()<1e-5
        def kl(h):
            a=.1+.8*p
            b=.1+.8*h
            return 1000*(a*(a/b).log()+(1-a)*((1-a)/(1-b)).log()).mean()
        top.append(torch.stack([vals[:,0].mean(),vals.sum(1).mean(),kl(hard),kl(trunc)]))
        if i:
            w*=torch.where(tensor(x[:,4*n+1-i,None])==states[:,i]+3,.9,.1)
            w/=w.sum(1,keepdim=True)
    return f,s,q,local,post,torch.stack(top).cpu().numpy()

@torch.no_grad()
def probe(g,x,m,tar,wide):
    n=g.n
    f,s,q,local,post,_=tar
    h=m.tok(torch.as_tensor(x[:,:-1],device='cuda'))+m.pos.weight
    data=[]
    for layer in range(len(m.blocks)+1):
        if layer:
            h=torch.cat([m.blocks[layer-1](v) for v in h.split(256)])
        src=h[:,3:3*n+1:3]
        turn=h[:,3*n+1]
        qry=h[:,3*n+1:].flip(1)
        # 1 ridge per position, including all 3 vote tokens and all query tokens
        all_y=torch.cat([f,s,q,local],1)
        a=ridge(h.transpose(0,1).contiguous(),all_y,columns=True)
        a=a.reshape(h.size(1),4,n)
        i=np.arange(n)
        d=dict(filt=a[3*i+3,0,i].tolist(),smooth=a[3*i+3,1,i].tolist(),
               query=a[4*n-i,2,i].tolist(),local=a[3*i+3,3,i].tolist(),
               turn=a[3*n+1,1].tolist(),forward_map=a[:,0,:].tolist(),smooth_map=a[:,1,:].tolist(),
               query_map=a[:,2,:].tolist())
        # Test residual information beyond the local vote total. One-hot bins can fit any local function.
        votes=tensor(x[:,1:3*n+1]).reshape(len(x),n,3).sum(2)
        bins=F.one_hot(votes.long(),4).float()
        X=torch.cat([src,bins*3],2).transpose(0,1)
        extra=(f-local).T[:,:,None]
        if g.kind not in ('iid','reveal'):
            d['extra']=ridge(X,extra).tolist()
        if wide and layer in (0,1,len(m.blocks)//2,len(m.blocks)-1,len(m.blocks)):
            # Full posterior over paths. For wide output, solve for the test-to-train kernel once.
            def joint_score(v,lam):
                k=len(x)//2
                v=v-v[:k].mean(0)
                cov=v[:k].T@v[:k]
                w=torch.linalg.solve(cov+torch.eye(v.shape[1],device='cuda')*(lam*cov.diag().mean()+1e-6),v[:k].T)
                test=v[k:]@w
                # Center targets via weight adjustment
                test+=(1-test.sum(1,keepdim=True))/k
                est=test@post[:k]
                return float(1-(est-post[k:]).square().sum()/(post[k:]-post[:k].mean(0)).square().sum())
            for key,v in [('turn',turn),('distributed',src.flatten(1)),('pool',src.mean(1)),('last',src[:,-1])]:
                lam=.015 if key=='distributed' else .001
                d[key+'_marg']=float(ridge(v,s,lam))
                d[key+'_full']=joint_score(v,lam)
                d[key+'_mean']=float(ridge(v,s.mean(1,keepdims=True),lam))
        data.append(d)
    return data

if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    g=Law(kind,16)
    x=g.draw(np.random.default_rng(814903),8192)
    tar=targets(g,x)
    print('top',tar[-1].mean(0))
    record={'top':tar[-1].tolist()}
    for L,step in [(6,6000),(6,0),(6,500),(6,2000),(2,6000),(4,6000)]:
        m=net_at(g,home,seed,L,step)
        rows=probe(g,x,m,tar,L==6 and step in (0,6000))
        record[f'L{L}_{step}']=rows
        print(L,step,[(round(np.mean(r['filt']),3),round(np.mean(r['query']),3),round(r.get('distributed_full',0),3)) for r in rows])
    (home/f'probe{seed}.json').write_text(json.dumps(record,allow_nan=False))
    print('complete')
