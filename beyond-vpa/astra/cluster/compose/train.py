torch.set_num_threads(1)
def pack(g,b,canonical,rseed=815):
    x,m=g.draw(np.random.default_rng(rseed),b,True,canonical)
    ref=g.exact(x,m)
    idx=m['idx']; i=np.arange(b)[:,None]
    leaf=g.leaf[idx]
    node=g.internal[idx][:,1:]  # omit root echo
    q=g.cl[idx[:,None],node]
    rungs=None if g.mode in ('route','uncertain') else g.rungs(m)
    return x,ref,leaf,q,rungs

def norm(z):
    p=np.exp(z-z.max(-1,keepdims=True))
    return p/p.sum(-1,keepdims=True)
def kl(p,q):
    return 1000*(p*(np.log(p.clip(1e-100))-np.log(q.clip(1e-100)))).sum(-1)
def metrics(batch,logits):
    x,ref,leaf,q,rungs=batch
    i=np.arange(len(x))[:,None]
    p=ref[i,leaf,:4]
    p=p/p.sum(-1,keepdims=True)
    y=norm(logits[i,leaf,:4])
    answer=norm(logits[i,q,6:8])
    tag=ref[i,q,6:8]
    loss=kl(p,y)
    stat=dict(full=kl(ref,norm(logits)).mean(),leaf=loss.mean(),last=loss[:,-3:].mean(),
              echo=kl(tag,answer).mean(),tag=float(((answer-.5)*(tag-.5)).mean()/.16),
              tagacc=float((answer.argmax(2)==tag.argmax(2)).mean()))
    if rungs is not None:
        delta=np.diff(rungs,axis=1)
        den=(delta**2).sum((0,2,3))
        # Center prediction error at full Bayes to give the oracle exactly one on this sample.
        z=(y-p)[:,None]*delta
        stat['gain']=(1+z.sum((0,2,3))/den).tolist()
        stat['energy']=(den/len(x)/12).tolist()
    return stat

def load(g,seed,home,name):
    model=Model(g,96,6,4).cuda().eval()
    model.load_state_dict(torch.load(home/name,map_location='cuda',weights_only=True))
    return model

def train(gid,seed,mode,home,steps=12000,cuda=True,initial=None,offset=907,save=True,recombine=False):
    torch.manual_seed(seed)
    g=Grammar(gid,mode,'seen' if recombine else False)
    device='cuda' if cuda else 'cpu'
    model=Model(g,96,6,4).to(device)
    if initial is not None: model.load_state_dict(torch.load(initial,map_location=device,weights_only=True))
    rng=np.random.default_rng(offset+seed)
    lr=torch.tensor(.0015,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,betas=(.9,.98),fused=cuda,capturable=cuda)
    def update(z):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(z[:,:-1]).reshape(-1,8),z[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    samples=2048 if cuda else 64
    data={'all':pack(g,samples,False)}
    if recombine: data['new']=pack(Grammar(gid,mode,'new'),samples,False)
    elif not g.fixed and mode!='uncertain': data['same']=pack(g,samples,True)
    ex={k:torch.as_tensor(v[0][:,:-1],device=device) for k,v in data.items()}
    graph=None
    home.mkdir(exist_ok=True,parents=True)
    start=time.monotonic()
    record={}
    for s in range(steps+1):
        if s in [0,50,100,150,200,250,300,400,500,600,750,900,1000,1250,1500,1750,2000,2500,3000,3500,4000,5000,6000,8000,10000,12000,16000,20000,24000,32000,steps]:
            with torch.no_grad():
                record[s]=scores={}
                for k,v in data.items():
                    logits=torch.cat([model(z) for z in ex[k].split(512)]).cpu().numpy().astype(float)
                    scores[k]=metrics(v,logits)
                a=scores['all']
                print(seed,s,round(a['leaf'],3),round(a['tag'],3),np.round(a.get('gain',[]),3),round(time.monotonic()-start,1))
                if (save and s in [500,2000,steps]) or (save is None and s==steps): torch.save(model.state_dict(),home/f'{s}.pt')
        if s==steps: break
        lr.fill_(.0015*min(1,(s+1)/250)*(.5+.5*math.cos(math.pi*s/steps)))
        if s%32==0:
            samples=torch.as_tensor(g.draw(rng,64*32),device=device).split(64)
        z=samples[s%32]
        if not cuda or s<8: update(z)
        else:
            if graph is None:
                static=z.clone()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph): update(static)
            static.copy_(z)
            graph.replay()
    (home/'stats.json').write_text(json.dumps(dict(gid=gid,seed=seed,mode=mode,records=record),allow_nan=False))

if __name__=='__main__':
    mode,gid,home=sys.argv[1:]
    with torch.cuda.stream(torch.cuda.Stream()):
        for s in [0,1]:
            path=Path(home)/f'g{gid}s{s}'
            if not (path/'stats.json').exists(): train(int(gid),s,mode,path)
    torch.cuda.synchronize()
    print('complete')
