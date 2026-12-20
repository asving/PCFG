"""Fresh focus effects, conditional leaf interventions, held-out ablations."""
def sample(g,n,seed):
    rng=np.random.default_rng(seed)
    idx=np.concatenate([rng.choice(group,n) for group in g.groups[:5]])
    return g.encode(idx,rng.integers(4,size=(len(idx),10)),rng.integers(2,size=(9,len(idx))),rng.random((9,len(idx))))

@torch.no_grad()
def predict(net,x,q,drop=None):
    if drop is not None:
        def pre(block,args):
            z=args[0].clone()
            z[...,24*(drop%4):24*(drop%4+1)]=0
            return (z,)
        hook=net.blocks[drop//4].out.register_forward_pre_hook(pre)
    try:
        batches=torch.as_tensor(x[:,:-1],device='cuda').split(512)
        ans=torch.cat([net(z) for z in batches])[np.arange(len(q)),q].double().softmax(-1).cpu().numpy()
    finally:
        if drop is not None:
            hook.remove()
    return (ans[:,8]-ans[:,7])/.44

def summarize(z):
    return [float(z.mean()),float(z.std(ddof=1)/np.sqrt(len(z)))]

def slopes(v,T,L):
    return np.linalg.lstsq(np.stack([T,L,np.ones_like(T)],1),v,rcond=None)[0][:2].tolist()

def evaluate(net,g,batch,ablate=False):
    x,ref,m=batch
    k,q,h,T,L=focus(g,m)
    i=np.arange(len(x))
    v=predict(net,x,q)
    flip=x.copy()
    o=m['rec'][0,k,i]
    flip[i,o+1]=9-flip[i,o+1]
    tag=(v-predict(net,flip,q))*T/2
    metrics=dict(slopes=slopes(v,T,L),tag=summarize(tag),tag_h=[summarize(tag[h==a]) for a in range(3,8)])
    if ablate:
        _,_,val=sample(g,150,1011)
        u,_,_=g.encode(**{key:val[key] for key in ('idx','leaves','tags','coins')})
        _,a,_,t,l=focus(g,val)
        base=np.array(slopes(predict(net,u,a),t,l))
        changes=base-np.array([slopes(predict(net,u,a,j),t,l) for j in range(16)])
        balance=changes[:,0]-changes[:,1]
        for name,j in [('tag_head',balance.argmax()),('label_head',balance.argmin())]:
            w=predict(net,x,q,int(j))
            metrics[name]=[int(j),slopes(v-w,T,L)]
    return metrics

def variants(g,batch):
    # Draw a uniform leaf within the focus span. Enumerate its conditional law
    # given all other leaves and all earlier outcomes on that span.
    x,ref,m=batch
    k,q,h,T,L=focus(g,m)
    i=np.arange(len(k))
    o=m['rec'][0,k,i]
    leafpos=g.leaves[m['idx']]
    j=(leafpos<o[:,None]).sum(1)+np.random.default_rng(1160).integers(8,size=len(i))
    pos=leafpos[i,j]
    assert ((pos>o)&(pos<q)).all()
    starts=m['rec'][0]
    ends=m['rec'][3]
    below=(starts<pos)&(ends>pos)&(ends<=q)
    depth=below.sum(0)
    assert ((depth>=1)&(depth<=h)).all()
    prob=[]; labels=[]; xx=[]
    for a in range(4):
        leaves=m['leaves'].copy()
        leaves[i,j]=a
        _,r,other=g.encode(m['idx'],leaves,m['tags'],m['coins'])
        labels.append(focus(g,other)[4])
        z=x.copy()
        z[i,pos+1]=a
        xx.append(z)
        prob.append(np.where(below&(ends<q),r[i,ends,x[i,ends+1]],1.).prod(0))
    p=np.stack(prob)
    p/=p.sum(0)
    lab=np.stack(labels)
    delta=lab-(p*lab).sum(0)
    return np.concatenate(xx),np.tile(q,4),p,delta,depth,h

def causal(net,inputs):
    xx,q,p,d,depth,h=inputs
    v=predict(net,xx,q).reshape(4,-1)
    num=(p*d*v).sum(0)
    den=(p*d**2).sum(0)
    def score(sel):
        a,b=num[sel],den[sel]
        gain=a.mean()/max(b.mean(),1e-12)
        return [len(a),float(b.mean()),float(gain),float((a-gain*b).std()/max(b.mean(),1e-12)/np.sqrt(len(a)))]
    return dict(by_path=[score(depth==j) for j in range(1,8)],by_height=[score(h==j) for j in range(3,8)],total=score(depth>0))

def run(i):
    kind=['balanced','latin'][i//3]
    for folder,cls in [('mix',Grammar),('matched',Restricted)]:
        g=cls(i%3,kind)
        data=sample(g,2000,8154)
        inputs=variants(g,data)
        for seed in range(2):
            out=Path('out')/folder/f'{kind}{i%3}_{seed}'
            for step in (1000,4000,12000):
                model=Model(g,96,4,4).cuda().eval()
                model.load_state_dict(torch.load(out/f'{step}.pt',map_location='cpu',weights_only=True))
                result=evaluate(model,g,data,step==12000)
                result.update(causal(model,inputs))
                (out/f'test{step}.json').write_text(json.dumps(result,allow_nan=False))
                print(out,step,result['slopes'],result['total'],flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]))
