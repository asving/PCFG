"""Dense, singleton-mixture and progressive exposure to a sign composition."""
import math,sys,time,json
import numpy as np
from pathlib import Path
torch.set_num_threads(1)
class Product:
    offset=0
    vocab=8
    k=7
    t=17
    def __init__(self,r,g):
        self.r=r
        self.pick=np.random.default_rng(8149+g).integers(2,size=r)
    def draw(self,rng,b,active,frac=1.):
        x=rng.integers(4,size=(b,16))
        r=self.r
        if active<r:
            skip=(rng.random((b,r)).argsort(1).argsort(1)>=active)&(rng.random((b,1))<frac)
            x[:,:r][skip]=4
        y=((x[:,:r]>>self.pick)&1).sum(1)%2
        return np.column_stack([np.full(b,7),x,5+y])
    def oracle(self,x,active,frac=1.):
        # Posterior over the two possible active counts from the observed mask pattern.
        b,r=len(x),self.r
        ref=np.zeros((b,17,7))
        wt=np.tile(np.array([frac,1-frac],dtype=float),(b,1))
        total=np.array([active,r])
        used=np.zeros((b,1),int)
        for t in range(r):
            p=np.clip((total-used)/(r-t),0,1)
            u=(wt*p).sum(1)
            ref[:,t,:4]=u[:,None]/4
            ref[:,t,4]=1-u
            seen=(x[:,t+1:t+2]!=4)
            wt*=np.where(seen,p,1-p)
            wt/=wt.sum(1,keepdims=True)
            used+=seen
        ref[:,r:16,:4]=.25
        z=x[:,1:1+r]
        truth=(((z%4)//(2**self.pick))%2).sum(1)%2
        ref[np.arange(b),16,5+truth]=1
        assert np.all(ref[np.arange(b)[:,None],np.arange(17),x[:,1:]]>0)
        return ref

def evaluate(model,g,x,ref):
    with torch.no_grad():
        lp=torch.cat([model(v) for v in torch.as_tensor(x[:,:-1],device='cuda').split(256)]).cpu().double().log_softmax(-1).numpy()
    kl=1000*(ref*(np.log(ref.clip(min=1e-100))-lp)).sum(2)
    return dict(all=kl.mean(),last=kl[:,-1].mean(),acc=(lp[:,-1].argmax(1)==x[:,-1]).mean(),
                corr=np.mean((np.exp(lp[:,-1,6])-np.exp(lp[:,-1,5]))*(2*x[:,-1]-11)))

def fit(g,seed,mode,path,steps=8000):
    torch.manual_seed(seed)
    m=Model(g,64,4,4).cuda()
    rng=np.random.default_rng(seed+907)
    lr=torch.tensor(.0015,device='cuda')
    opt=torch.optim.AdamW(m.parameters(),lr=lr,betas=(.9,.98),fused=True,capturable=True)
    def update(z):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(z[:,:-1]).reshape(-1,g.k),z[:,1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
    test=g.draw(np.random.default_rng(8325),8192,g.r)
    ref=g.oracle(test,g.r)
    single=g.draw(np.random.default_rng(8326),4096,1)
    oracle1=g.oracle(single,1)
    graph=None
    record={}
    start=time.monotonic()
    for s in range(steps+1):
        if s in [0,250,500,1000,2000,4000,6000,8000,steps]:
            record[s]=a=evaluate(m,g,test,ref)
            a['singleton']=evaluate(m,g,single,oracle1)
            print(path.name,s,round(a['last'],2),round(a['acc'],3),round(a['singleton']['acc'],3),round(time.monotonic()-start,1))
        if s==steps: break
        if s%32==0:
            active,frac=g.r,1.
            if mode=='witness': active,frac=1,.20
            if mode=='staged': active=min(g.r,1+s*g.r//(steps*3//4))
            x=g.draw(rng,80*32,active,frac)
            if s%1024==0: g.oracle(x[:128],active,frac)
            chunks=torch.as_tensor(x,device='cuda').split(80)
        lr.fill_(.0015*min(1,(s+1)/250)*(.5+.5*math.cos(math.pi*s/steps)))
        z=chunks[s%32]
        if s<8: update(z)
        else:
            if graph is None:
                static=z.clone()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph): update(static)
            static.copy_(z)
            graph.replay()
    path.with_suffix('.json').write_text(json.dumps(dict(records=record,mode=mode,seed=seed,r=g.r,pick=g.pick.tolist()),allow_nan=False))
    torch.save(m.state_dict(),path.with_suffix('.pt'))

if __name__=='__main__':
    i,seed,home=sys.argv[1:]
    r=[1,2,4,6,8,16][int(i)]
    seed=int(seed)
    with torch.cuda.stream(torch.cuda.Stream()):
        for mode in ('dense','witness','staged'):
            if r==1 and mode!='dense': continue
            fit(Product(r,seed),seed,mode,Path(home)/f'{mode}{seed}')
    torch.cuda.synchronize()
    print('complete')
