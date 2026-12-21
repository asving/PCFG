"""One bit chooses which adjacent pair of runs has equal length."""
import numpy as np
class Runs:
    vocab,k,t,offset=6,4,48,0
    p=.2
    def __init__(self,shown): self.shown=shown
    def sample(self,rng,n,exact=False):
        first=rng.integers(2,size=n)
        aux=rng.integers(2,size=n)
        bit=first if self.shown else aux
        i,m=rng.geometric(self.p,(2,n))
        j=np.where(first,i,m)
        k=np.where(first,m,j)
        t=np.arange(self.t)[None,:]
        a=i[:,None]; b=j[:,None]; c=k[:,None]
        y=(t>=a).astype(int)+(t>=a+b)+(t>=a+b+c)
        x=np.column_stack([4+bit,y[:,:-1]])
        y[t>a+b+c]=-100
        if not exact: return np.stack([x,y],1)
        # Given t letters. Left branch has a=b, right branch has b=c.
        r=t-a
        s=r-b
        pc=self.p
        tail=lambda n:(1-pc)**np.maximum(0,n-1)
        # j and i refer to observed completed lengths when they enter a formula.
        lb=(r<=a).astype(float); rb=tail(r)
        lc=(a==b)*tail(s); rc=pc*tail(b)*(s<=b)
        left=np.where(s>0,lc,lb)
        right=np.where(s>0,rc,rb)
        if self.shown:
            left*=bit[:,None]
            right*=1-bit[:,None]
        w=left/(left+right).clip(min=1.e-100)
        p0=np.where(s>0,pc,(r==a).astype(float))
        p1=np.where(s>0,(s==b).astype(float),pc)
        nxt=np.where(r<=0,pc,p0*w+p1*(1-w))
        z=(r>0).astype(int)+(s>0)
        ref=np.eye(4)[z]*(1-nxt[:,:,None])+np.eye(4)[z+1]*nxt[:,:,None]
        ref[:,0]=np.eye(4)[0]
        ok=y>=0
        both=(left*right>0)&ok&(r>0)
        mass=np.where(ok,np.take_along_axis(ref,y.clip(0)[:,:,None],2)[:,:,0],1).prod(1)
        f=pc*tail(i)*pc*tail(m)
        if not self.shown: f*=.5*((i==j).astype(int)+(j==k))
        done=i+j+k<self.t
        assert np.allclose(mass[done],f[done],atol=1.e-14)
        return x,ref,ok,both,nxt,p0,p1,z

def assess(model,pack):
    x,ref,ok,both,nxt,p0,p1,z=pack
    with torch.no_grad():
        val=torch.cat([model(xb) for xb in torch.as_tensor(x,device='cuda').split(512)]).cpu().numpy().astype(float)
    pred=norm(val)
    err=kl(ref,pred)
    out=dict(kl=err[ok].mean())
    for lo,hi in [(1,12),(12,24),(24,48)]:
        out[str(lo)]=err[:,lo:hi][ok[:,lo:hi]].mean()
    if both.any():
        prednext=np.take_along_axis(pred,(z+1)[:,:,None],2)[:,:,0]
        for j in [1,2]:
            m=both&(z==j)
            diff=(nxt-(p0+p1)/2)[m]
            out['bc'[j-1]]=dict(count=int(m.sum()),rate=m.sum()/ok.sum(),kl=err[m].mean(),
                                  mse=1000*((prednext-nxt)[m]**2).mean(),
                                  best=1000*np.minimum((nxt-p0)**2,(nxt-p1)**2)[m].mean(),
                                  equal=1000*(diff**2).mean(),
                                  gain=1+((prednext-nxt)[m]*diff).sum()/(diff**2).sum())
    return out

def outside(seed,shown,home):
    torch.manual_seed(seed)
    g=Runs(shown)
    ev=g.sample(np.random.default_rng(9541),8192,True)
    rng=np.random.default_rng(seed+781)
    net=Model(g,96,6,4).cuda()
    lr=torch.tensor(.0015,device='cuda')
    opt=torch.optim.AdamW(net.parameters(),lr=lr,betas=(.9,.98),fused=True,capturable=True)
    def update(u):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(net(u[:,0]).reshape(-1,4),u[:,1].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    history={}
    for s in range(12001):
        if s in [0,100,250,500,1000,2000,4000,8000,12000]:
            history[s]=assess(net,ev)
            print(seed,shown,s,history[s]['kl'])
        if s==12000: break
        if s%64==0: samples=torch.as_tensor(g.sample(rng,64*64),device='cuda').split(64)
        u=samples[s%64]
        lr.fill_(.0015*min(1,(s+1)/250)*(.5+.5*math.cos(math.pi*s/12000)))
        if s<8: update(u)
        else:
            if s==8:
                static=u.clone()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph): update(static)
            static.copy_(u)
            graph.replay()
    (Path(home)/'result.json').write_text(json.dumps(history,allow_nan=False))

if __name__=='__main__':
    mode,gid,home=sys.argv[1:]
    with torch.cuda.stream(torch.cuda.Stream()):
        outside(int(gid),MODES.index(mode)<3,home)
    torch.cuda.synchronize()
    print('complete')
