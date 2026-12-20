"""Ambiguous attachments with evidence and pair-dependent continuation."""
class Attachment:
    k,vocab,offset,t=10,11,0,12
    def __init__(self,g,kind):
        self.table=np.random.default_rng(g).permutation(np.arange(16)%4).reshape(4,4)
        self.kind=kind

    def params(self,x):
        words=x[:,1:6:2]
        tags=x[:,0:4:2]-4
        label=self.table[words[:,:2],words[:,1:]]//2
        y=.5+.44*(tags+label-1)
        if self.kind=='direct':
            e=np.broadcast_to([.7,.3],y.shape)
        else:
            e=.3+.4*label
        return y,e

    def draw(self,rng,b):
        x=np.empty((b,12),int)
        x[:,::2][:,:3]=4+rng.integers(2,size=(b,3))
        x[:,1:6:2]=rng.integers(4,size=(b,3))
        y,e=self.params(x)
        i,j=np.arange(b),rng.integers(2,size=b)
        x[:,6:11]=6+(rng.random((b,5))<e[i,j,None])
        x[:,11]=8+(rng.random(b)<y[i,j])
        return np.column_stack([np.full(b,10),x])

    def enumerate(self):
        shape=(2,4,2,4,2,4,2,2,2,2,2)
        x=np.stack(np.unravel_index(np.arange(math.prod(shape)),shape),1)
        x[:,::2][:,:3]+=4
        x[:,6:]+=6
        y,e=self.params(x)
        ref=np.zeros((len(x),12,10))
        ref[:,0:6:2,4:6]=.5
        ref[:,1:6:2,:4]=.25
        mass=np.full_like(y,.5/512)
        for t in range(6,11):
            a=(mass*e).sum(1)/mass.sum(1)
            ref[:,t,6]=1-a
            ref[:,t,7]=a
            mass*=np.where(x[:,t,None]==7,e,1-e)
        w=mass.sum(1)
        post=mass/w[:,None]
        p=(post*y).sum(1)
        ref[:,11,8:]=np.stack([1-p,p],1)
        assert np.isclose(w.sum(),1) and np.allclose(ref.sum(2),1)
        assert np.allclose(ref[np.arange(len(w))[:,None],np.arange(11),x].prod(1),w)
        return np.column_stack([np.full(len(x),10),x]),ref,w,post,y

def diagnostics(g):
    x,ref,w,post,y=g.enumerate()
    xdev=torch.as_tensor(x,device='cuda')
    p=ref[:,-1,-1]
    prior=y.mean(1)
    hard=y[np.arange(len(w)),post.argmax(1)]
    def cost(q):
        return 1000*(w@(p*np.log(p/q)+(1-p)*np.log((1-p)/(1-q))))
    # Oracle selecting the closer of the two per-prefix predictive laws in KL.
    kl=p[:,None]*np.log(p[:,None]/y)+(1-p[:,None])*np.log((1-p[:,None])/(1-y))
    best=1000*w@kl.min(1)
    print('uniform',cost(prior),'MAP',cost(hard),'best',best,flush=True)
    @torch.no_grad()
    def report(net):
        lp=torch.cat([net(z) for z in xdev.split(512)]).cpu().double().log_softmax(-1).numpy()
        losses=((ref*(np.log(ref.clip(min=1e-100))-lp)).sum(2)*1000)
        q=np.exp(lp[:,-1,-1])
        d=p-prior
        slope=(w@((q-prior)*d))/(w@(d*d))
        groups=[]
        for r in sorted(set(np.round(post[:,0],6))):
            mask=np.isclose(post[:,0],r,atol=1e-6)&(y[:,0]!=y[:,1])
            z=(y[:,0]-y[:,1])[mask]
            groups.append([float(r),float(np.average((q-y[:,1])[mask]*z,weights=w[mask])/np.average(z*z,weights=w[mask]))])
        return dict(all=float(w@losses.mean(1)),last=float(w@losses[:,-1]),gain=float(slope),groups=groups,
                    prior=cost(prior),hard=cost(hard),best=best)
    return report
