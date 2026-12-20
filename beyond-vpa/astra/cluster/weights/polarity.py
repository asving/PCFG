class Polar(Law):
    # vote3 becomes one of 0,1,6,7. Same turn and return vocab.
    k=vocab=8
    def draw(self,rng,b):
        x=super().draw(rng,b)
        m=rng.integers(2,size=(b,self.n))
        x[:,3:3*self.n+1:3]+=6*m
        x[:,-self.n:]=3+((x[:,-self.n:]-3)^m[:,::-1])
        return x
    def unmask(self,x):
        z=x.copy()
        m=z[:,3:3*self.n+1:3]//6
        z[:,3:3*self.n+1:3]%=6
        z[:,-self.n:]=3+((z[:,-self.n:]-3)^m[:,::-1])
        return z,m
    def exact(self,x):
        z,m=self.unmask(x)
        p,a,b,c=super().exact(z)
        q=np.zeros(p.shape[:2]+(8,))
        q[:,:,:5]=p
        q[:,2:3*self.n:3,:2]*=.5
        q[:,2:3*self.n:3,6:]=q[:,2:3*self.n:3,:2]
        q[:,-self.n:,3:5]=np.where(m[:,::-1,None],p[:,-self.n:,3:5][:,:,::-1],p[:,-self.n:,3:5])
        assert np.allclose(q.sum(2),1)
        return q,a,b,c

def polar_score(g,x,ref,lp):
    z,m=g.unmask(x)
    kl=1000*(ref*(np.log(ref.clip(min=1e-99))-lp)).sum(2)
    return dict(all=kl.mean(),ret=kl[:,-g.n:].mean(),local=0,extra=None)
@torch.no_grad()
def polar_probe(m,g,x):
    n=g.n
    z,M=g.unmask(x)
    ref,f,s,q=g.exact(x)
    a,b,c=[v@g.bits-.5 for v in (f,s,q)]
    sign=1-2*M
    assert np.allclose(.5+.8*c*sign,ref[:,-n:,4][:,::-1])
    y=tensor(np.concatenate([a,b,c,a*sign,b*sign,c*sign,sign],1))
    h=m.tok(torch.as_tensor(x[:,:-1],device='cuda'))+m.pos.weight
    data=[]
    for layer in range(len(m.blocks)+1):
        if layer:
            h=torch.cat([m.blocks[layer-1](v) for v in h.split(256)])
        r=ridge(h.transpose(0,1).contiguous(),y,columns=True).reshape(h.size(1),7,n)
        i=np.arange(n)
        data.append(dict(src=r[3*i+3,:,i].mean(0).tolist(),qry=r[4*n-i,:,i].mean(0).tolist(),turn=r[3*n+1].mean(1).tolist()))
    return data

if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    home=home/f'polar{seed}'
    g=Polar(kind,16)
    score=polar_score
    with torch.cuda.stream(torch.cuda.Stream()):
        train(kind,seed,16,6,home,steps=6000)
    torch.cuda.synchronize()
    x=g.draw(np.random.default_rng(814903),8192)
    results={}
    for step in (0,6000):
        torch.manual_seed(seed)
        m=Model(g,64,6,4).cuda().eval()
        if step: m.load_state_dict(torch.load(home/'6000.pt',weights_only=True))
        results[step]=polar_probe(m,g,x)
        print(step,'frame,query',results[step][-1])
    (home/'test.json').write_text(json.dumps(results,allow_nan=False))
    print('complete')
