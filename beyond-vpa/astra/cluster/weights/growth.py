class Sized(Law):
    def __init__(self,kind,n):
        super().__init__('linear' if kind=='switch' else 'iid',n)
        self.kind=kind
        if kind=='switch':
            for i,a in enumerate(self.trans,1):
                h=1/(n-i+1)
                a[0,[0,3]]=1-h,h
                a[1,[1,2]]=1-h,h
            self.support=2*n
        else:
            k=1+int(math.log2(n)) if kind=='block' else math.ceil(math.sqrt(n))
            self.support=2**k
            self.index=np.arange(n)*k//n
            for i in range(1,n):
                if self.index[i]==self.index[i-1]: self.trans[i-1]=np.eye(2)

    def draw(self,rng,b):
        n=self.n
        if self.kind=='switch':
            z=rng.integers(2,size=(b,1))^(np.arange(n)>=rng.integers(1,n+1,size=(b,1)))
        else:
            z=rng.integers(2,size=(b,self.index[-1]+1))[:,self.index]
        votes=z[:,:,None]^(rng.random((b,n,3))>=self.votes)
        y=z[:,::-1]^(rng.random((b,n))>=.90)
        return np.column_stack([np.full(b,5),votes.reshape(b,-1),np.full(b,2),3+y])

    def check(self):
        n=self.n
        if self.kind=='switch':
            paths=np.arange(n)>=np.arange(1,n+1)[:,None]
            paths=np.vstack([paths,~paths]).astype(int)
        else:
            paths=(np.arange(self.support)[:,None]>>self.index)%2
        assert len(np.unique(paths,axis=0))==self.support
        x=self.draw(np.random.default_rng(7633),2048)
        ref,f,s,q=self.exact(x)
        w=np.ones((len(x),len(paths)))/len(paths)
        err=0
        for t in range(4*n+1):
            if t==3*n:
                err=max(err,np.abs(w@paths-s@self.bits).max())
                ent=-(w*np.log2(w)).sum(1).mean()
                continue
            i=t//3 if t<3*n else 4*n-t
            r=.68 if t<3*n else .9
            base=0 if t<3*n else 3
            err=max(err,np.abs(ref[:,t,base+1]-(1-r+(2*r-1)*(w@paths[:,i]))).max())
            w*=np.where(x[:,t+1,None]==base+paths[:,i],r,1-r)
            w/=w.sum(1,keepdims=True)
        assert err<1e-10
        return dict(error=float(err),entropy=float(ent),support=self.support)

if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    Law=Sized
    checks={}
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (16,8,32):
            checks[n]=Sized(kind,n).check()
            print(n,checks[n])
            for L in (6,2,4):
                path=home/f'n{n}L{L}s{seed}'
                if not (path/'stats.json').exists():
                    train(kind,seed,n,L,path)
        (home/f'check{seed}.json').write_text(json.dumps(checks))
    torch.cuda.synchronize()
    print('complete')
