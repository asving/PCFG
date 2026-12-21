"""Dyck matching with actions suppressed. Uniform tree conditioned on 2m endpoints."""
class Catalan:
    k,vocab,offset=2,3,0
    kind='catalan'
    def __init__(self,n):
        self.n=self.t=n
        self.m=n//2
        self.count=np.zeros((n+1,n+2))
        self.count[0,0]=1
        for i in range(1,n+1):
            self.count[i,:-1]=self.count[i-1,1:]
            self.count[i,1:]+=self.count[i-1,:-1]
    def draw(self,rng,b):
        n=self.n
        h=np.zeros(b,int)
        stack=np.zeros((b,n+1),int)
        rows=np.arange(b)
        x=np.full((b,n+1),2)
        u=rng.random((n,b))
        bits=rng.integers(2,size=(n,b))
        noise=rng.random((n,b))>.9
        for i in range(n):
            op=u[i]*self.count[n-i,h]<self.count[n-i-1,h+1]
            x[:,i+1]=np.where(op,bits[i],stack[rows,h]^noise[i])
            h+=2*op-1
            stack[rows[op],h[op]]=bits[i,op]
        assert not h.any()
        return x
    def exact(self,x):
        z=x[:,1:]
        n,b=self.n,len(x)
        I=np.zeros((n+1,n+1,b))
        for r in range(n+1):
            I[r,r]=1
            for l in range(r-2,-1,-2):
                for j in range(l+1,r,2):
                    I[l,r]+=np.where(z[:,j]==z[:,l],1.8,.2)*I[l+1,j]*I[j+1,r]
        # Last unmatched opener splits a weighted prefix into a shorter
        # prefix and a balanced interval. Unmatched endpoints are fair.
        P=np.zeros((n+1,n+1,b))
        P[:,0]=I[0]
        for r in range(1,n+1):
            for l in range(r-1,-1,-2):
                P[r,1:]+=P[l,:-1]*I[l+1,r]
        w=np.zeros((b,n,n+1))
        for r in range(n):
            cnt=self.count[n-r-1]
            w[:,r,n]=cnt[1:]@P[r]
            for l in range(r-1,-1,-2):
                w[:,r,l]=(cnt[:-1]@P[l])*I[l+1,r]
        w/=w.sum(2,keepdims=True)
        p=.5*w[:,:,-1]+(w[:,:,:-1]*(.1+.8*z[:,None,:])).sum(2)
        ref=np.stack([1-p,p],2)
        assert np.allclose((2*ref[np.arange(b)[:,None],np.arange(n),z]).prod(1),I[0,n]/self.count[n,0])
        height=P*self.count[n-np.arange(n+1),:n+1,None]
        height/=height.sum(1,keepdims=True)
        return ref,w,height.transpose(2,0,1)
