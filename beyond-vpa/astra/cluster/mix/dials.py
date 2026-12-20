"""Variations on the same shape and label source. Keep P(high bit) fixed."""
class Dial(Grammar):
    k,vocab = 11,12
    def __init__(self,g=0,kind='latin'):
        super().__init__(g,kind)
        if MODE=='trade':
            # First off-row and off-column partner with opposite high bit.
            a=self.table
            u,v=next((i,j) for i in range(1,4) for j in range(1,4) if a[i,j]//2!=a[0,0]//2)
            a[0,0],a[u,v]=a[u,v],a[0,0]

    def encode(self,idx,leaves,tags,coins,info=True):
        if MODE=='trade':
            return super().encode(idx,leaves,tags,coins,info)
        # One of 4 symbols. P(high=1) unchanged. Extra evidence within its pair.
        b=len(idx)
        x=np.full((b,self.t),6)
        row=np.arange(b)
        x[row[:,None],self.leaves[idx]]=leaves
        state=x.copy()
        rec=self.rec[:,:,idx]
        label=np.empty_like(tags)
        if info:
            z=self.law[idx]
            ref=np.zeros((b,self.t,11))
            ref[:,:,:4]=z[:,:,0,None]/4
            ref[:,:,4:6]=z[:,:,1,None]/2
            ref[:,:,6]=z[:,:,2]
        for k in range(9):
            o,l,r,q=rec[:4,k]
            state[row,o]=a=self.table[state[row,l],state[row,r]]
            label[k]=a//2
            x[row,o]=4+tags[k]
            # .12 uniform + .44 on the tag half + .44 on exact state or on its half
            p=.03+.22*(np.arange(4)//2==tags[k,:,None])
            if MODE=='rich':
                p=p+.44*(np.arange(4)==a[:,None])
            else:
                p=p+.22*(np.arange(4)//2==a[:,None]//2)
            x[row,q]=7+(coins[k,:,None]>=np.cumsum(p,1)[:,:3]).sum(1)
            if info:
                ref[row,q,7:]=p
                assert np.allclose(p[:,2:].sum(1),.5+.44*(tags[k]+label[k]-1))
        seq=np.column_stack([np.full(b,11),x])
        if not info:
            return seq
        assert np.allclose(ref.sum(2),1)
        assert np.all(ref[row[:,None],np.arange(self.t),x]>0)
        return seq,ref,dict(idx=idx,leaves=leaves,tags=tags,coins=coins,rec=rec,label=label)

if MODE=='trade':
    Dial.k,Dial.vocab=9,10
Grammar=Dial
