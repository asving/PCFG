class Depth(Grammar):
    def __init__(self,g=0,kind='cap'):
        super().__init__(g,'balanced')
        self.original=self.groups
        self.true_mass=self.mass.copy()
        idx=self.groups[-1]
        other=idx[self.rec[5,-1,idx]<=7]
        keep=[0,1,2] if kind=='cap' else [0,2,4]
        self.groups=[self.original[j] for j in keep]+[other]*3
        self.mass[:]=0
        for group in self.groups[:3]:
            self.mass[group]=.1/len(group)
        self.mass[other]=.7/len(other)
        if kind=='cap':
            assert self.rec[5,-1,self.mass>0].max()==7
        ids=np.zeros(len(self.role),int)
        for t in range(self.t):
            nxt=4*ids+self.role[:,t]
            cnt=np.bincount(nxt,self.mass,minlength=4*(ids.max()+1)).reshape(-1,4)
            self.law[:,t]=cnt[ids]/cnt[ids].sum(1,keepdims=True).clip(min=1e-100)
            _,ids=np.unique(nxt,return_inverse=True)
            ids=ids.ravel()
        assert np.allclose(self.law[np.arange(len(ids))[:,None],np.arange(self.t),self.role].prod(1),self.mass)
