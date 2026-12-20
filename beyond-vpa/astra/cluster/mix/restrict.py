# Select a single within-span topology per height, before training, independent of rule.
class Restricted(Grammar):
    def __init__(self,g=0,kind='balanced'):
        super().__init__(g,kind)
        for i,group in enumerate(self.groups[:5]):
            o=self.rec[0,self.focus[group],group]
            sub=self.role[group[:,None],o[:,None]+np.arange(29)]
            shapes,ids=np.unique(sub,axis=0,return_inverse=True)
            selected=group[ids.ravel()==len(shapes)//2]
            assert len(selected)==6
            self.groups[i]=selected
            self.mass[group]=0
            self.mass[selected]=.1/6
        ids=np.zeros(len(self.role),int)
        for t in range(self.t):
            nxt=4*ids+self.role[:,t]
            cnt=np.bincount(nxt,self.mass,minlength=4*(ids.max()+1)).reshape(-1,4)
            self.law[:,t]=cnt[ids]/cnt[ids].sum(1,keepdims=True).clip(min=1e-100)
            _,ids=np.unique(nxt,return_inverse=True)
            ids=ids.ravel()
        assert np.allclose(self.law[np.arange(len(ids))[:,None],np.arange(self.t),self.role].prod(1),self.mass)
Grammar=Restricted
