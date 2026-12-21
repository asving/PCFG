class Lookup:
    offset=0
    vocab=8
    k=7
    t=17
    def __init__(self,width,seed):
        self.width=width
        self.r=1
        self.pick=np.array([],int)
        self.table=np.random.default_rng(31241+seed).integers(2,size=2**width,dtype=np.uint8)
        self.seen=np.zeros(len(self.table),bool)
        self.log=[]
    def index(self,z):
        return z[:,:self.width//2]@(4**np.arange(self.width//2))
    def draw(self,rng,b,active,frac=1.):
        x=rng.integers(4,size=(b,16))
        ix=self.index(x)
        if b==2560: self.seen[ix]=True
        return np.column_stack([np.full(b,7),x,5+self.table[ix]])
    def oracle(self,x,active,frac=1.):
        ref=np.zeros((len(x),17,7))
        ref[:,:16,:4]=.25
        ref[np.arange(len(x)),16,5+self.table[self.index(x[:,1:])]]=1
        assert np.all(ref[np.arange(len(x))[:,None],np.arange(17),x[:,1:]]>0)
        return ref
original_evaluate=evaluate
def evaluate(model,g,x,ref):
    a=original_evaluate(model,g,x,ref)
    seen=g.seen[g.index(x[:,1:])]
    a['coverage']=float(seen.mean())
    if not seen.all(): a['unseen_acc']=original_evaluate(model,g,x[~seen],ref[~seen])['acc']
    return a
if __name__=='__main__':
    i,seed,home=sys.argv[1:]
    width=[4,8,12,16,20,24][int(i)]
    seed=int(seed)
    with torch.cuda.stream(torch.cuda.Stream()):
        fit(Lookup(width,seed),seed,'table',Path(home)/f'lookup{seed}')
    torch.cuda.synchronize()
    print('complete')
