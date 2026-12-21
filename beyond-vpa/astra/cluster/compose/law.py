"""Interleaved bracketed random hierarchy, four states, two synonyms."""
import numpy as np
from itertools import combinations
import time,math,sys,json
from pathlib import Path
MODES=['fixed','variable','route','fixedkey','variablekey','uncertain']
def layout(mask):
    roles=[]; nodes=[]
    op=np.full(15,-1)
    cl=np.full(15,-1)
    start=np.full(31,-1)
    end=start.copy()
    def visit(a):
        start[a]=len(roles)
        nodes.append(a)
        if a<7 or (a<15 and mask[a-7]):
            op[a]=len(roles)
            roles.append(1)
            visit(2*a+1)
            visit(2*a+2)
            nodes.append(a)
            cl[a]=len(roles)
            roles.append(2)
        else:
            roles.append(0)
        end[a]=len(roles)-1
    visit(0)
    return roles,nodes,op,cl,start,end

class Grammar:
    k,vocab,t,offset=8,9,34,0
    def __init__(self,g,mode,extra=False):
        self.g,self.mode=g,mode
        self.key=mode.endswith('key')
        self.fixed=mode.startswith('fixed')
        self.mask=np.array([[a in comb for a in range(6)]+[v,1-v] for comb in combinations(range(6),3) for v in (1,0)],int)
        if extra in ('seen','new'):
            halves=[[int(a in c) for a in range(4)] for c in combinations(range(4),2)]
            self.mask=np.array([l+r for i,l in enumerate(halves) for j,r in enumerate(halves)
                                if ((j-i)%6 in [0,3])==(extra=='new')],int)
        elif extra:
            self.mask=np.array([[a in comb for a in range(8)] for comb in combinations(range(8),4) if (6 in comb)==(7 in comb)],int)
        self.canon=0 if extra else np.flatnonzero((self.mask==[1,0,1,0,1,0,1,0]).all(1))[0]
        self.role,self.node,self.op,self.cl,self.start,self.end=map(np.array,zip(*(layout(m) for m in self.mask)))
        self.leaf=np.where(self.role==0)[1].reshape(-1,12)
        self.internal=np.where(self.op>=0)[1].reshape(-1,11)
        self.lnode=np.take_along_axis(self.node,self.leaf,1)
        self.shape=np.eye(3)[self.role]
        if not self.fixed:
            for t in range(self.t):
                _,idx=np.unique(self.role[:,:t],axis=0,return_inverse=True)
                idx=idx.ravel()
                h=np.zeros((len(self.mask),3))
                np.add.at(h,(idx,self.role[:,t]),1)
                self.shape[:,t]=h[idx]/h[idx].sum(1,keepdims=True)
        rng=np.random.default_rng(g+372)
        self.rules=[]
        self.T=np.zeros((4,2,4,4,4))
        for d in range(4):
            x,y=rng.permutation(4),rng.permutation(4)
            pairs=np.stack([np.repeat(x,2),np.stack([y,np.roll(y,1)],1).ravel()],1)
            rules=rng.permutation(pairs).reshape(4,2,2)
            self.rules.append(rules)
            for a in range(4):
                for l,r in rules[a]:
                    for tag in (0,1):
                        self.T[d,tag,a,l,r^(2*tag if self.key else 0)]=.5
        self.rules=np.stack(self.rules)
        self.left=self.T[:,0].sum(-1)
        assert np.allclose(self.left.sum(1),1) and np.allclose(self.T.sum((2,3)),1)
        self.completions=np.zeros((2,4,4,4,4))
        for a in range(4):
            for l,r in self.rules[2,a]:
                for b,c in self.rules[3,l]: self.completions[0,a,b,c,r]+=.25
                for b,c in self.rules[3,r]: self.completions[1,a,l,b,c]+=.25

    def draw(self,rng,b,info=False,canonical=False):
        idx=rng.integers(len(self.mask),size=b)
        if self.fixed or canonical: idx.fill(self.canon)
        tags=rng.integers(2,size=(b,15))
        coins=rng.random((b,15))<.1
        swap=rng.random(b)<.25
        true=idx^swap if self.mode=='uncertain' else idx
        sym=rng.integers(2,size=(b,15))
        labels=np.zeros((b,31),int)
        labels[:,0]=rng.integers(4,size=b)
        for d in range(4):
            a=np.arange(2**d-1,2**(d+1)-1)
            kids=self.rules[d,labels[:,a],sym[:,a]]
            labels[:,2*a+1]=kids[:,:,0]
            labels[:,2*a+2]=kids[:,:,1]^(2*tags[:,a] if self.key else 0)
        if self.mode=='route': labels=rng.integers(4,size=labels.shape)
        row=np.arange(b)[:,None]
        internal=self.internal[idx]
        y=np.empty((b,self.t),int)
        y[row,self.op[idx[:,None],internal]]=4+tags[row,internal]
        y[row,self.cl[idx[:,None],internal]]=6+(tags[row,internal]^coins[row,internal])
        y[row,self.leaf[idx]]=labels[row,self.lnode[true]]
        x=np.column_stack([np.full(b,8),y])
        if not info: return x
        return x,dict(idx=idx,tags=tags,labels=labels,true=true)

    def prior(self,m,levels=4):
        # For an observed leaf, use only its nearest 'levels' ancestors.
        # Earlier complete left siblings decode exactly. Each unobserved ancestor is uniform.
        b=len(m['idx'])
        P=np.full((b,31,4),.25)
        if self.mode=='route': return P
        depth=np.zeros(31,int)
        for a in range(15):
            d=(a+1).bit_length()-1
            r,l=2*a+2,2*a+1
            depth[l:r+1]=d+1
            # One downward pass per starting level for truncated posteriors below.
            p=P[:,a]
            P[:,l]=np.einsum('ij,jk->ik',p,self.left[d])
            v=np.einsum('bi,bij->bj',p,self.T[d,m['tags'][:,a],:,m['labels'][:,l],:])
            P[:,r]=v/v.sum(1,keepdims=True)
        return P

    def rungs(self,m):
        b=len(m['idx'])
        a=self.lnode[m['idx']]
        row=np.arange(b)[:,None]
        levels=[np.full((b,12,4),.25)]
        for _ in range(4):
            p=np.full((b,31,4),.25)
            P=previous if len(levels)>1 else p.copy()
            for u in range(15):
                d=(u+1).bit_length()-1
                l=2*u+1
                p[:,l]=np.einsum('ij,jk->ik',P[:,u],self.left[d])
                v=np.einsum('bi,bij->bj',P[:,u],self.T[d,m['tags'][:,u],:,m['labels'][:,l],:])
                p[:,l+1]=v/v.sum(1,keepdims=True)
            levels.append(p[row,a])
            previous=p
        return np.stack(levels,1)

    def exact(self,x,m):
        idx=m['idx']; b=len(idx)
        p=self.prior(m)
        row=np.arange(b)[:,None]
        shape=self.shape[idx]
        ref=np.zeros((b,self.t,8))
        ref[:,:,4:6]=shape[:,:,1,None]*.5
        ref[:,:,:4]=shape[:,:,0,None]*p[row,self.node[idx]]
        a=self.internal[idx]
        tag=m['tags'][row,a]
        q=self.cl[idx[:,None],a]
        ref[row,q,7]=.1+.8*tag
        ref[row,q,6]=.9-.8*tag
        if self.mode=='uncertain':
            # The last clade has two layouts, with the same two tag/echo factors.
            # Node 6 itself has a known incoming law. The other layout may
            # assign zero probability to this leaf prefix, so use joint masses.
            weights=np.where((idx[:,None]%2)==np.arange(2),.75,.25)
            cube=np.einsum('bi,ba,iacde->bcde',weights,p[:,6],self.completions)
            pos=self.start[idx,13]
            # Conditional on the next symbol being a leaf, display is right-expanded.
            first=np.einsum('i,ba,iacde->bc',np.array([.25,.75]),p[:,6],self.completions)
            ref[np.arange(b),pos,:4]=first*.5
            j=self.leaf[idx,-3:]
            obs=x[row,j+1]
            for t in range(3):
                z=cube.reshape(b,4,-1).sum(-1)
                ref[np.arange(b),j[:,t],:4]=shape[np.arange(b),j[:,t],0,None]*z/z.sum(1,keepdims=True)
                cube=cube[np.arange(b),obs[:,t]]
        assert np.allclose(ref.sum(2),1)
        assert np.all(ref[row,np.arange(self.t),x[:,1:]]>0)
        return ref
