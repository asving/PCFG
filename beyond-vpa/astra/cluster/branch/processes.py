"""Two paired families. score P(next colour | observed prefix). NumPy only."""
import numpy as np


class Turns:
    """A random walk on stacks, false action cues flip independently."""
    def __init__(self, t=32, k=3, cap=5, noise=.1, accuracy=.5):
        self.t, self.k, self.cap = t, k, cap
        self.vocab, self.offset = 2*k+1, 0
        self.noise, self.accuracy = noise, accuracy
        self.emit = (1-noise)*np.eye(k)+noise/k
        self.up = np.array([1.]+[.5]*(cap-1)+[0.])
        self.widths = [k**d for d in range(cap+1)]

    def sample(self,rng,b):
        t,k = self.t,self.k
        act, refresh, flip = rng.random((3,b,t))
        colour = rng.integers(k,size=(b,t))
        mem = np.zeros((b,self.cap),int)
        i,d = np.arange(b),np.zeros(b,int)
        cue,y = np.zeros_like(colour),np.zeros_like(colour)
        for a in range(t):
            push = act[:,a] < self.up[d]
            y[:,a] = np.where(push | (refresh[:,a]<self.noise),colour[:,a],mem[i,d-1])
            mem[i[push],d[push]] = colour[push,a]
            d += 2*push-1
            cue[:,a] = push ^ (flip[:,a]>=self.accuracy)
        x = np.concatenate([np.full((b,1),2*k),2*y[:,:-1]+cue[:,:-1]],1)
        return x,y

    def laws(self,x,windows=()):
        """Index a stack by its base-k contents at each depth, top least significant.
        Unknown past integrates out to uniform iid stack given depth.
        """
        b,t,k = len(x),self.t,self.k
        mass = np.zeros((t,self.cap+1))
        mass[0,0] = 1
        for a in range(1,t):
            mass[a,1:] += mass[a-1,:-1]*self.up[:-1]
            mass[a,:-1] += mass[a-1,1:]*(1-self.up[1:])

        def prior(a):
            return [np.full((b,num),p/num) for p,num in zip(mass[a],self.widths)]

        def predict(w):
            p = np.zeros((b,k))
            for d,h in enumerate(w):
                p += self.up[d]/k*h.sum(1,keepdims=True)
                if d:
                    p += (1-self.up[d])*(h.reshape(b,-1,k).sum(1)@self.emit)
            return p

        def update(w,a):
            colour,bit = x[:,a+1]//2,x[:,a+1]%2
            cp = np.where(bit,self.accuracy,1-self.accuracy)
            z = [np.zeros_like(h) for h in w]
            for d,h in enumerate(w):
                if d<self.cap:
                    z[d+1].reshape(b,-1,k)[np.arange(b),:,colour] += (self.up[d]/k*cp)[:,None]*h
                if d:
                    val = np.einsum('bik,bk->bi',h.reshape(b,-1,k),self.emit[:,colour].T)
                    z[d-1] += ((1-self.up[d])*(1-cp))[:,None]*val
            norm = sum(h.sum(1) for h in z)
            assert np.all(norm>0)
            for h in z:
                h /= norm[:,None]
            return z

        w = prior(0)
        exact = np.empty((b,t,k))
        for a in range(t):
            exact[:,a] = predict(w)
            if a<t-1:
                w = update(w,a)
        out = {'bayes':exact}
        for size in windows:
            p = exact.copy()
            for a in range(size+1,t):
                w = prior(a-size)
                for u in range(a-size,a):
                    w = update(w,u)
                p[:,a] = predict(w)
            out[size] = p
        return out


class Branch:
    """Fixed RHM or random splits. The rule table at length l uses ceil(log2 l).
    'known' receives true split sizes. 'hidden' and 'fixed' get independent decoys.
    """
    def __init__(self,mode='hidden', t=16,k=4,m=2,grammar=0):
        assert mode in ('fixed','known','hidden') and t>=2 and t&(t-1)==0 and m<=k
        self.mode,self.t,self.k,self.m = mode,t,k,m
        self.offset,self.vocab = t-1,k+t
        self.grammar = grammar
        self.rules = self.tables(grammar)

    def tables(self,grammar):
        # Same without-replacement draw order as rhm_race.Grammar(amb=0).
        rng = np.random.default_rng(grammar)
        k,m = self.k,self.m
        levels = []
        for _ in range(self.t.bit_length()-1):
            pairs = [(i,j) for i in range(k) for j in range(k)]
            levels.append(np.array([pairs.pop(rng.integers(len(pairs))) for _ in range(k*m)]).reshape(k,m,2))
        return np.stack(levels[::-1])   # smallest span scale first

    def tree(self,rng,b,fixed):
        # One node per gap between leaves. Use a DFS work stack per sample.
        n = self.t
        i = np.arange(b)
        jobs = np.zeros((b,n,3),int)
        jobs[:,0,1] = n
        jobs[:,0,2] = rng.integers(self.k,size=b)
        height = np.ones(b,int)
        rules = rng.integers(self.m,size=(2*n-1,b))
        draws = rng.random((2*n-1,b))
        y = np.full((b,n),-1)
        outline = np.zeros((b,n-1),int)
        scale = np.array([max(0,(l-1).bit_length()-1) for l in range(n+1)])
        for a in range(2*n-1):
            height -= 1
            start,size,label = jobs[i,height].T
            leaf = size==1
            y[i[leaf],start[leaf]] = label[leaf]
            j = i[~leaf]
            lo,h,p = start[j],size[j],height[j]
            split = h//2 if fixed else 1+(draws[a,j]*(h-1)).astype(int)
            outline[j,lo+split-1] = h
            left,right = self.rules[scale[h],label[j],rules[a,j]].T
            jobs[j,p] = np.stack([lo+split,h-split,right],1)
            jobs[j,p+1] = np.stack([lo,split,left],1)
            height[j] += 2
        assert np.all(outline>=2) and np.all(y>=0) and not height.any()
        return y,outline

    def sample(self,rng,b):
        y,outline = self.tree(rng,b,self.mode=='fixed')
        _,decoy = self.tree(rng,b,False)
        if self.mode!='known':
            outline = decoy
        # The n-1 side tokens encode sizes 2..n, then BOS, then prior leaves.
        x = np.concatenate([outline+self.k-2,np.full((b,1),self.k+self.t-1),y[:,:-1]],1)
        return x,y

    def ancestor_windows(self,outline,levels):
        """Number of preceding leaves within the target's j-th ancestor."""
        assert self.mode in ('fixed','known')
        b,n = len(outline),self.t
        t = np.broadcast_to(np.arange(n),(b,n))
        if self.mode=='fixed':
            return {f'up{j}':t%(2**j) for j in levels}
        # The smaller of the two gaps bounding a subtree leads to its parent.
        gaps = np.pad(outline,((0,0),(1,1)),constant_values=n+1)
        i = np.arange(b)[:,None]
        lo,hi = t,t+1
        widths = {}
        for j in range(1,max(levels,default=0)+1):
            left,right = gaps[i,lo],gaps[i,hi]
            lo,hi = np.where(left<right,hi-left,lo),np.where(right<left,lo+right,hi)
            assert (lo>=0).all() and (hi<=n).all()
            if j in levels:
                widths[f'up{j}'] = t-lo
        return widths

    def laws(self,x,windows=(),levels=()):
        """For each query t, mask all leaves except a prefix or its last w leaves.
        For levels, keep just the past inside the j-th ancestor and the full outline.
        Last two chart axes are node label and candidate target colour.
        """
        n,k,b = self.t,self.k,len(x)
        obs = np.pad(x[:,n:],((0,0),(0,1)))
        outline = x[:,:n-1]-k+2
        rules = self.rules
        def inside(width):
            chart = {}
            eye = np.eye(k)
            for i in range(n):
                leaf = np.ones((b,n,k,k))
                leaf[:,i] = eye
                if np.ndim(width):
                    dist = np.arange(n)-i
                    keep = (dist>0)&(dist<=width)
                    leaf[keep] = eye[obs[:,i]][np.nonzero(keep)[0],:,None]
                else:
                    leaf[:,i+1:i+1+width] = eye[obs[:,i]][:,None,:,None]
                chart[i,1] = leaf
            for size in range(2,n+1):
                rule = rules[(size-1).bit_length()-1]
                for i in range(0,n-size+1):
                    val = np.zeros((b,n,k,k))
                    if self.mode=='fixed' and (size&(size-1) or i%size):
                        continue
                    splits = [size//2] if self.mode=='fixed' else range(1,size)
                    for left in splits:
                        if self.mode=='known':
                            match = outline[:,i+left-1]==size
                            if not match.any():
                                continue
                        l,r = chart[i,left],chart[i+left,size-left]
                        prod = np.zeros_like(val)
                        for a,c in rule.transpose(1,2,0):
                            prod += l[:,:,a,:]*r[:,:,c,:]
                        if self.mode=='known':
                            prod *= match[:,None,None,None]
                        val += prod
                    chart[i,size] = val/(self.m*len(splits) if self.mode=='hidden' else self.m)
            p = chart[0,n].mean(2)
            norm = p.sum(-1,keepdims=True)
            assert np.all(norm>0)
            return p/norm
        widths = self.ancestor_windows(outline,levels) if levels else {}
        return {'bayes':inside(n),**{w:inside(w) for w in windows},
                **{name:inside(w) for name,w in widths.items()}}
