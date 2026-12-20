from mix import *
for kind in ['balanced','latin']:
    for seed in range(3):
        g=Grammar(seed,kind)
        assert np.array_equal(np.bincount(g.table.ravel()),[4]*4)
        if kind=='latin':
            assert all(len(set(r))==4 for r in list(g.table)+list(g.table.T))
        prod=g.law[np.arange(len(g.mass))[:,None],np.arange(g.t),g.role].prod(1)
        assert np.allclose(prod,g.mass,rtol=1e-12,atol=0)
        x,ref,m=g.draw(np.random.default_rng(42),500,True)
        k,q,h,T,L=focus(g,m)
        assert np.all(np.bincount(h)[3:]==50)
        # Reconstruct the observed derivation in a separate stack parser.
        for i,row in enumerate(x[:,1:]):
            stack=[]
            prob=g.mass[m['idx'][i]]/(4**10*2**9)
            for t,w in enumerate(row):
                if w<4:
                    stack.append((1,w,0))
                elif w<6:
                    stack.append(w-4)
                elif w==6:
                    b,v,j=stack.pop()
                    a,u,d=stack.pop()
                    tag=stack.pop()
                    lab=g.table[u,v]
                    height=1+max(d,j)
                    stack.append((a+b,lab,height))
                    p=.5+.22*(2*tag-1)+.22*(2*(lab//2)-1)
                    if a+b==8:
                        assert (h[i],T[i],L[i],q[i])==(height,2*tag-1,2*(lab//2)-1,t+1)
                else:
                    assert abs(ref[i,t,8]-p)<1e-12
                    prob*=p if w==8 else 1-p
            assert len(stack)==1 and stack[0][0]==10
            assert abs(ref[i,np.arange(37),row].prod()/prob-1)<1e-11
        print(kind,seed,'all shape masses, 500 full strings, decoder OK',g.table.tolist())
