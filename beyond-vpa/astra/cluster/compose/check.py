from law import *
def decode(g,z,idx):
    # Independent recursive stack. Verify inverse labels and full string density.
    stack=[]; factors=1.; found={}
    for t,v in enumerate(z):
        if 4<=v<6:
            stack.append([v-4])
            factors*=.5
        elif v>=6:
            tag,l,r=stack.pop()
            factors*=.9 if tag==v-6 else .1
            r^=tag*2 if g.key else 0
            valid=(g.rules[len(stack)]==[l,r]).all(-1)
            assert valid.sum()==1
            state=np.where(valid)[0][0]
            found[t]=state
            if stack: stack[-1].append(state)
        else:
            stack[-1].append(v)
    assert not stack
    return factors/(4*2**11),found

for gid in range(3):
    for mode in MODES:
        g=Grammar(gid,mode)
        rng=np.random.default_rng(815)
        x,m=g.draw(rng,512,True)
        ref=g.exact(x,m)
        rows=np.arange(len(x))[:,None]
        mass=ref[rows,np.arange(34),x[:,1:]].prod(1)
        if mode not in ('route','uncertain'):
            for j,(z,idx) in enumerate(zip(x[:,1:],m['idx'])):
                f,states=decode(g,z,idx)
                for t,label in states.items(): assert m['labels'][j,g.node[idx,t]]==label
                assert abs(mass[j]/f*(1 if g.fixed else 40)-1)<1e-10
            levels=g.rungs(m)
            assert np.allclose(levels[:,-1],g.prior(m)[rows,g.lnode[m['idx']]])
            a=np.diff(levels,axis=1)
            print(gid,mode,'rung energy',np.round(np.mean((a*a).sum(-1),axis=(0,2)),4))
        elif mode=='uncertain':
            for j,(z,idx) in enumerate(zip(x[:,1:],m['idx'])):
                prob=0.
                for v in (0,1):
                    alt=z.copy()
                    ix=idx^v
                    alt[g.leaf[ix]]=z[g.leaf[idx]]
                    # Inner open and close tags move around the 3-leaf rotation.
                    for old,new in zip(g.internal[idx],g.internal[ix]):
                        alt[g.op[ix,new]]=z[g.op[idx,old]]
                        alt[g.cl[ix,new]]=z[g.cl[idx,old]]
                    try: prob+=[.75,.25][v]*decode(g,alt,ix)[0]/40
                    except AssertionError: pass
                assert abs(prob/mass[j]-1)<1e-10
        else:
            for j,(z,idx) in enumerate(zip(x[:,1:],m['idx'])):
                ids=g.internal[idx]
                echoes=z[g.cl[idx,ids]]-6
                prob=(.5**11)*(.25**12)/40*np.prod(np.where(echoes==m['tags'][j,ids],.9,.1))
                assert abs(prob/mass[j]-1)<1e-10
print('ok')
