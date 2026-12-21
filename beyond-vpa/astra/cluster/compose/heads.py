"""Measure address selection and causal effects, keeping validation distinct."""
def layouts(g):
    counts=np.zeros((34,34))
    for j in range(40):
        a=g.internal[j,1:]
        counts[g.cl[j,a],g.op[j,a]+1]+=1
    return counts

def pairs(g,b,seed):
    # One open bit per row. Include every internal node except root,
    # measure the first leaf of its right subtree before seeing any right content.
    rng=np.random.default_rng(seed)
    x,m=g.draw(rng,b,True)
    idx=m['idx']; i=np.arange(b)
    a=g.internal[idx,rng.integers(1,11,b)]
    j=g.op[idx,a]+1
    q=g.leaf[idx,((g.leaf[idx]>=g.start[idx,2*a+2][:,None])).argmax(1)]
    y=x.copy()
    y[i,j]^=1
    p=g.prior(m)
    v=p[i,2*a+2]
    w=v[:,[2,3,0,1]] if g.key else v.copy()
    for _ in range(2):
        a=2*a+2 if _==0 else 2*a+1
        mask=g.op[idx,a.clip(max=14)]>=0
        mask &= a<15
        dep=np.floor(np.log2(a+1)).astype(int)
        for d in [2,3]:
            rows=mask&(dep==d)
            w[rows]=w[rows]@g.left[d]
            v[rows]=v[rows]@g.left[d]
    assert np.allclose(v,p[i,g.node[idx,q]])
    sub=g.internal[idx,1:]
    echo=g.cl[idx[:,None],sub]
    return x,y,j,q,w-v,echo,g.op[idx[:,None],sub]+1,m['tags'][i[:,None],sub],m

def tensor(a): return torch.as_tensor(a,device='cuda')
def attention(model,x,q,o):
    h=model.tok(tensor(x[:,:-1]))+model.pos.weight
    addr=[]; mass=[]
    for block in model.blocks:
        Q,K,_=block.qkv(h).view(len(x),34,3,4,24).unbind(2)
        r=torch.arange(len(x),device='cuda')[:,None]
        z=torch.einsum('bnhd,bthd->bnht',Q[r,tensor(q)],K)/math.sqrt(24)
        z.masked_fill_(torch.arange(34,device='cuda')>tensor(q)[:,:,None,None],-torch.inf)
        addr.append((z.argmax(-1)==tensor(o)[:,:,None]).float().cpu().numpy())
        mass.append(z.softmax(-1).gather(-1,tensor(o)[:,:,None,None].expand(-1,-1,4,1)).squeeze(-1).cpu().numpy())
        h=block(h)
    return np.concatenate(addr,2),np.concatenate(mass,2)

def score(model,g,seed,n):
    x,y,j,q,d,echo,o,tags,m=pairs(g,n,seed)
    positions=layouts(g)
    amb=(positions[echo]>0).sum(-1)>1
    att,mass=attention(model,x,np.column_stack([echo,q]),np.column_stack([o,j]))
    best=positions[echo].argmax(-1)
    stat=dict(pos=(best[amb]==o[amb]).mean(),amb=amb.mean(),
              matched=att[:,:-1][amb].mean(0).tolist(),mass=mass[:,:-1][amb].mean(0).tolist(),
              right=att[:,-1].mean(0).tolist(),rightmass=mass[:,-1].mean(0).tolist())
    rows=np.arange(n)
    t=tensor(np.concatenate([x,y])[:,:-1])
    def run():
        z=model(t).cpu().numpy().astype(float)
        u,v=np.split(norm(z[np.tile(rows,2)+np.repeat([0,n],n),np.tile(q,2),:4]),2)
        e=norm(z[rows[:,None],echo,6:8])[...,1]
        effect=v-u
        gain=float((effect*d).sum()/max(1.e-10,(d*d).sum()))
        return [float((((e-.5)*(2*tags-1))/.4)[amb].mean()),gain,float(np.mean((effect**2).sum(1))**.5)]
    stat['base']=run()
    ab=[]; cut=[]
    for h in range(24):
        l,k=divmod(h,4)
        sl=slice(24*k,24*k+24)
        def hook(mod,inputs):
            z=inputs[0].clone()
            if pair:
                z[n:,:,sl]=torch.where((torch.arange(34,device='cuda')>tensor(j)[:,None])[:,:,None],
                                      z[:n,:,sl],z[n:,:,sl])
            else: z[:,:,sl]=0
            return z,
        handle=model.blocks[l].out.register_forward_pre_hook(hook)
        pair=False
        ab.append(run())
        pair=True
        if g.key: cut.append(run()[1])
        handle.remove()
    stat.update(ab=ab,cut=cut,energy=float((d*d).sum()/n))
    return stat

@torch.no_grad()
def main(mode,gid,home):
    g=Grammar(int(gid),mode)
    for s in [0,1]:
        name=f'g{gid}s{s}'
        model=load(g,s,Path('out/compose')/mode/name,'12000.pt')
        out={k:score(model,g,seed,n) for k,seed,n in [('val',184,1024),('test',314,4096)]}
        (Path(home)/(name+'.json')).write_text(json.dumps(out,allow_nan=False))
        print(s,out['test']['base'],max(out['test']['matched']))
    print('complete')
main(*sys.argv[1:])
