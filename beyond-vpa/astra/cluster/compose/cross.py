def crossed(g,b,seed):
    # Parent node 2, its children 5 (always internal) and 6.
    # Hold the outside prefix, shape and all other tags fixed.
    rng=np.random.default_rng(seed)
    x,m=g.draw(rng,b,True)
    idx=m['idx']; row=np.arange(b)
    e=g.op[idx,2]+1
    q=g.leaf[idx,-3]
    assert (q>g.end[idx,5]+1).all()
    lab=m['labels'].copy()
    # Draw another completion of the second half given exactly the same
    # incoming distribution, including the completed first sibling.
    prior=g.prior(m)
    lab[:,2]=(rng.random((b,1))>prior[:,2].cumsum(1)).sum(1)
    for a in [2,5,6,11,12,13,14]:
        d=(a+1).bit_length()-1
        z=g.rules[d,lab[:,a],rng.integers(2,size=b)]
        lab[:,2*a+1]=z[:,0]
        lab[:,2*a+2]=z[:,1]^(2*m['tags'][:,a])
    y=x.copy()
    y[row[:,None],g.leaf[idx]+1]=lab[row[:,None],g.lnode[idx]]
    p=prior[:,6]
    v=g.prior(dict(m,labels=lab))[:,6]
    paths=np.concatenate([x,y,x,y])
    paths[2*b+np.arange(2*b),np.tile(e,2)]^=1
    probs=np.stack([p,v,p[:,[2,3,0,1]],v[:,[2,3,0,1]]])
    probs=probs@g.left[2]
    deeper=idx%2==0
    probs[:,deeper]=probs[:,deeper]@g.left[3]
    assert np.allclose(probs[0],prior[row,g.node[idx,q]])
    return tensor(paths[:,:-1]),q,e,probs

@torch.no_grad()
def crossed_score(model,g,b,seed):
    paths,q,e,p=crossed(g,b,seed)
    def contrast(h):
        return np.stack([h[2]-h[0],h[1]-h[0],h[3]-h[2]-h[1]+h[0]])
    d=contrast(p)
    power=(d*d).sum((1,2))
    def run():
        h=model(paths)[np.arange(4*b),np.tile(q,4),:4]
        h=norm(h.cpu().numpy().astype(float)).reshape(4,b,4)
        delta=contrast(h)
        return ((d*delta).sum((1,2))/power.clip(min=1e-8)).tolist()
    base=run()
    effects=[]
    for h in range(24):
        l,k=divmod(h,4)
        sl=slice(24*k,24*k+24)
        def block(mod,args):
            z=args[0].clone()
            where=torch.arange(34,device='cuda')[None,:]
            mask=where>tensor(np.tile(e,2))[:,None]
            z[2*b:,:,sl]=torch.where(mask[:,:,None],z[:2*b,:,sl],z[2*b:,:,sl])
            return z,
        handle=model.blocks[l].out.register_forward_pre_hook(block)
        effects.append(run())
        handle.remove()
    return dict(base=base,power=(power/b).tolist(),cut=effects)

@torch.no_grad()
def experiment(mode,gid,home):
    i=MODES.index(mode)
    s=i//3
    for dst in ['fixedkey','variablekey']:
        g=Grammar(int(gid),dst)
        model=load(g,s,Path('out/longkey')/mode/dst,'32000.pt')
        out={}
        for key,seed,n in [('val',693,1024),('test',933,3072)]:
            out[key]=dict(head=score(model,g,seed,n),cross=crossed_score(model,g,n,seed+7))
        (Path(home)/(dst+'.json')).write_text(json.dumps(out,allow_nan=False))
        print(dst,out['test']['cross']['base'],out['test']['cross']['power'])
    print('complete')
experiment(*sys.argv[1:])
