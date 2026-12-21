@torch.no_grad()
def by_depth(g,model):
    b=6144
    x,y,j,q,d,echo,o,tags,m=pairs(g,b,727)
    dep=np.floor(np.log2(g.node[m['idx'],j-1]+1)).astype(int)
    masks=np.stack([dep==i for i in [1,2,3]])
    energy=masks@(d*d).sum(-1)
    paths=tensor(np.concatenate([x,y])[:,:-1])
    def run():
        z=model(paths)[np.arange(b*2),np.tile(q,2),:4]
        u,v=np.split(norm(z.cpu().numpy().astype(float)),2)
        return (masks@((v-u)*d).sum(-1)/energy.clip(min=1e-10)).tolist()
    base=run()
    effects=[]
    for h in range(24):
        l,k=divmod(h,4)
        sl=slice(24*k,24*k+24)
        def block(mod,args):
            z=args[0].clone()
            where=torch.arange(34,device='cuda')[None,:]
            mask=where>tensor(j)[:,None]
            z[b:,:,sl]=torch.where(mask[:,:,None],z[:b,:,sl],z[b:,:,sl])
            return z,
        handle=model.blocks[l].out.register_forward_pre_hook(block)
        effects.append(run())
        handle.remove()
    return dict(base=base,power=(energy/energy.sum()).tolist(),cut=effects)

@torch.no_grad()
def strata(mode,gid,home):
    i=MODES.index(mode)
    s=i//3
    g=Grammar(int(gid),'variablekey')
    out={}
    for steps in [12000,32000]:
        path=Path('out/longkey')/mode/'variablekey' if steps==32000 else Path('/mnt/simplex-shared/pcfg-beyond-vpa/compose/variablekey')/f'g{gid}s{s}'
        model=load(g,s,path,f'{steps}.pt')
        out[steps]={'test':by_depth(g,model),'cross':crossed_score(model,g,3072,940),'val':score(model,g,693,1024)}
        print(steps,out[steps]['test']['base'])
    (Path(home)/'effects.json').write_text(json.dumps(out,allow_nan=False))
    print('complete')
strata(*sys.argv[1:])
