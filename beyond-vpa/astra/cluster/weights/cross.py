@torch.no_grad()
def cross(m,g,b=4096):
    n=g.n
    rng=np.random.default_rng(7633)
    x=g.draw(rng,b)
    i=rng.integers(n,size=b)
    row=np.arange(b)
    if g.kind=='constant':
        i[:]=n-1
        other=np.r_[np.arange(1,3*n-2),3*n]
        x[:,other]=6*(x[:,other]//6)+(rng.random((b,3*n-2)).argsort(1)<(3*n-2)//2)
    j=3*i+1
    x[row,j]=rng.integers(2,size=b)
    x[row,j+1]=1-x[row,j]
    y=x.copy()
    t=j+(2 if g.kind=='reveal' else 0)
    y[row,t]=x[row,t]^1
    v,w=x.copy(),y.copy()
    for z in [v,w]:
        z[row,j+2]+=6*(1-2*(z[row,j+2]//6))
    q=4*n-i
    def p(X): return g.exact(X)[0][row,q,4]
    delta=p(y)-p(x)
    assert np.max(abs(p(w)-p(v)+delta))<1e-10
    d=torch.as_tensor(delta,device='cuda',dtype=torch.float32)
    Q=torch.as_tensor(q,device='cuda')
    r=torch.arange(g.t,device='cuda')[None,:]
    j=torch.as_tensor(j,device='cuda')[:,None]
    masks=torch.stack([r==j,r==j+2,(r>=j)&(r<=j+2),r==Q[:,None],r.expand(b,-1)>=0])
    cuts=[1,2,3,5]
    u=torch.zeros((2,len(cuts),len(masks),b),device='cuda')
    for start in range(0,b,128):
        sl=slice(start,start+128)
        h=m.tok(torch.as_tensor(np.vstack([v0[sl,:-1] for v0 in [x,y,v,w]]),device='cuda'))+m.pos.weight
        for t,block in enumerate(m.blocks,1):
            h=block(h)
            if t not in cuts: continue
            a,change,rev,revchange=h.chunk(4)
            for k,donor in enumerate([change,rev,revchange]):
                z=torch.where(masks[:,sl,:,None],donor,a).flatten(0,1)
                for op in list(m.blocks)[t:]: z=op(z)
                logits=m.readout(z[torch.arange(len(z),device='cuda'),Q[sl].repeat(len(masks))])
                u[int(k>0),cuts.index(t),:,sl]+=(-1 if k==1 else 1)*logits.softmax(-1)[:,4].view(len(masks),-1)
        orig=m.readout(h[:128][torch.arange(128,device='cuda'),Q[sl]]).softmax(-1)[:,4]
        u[0,:,:,sl]-=orig
    gain=(u@d)/(d@d)
    return dict(cuts=cuts,gain=gain.tolist(),base=float(d.square().mean().sqrt()),
        se=((u*d-gain[...,None]*d.square()).norm(dim=-1)/(d@d)).tolist())
if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    g=Polar(kind,16)
    m=Model(g,64,6,4).cuda().eval()
    m.load_state_dict(torch.load(Path('out/polarity_wt')/kind/f'polar{seed}'/'6000.pt',weights_only=True))
    result=cross(m,g)
    print(result)
    (home/f'cross{seed}.json').write_text(json.dumps(result,allow_nan=False))
    print('complete')
