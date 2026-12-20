def features(g,net,rng):
    x,_,m=sample(g,1500,rng)
    f=g.focus[m['idx']]
    i=np.arange(len(f))
    o,l,r,q,n,h=m['rec']
    # Postorder first cherry within focus
    c=((n==2)&(o>o[f,i])&(q<q[f,i])).argmax(0)
    assert (n[c,i]==2).all() and (o[c,i]>o[f,i]).all()
    inds=np.stack([f,c])
    state=x[:,1:].copy()
    for a in range(9):
        state[i,o[a]]=g.table[state[i,l[a]],state[i,r[a]]]
    a=state[i,o[inds,i]]
    assert (a//2==m['label'][inds,i]).all()
    y=2*np.stack([m['tags'][inds,i],a//2,a%2],axis=2)-1
    reps=[]
    for j in range(0,len(i),256):
        z=torch.as_tensor(x[j:j+256,:-1],device='cuda')
        u=net.tok(z)+net.pos.weight
        sel=q[inds,i][:,j:j+256]
        def close(v):
            return F.layer_norm(v[np.arange(len(z)),sel],(96,)).cpu().numpy()
        layers=[]
        for block in net.blocks:
            u=block(u)
            layers.append(close(u))
        reps.append(np.stack(layers))
    return np.concatenate(reps,2).astype(float),y

@torch.no_grad()
def probe(i):
    kind=['balanced','latin'][i//3]
    g=Grammar(i%3,kind)
    for trial in range(2):
        out=Path('out/longmix')/f'{kind}{i%3}_{trial}'
        result={}
        for step in (0,1000,8000,48000):
            torch.manual_seed(trial if i<3 else 0)
            net=Model(g,96,4,4).cuda().eval()
            if step:
                net.load_state_dict(torch.load(out/f'{step}.pt',map_location='cpu',weights_only=True))
            x,y=features(g,net,7551)
            z,t=features(g,net,7552)
            center=x.mean(2,keepdims=True)
            x-=center
            z-=center
            xt=x.swapaxes(-1,-2)
            w=np.linalg.solve(xt@x+np.eye(96)*.75,xt@(y-y.mean(1,keepdims=True)))
            pred=z@w+y.mean(1,keepdims=True)
            r2=1-((pred-t)**2).mean(2)/t.var(1)
            result[step]=r2.tolist()
            print(out,step,r2[-1].round(4).tolist(),flush=True)
        (out/'probe.json').write_text(json.dumps(result,allow_nan=False))

if __name__=='__main__':
    probe(int(sys.argv[1]))
