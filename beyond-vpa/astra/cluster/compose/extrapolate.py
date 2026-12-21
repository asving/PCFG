@torch.no_grad()
def evaluate(model,g,seed):
    x,m=g.draw(np.random.default_rng(seed),6144,True)
    p=g.exact(x,m)
    i=np.arange(len(x))[:,None]
    idx=m['idx']
    h=torch.cat([model(xb) for xb in torch.as_tensor(x[:,:-1],device='cuda').split(512)]).cpu().numpy().astype(float)
    q=g.cl[idx[:,None],g.internal[idx,1:]]
    leaf=g.leaf[idx]
    t=p[i,leaf,:4]
    t/=t.sum(-1,keepdims=True)
    loss=kl(t,norm(h[i,leaf,:4]))
    acc=p[i,q,6:8].argmax(2)==h[i,q,6:8].argmax(2)
    return dict(tag=acc.mean(),leaf=loss.mean(),each=loss.mean(0).tolist(),
                byecho=acc.mean(0).tolist(),full=kl(p,norm(h)).mean(),n=len(np.unique(idx)))
mode,gid,home=sys.argv[1:]
out={}
for s in [0,1]:
    name=f'g{gid}s{s}'
    g=Grammar(int(gid),mode)
    model=load(g,s,Path('out/compose')/mode/name,'12000.pt')
    dst=mode.replace('fixed','variable')
    out[name]=[evaluate(model,Grammar(int(gid),dst,extra),9842) for extra in [False,True]]
    print(name,out[name][1]['tag'],out[name][1]['leaf'])
(Path(home)/f'g{gid}.json').write_text(json.dumps(out,allow_nan=False))
print('complete')
