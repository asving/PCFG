@torch.no_grad()
def count_test(g,state):
    rng=np.random.default_rng(763453)
    r=g.r
    m=Model(g,64,4,4).cuda().eval()
    m.load_state_dict(torch.load(state,weights_only=True,map_location='cuda'))
    count=np.repeat(np.arange(r+1),1024)
    a=rng.random((len(count),r)).argsort(1).argsort(1)<count[:,None]
    other=rng.integers(2,size=a.shape)
    x=rng.integers(4,size=(len(a),16))
    x[:,:r]=(a.astype(int)<<g.pick)+(other<<(1-g.pick))
    def predict(z):
        u=torch.as_tensor(np.column_stack([np.full(len(z),7),z]),device='cuda')
        scores=torch.cat([m(v)[:,-1] for v in u.split(512)]).softmax(-1)
        return (scores[:,6]-scores[:,5]).cpu().numpy()
    p=predict(x)
    truth=2*(count%2)-1
    acc=(p*truth>0).reshape(r+1,-1).mean(1)
    # Fresh dense samples for the per-token causal response.
    z=g.draw(rng,2048,r)
    x=z[:,1:-1]
    truth=2*z[:,-1]-11
    p=predict(x)
    def change(j,bit):
        y=x.copy()
        y[:,j]^=1<<bit
        return float(np.mean((p-predict(y))*truth/2))
    chosen=[change(j,int(bit)) for j,bit in enumerate(g.pick)]
    control=[change(j,1-int(bit)) for j,bit in enumerate(g.pick)]
    return dict(bycount=acc.tolist(),balanced=acc.mean(),perbit=chosen,ignored=control)
if __name__=='__main__':
    i,seed,home=sys.argv[1:]
    i,seed,home=int(i),int(seed),Path(home)
    r=[8,16][i//3]
    mode=['dense','staged','shuffled'][i%3]
    parent=Path('out/order')/f'shard{i}'
    for init in (seed,1-seed):
        key=f'{mode}g{seed}s{init}'
        for j in range(90):
            if (parent/(key+'.pt')).exists(): break
            time.sleep(2)
        time.sleep(1)
        ans=count_test(Product(r,seed),parent/(key+'.pt'))
        print(key,ans)
        (home/(key+'.json')).write_text(json.dumps(ans,allow_nan=False))
    print('complete')
