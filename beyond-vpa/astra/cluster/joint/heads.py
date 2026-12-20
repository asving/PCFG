"""Held-out selective head ablations. Run as python -m cluster.joint.heads <folder> <seed>."""
import sys
import time
from pathlib import Path
if 'Joint' not in globals():
    from cluster.joint.joint import Joint, Model, torch, np, F


@torch.inference_mode()
def ablate(out,seed,step):
    weights = out/f'0_{seed}_{step}.pt'
    for _ in range(500):
        if weights.exists():
            break
        time.sleep(2)
    time.sleep(1)
    p = Joint(False)
    model = Model(p,64,4,4).eval()
    model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    def batch(n,k):
        x,y,size = p.sample(n,np.random.default_rng(k))
        p.check(x,y,size)
        mask = (size>0)&(size<16)
        return torch.from_numpy(x),y[mask].reshape(n,14,2),mask
    def error(data,idx):
        x,y,mask = data
        def drop(_,args):
            z = args[0].clone()
            z[...,16*(idx%4):16*(idx%4+1)] = 0
            return (z,)
        if idx>=0:
            hook = model.blocks[idx//4].out.register_forward_pre_hook(drop)
        try:
            pred = torch.cat([model(xb) for xb in x.split(64)]).reshape(len(y),46,2,4)
        finally:
            if idx>=0:
                hook.remove()
        return (pred[mask].argmax(-1).numpy().reshape(y.shape)!=y).mean(1)
    valid = batch(256,812)
    test = batch(2048,813)
    baseline = error(valid,-1)
    diff = np.array([(error(valid,i)-baseline).mean(0) for i in range(16)])
    balance = diff[:,0]-diff[:,1]
    ref = error(test,-1)
    print('step',step,'seed',seed,'baseline',*ref.mean(0),flush=True)
    for task,idx in [('tag',balance.argmax()),('label',balance.argmin())]:
        d = error(test,idx)-ref
        print(step,seed,task,'block/head (1-based)',idx//4+1,idx%4+1,'validation',*diff[idx],
              'test',*d.mean(0),'se',*(d.std(0,ddof=1)/np.sqrt(len(d))),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for step in (500,1500,6000):
        ablate(Path(sys.argv[1]),int(sys.argv[2]),step)
