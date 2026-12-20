"""Measure whether a close attends to its opener, conditioning on positions and token roles."""
from pathlib import Path
import sys
import time
if 'Joint' not in globals():
    from cluster.joint.joint import Joint, Model, torch, np


@torch.inference_mode()
def measure(folder,seed,step):
    while True:
        lines = (folder/f'heads{seed}.txt').read_text().splitlines()
        selected = [z.split() for z in lines if z.startswith(f'{step} {seed} ')]
        if len(selected)==2:
            break
        time.sleep(3)
    p = Joint(False)
    model = Model(p,64,4,4).eval()
    model.load_state_dict(torch.load(folder/f'0_{seed}_{step}.pt',map_location='cpu',weights_only=True))
    x,y,size = p.sample(2048,np.random.default_rng(814))
    p.check(x,y,size)
    # Every matched span of s leaves has lag 3s-3. For each such lag and
    # query position, controls have another open at that location.
    close = (size>=3)&(size<16)
    opener = (x>=4)&(x<8)
    i,t = np.where(close)
    j = t+3-3*size[i,t]
    assert opener[i,j].all()
    results = []
    for z in torch.from_numpy(x).split(64):
        h = model.tok(z)+model.pos.weight
        per_layer = []
        for block in model.blocks:
            q,k,_ = block.qkv(h).reshape(64,46,3,4,16).permute(2,0,3,1,4)
            score = q@k.transpose(-1,-2)/4.
            score.masked_fill_(torch.ones(46,46,dtype=torch.bool).triu(1),float('-inf'))
            per_layer.append(score.softmax(-1))
            h = block(h)
        results.append(torch.cat(per_layer,1).numpy())
    a = np.concatenate(results)
    hit = (a[i,:,t,:].argmax(2)==j[:,None]).mean(0)
    pairs = []
    for b,c in set(zip(t,j)):
        ok = close[:,b]&opener[:,c]
        yes = size[:,b]*3-3==b-c
        pos,neg = (ok&yes),(ok&~yes)
        if pos.sum()>=5 and neg.sum()>=5:
            pairs.append((pos.sum(),a[pos,:,b,c].mean(0),a[neg,:,b,c].mean(0)))
    counts,u,v = zip(*pairs)
    print('tag/label selected head, opener top1, attention same-address match/control, N',sum(counts))
    for sel in selected:
        idx = 4*(int(sel[5])-1)+int(sel[6])-1
        print(step,seed,sel[2],idx//4+1,idx%4+1,hit[idx],np.average(u,axis=0,weights=counts)[idx],
              np.average(v,axis=0,weights=counts)[idx],flush=True)

if __name__=='__main__':
    torch.set_num_threads(1)
    for step in (500,1500,6000):
        for seed in range(2):
            measure(Path(sys.argv[1]),seed,step)
