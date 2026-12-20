"""Decompose by successively larger subtrees containing each target."""
import argparse
from collections import defaultdict
import numpy as np
import torch
from cluster.branch.run import Model, process, loglaw
from branch_eval import excess, gain, mean_se


def matched_masks(p,x):
    # Same locations and bottom subtree shapes as in a balanced RHM.
    masks = []
    gaps = x[:,:p.offset]-p.k+2
    for width in (2,4):
        keep = np.zeros((len(x),p.t,1),bool)
        for start in range(p.t//2,p.t,width):
            balanced = True
            if p.mode=='known':
                pattern = [2] if width==2 else [2,4,2]
                balanced = (gaps[:,start:start+width-1]==pattern).all(1)[:,None]
            keep[:,start+width//2:start+width,0] = balanced
        masks.append(keep[:,p.t//2:])
    return masks


@torch.no_grad()
def evaluate(files,count):
    groups = defaultdict(list)
    for path in files:
        state = torch.load(path,weights_only=True,map_location='cpu')
        assert state['mode'] in ('fixed','known')
        groups[state['args']['grammar'],state['mode']].append(path)
    print('N',count,'late KL mnat and projections on successive Bayes increments (sequence SE)')
    for (grammar,mode),paths in sorted(groups.items()):
        p = process(mode,grammar)
        x,y = p.sample(np.random.default_rng(72190),count)
        sl = np.s_[:,p.t//2:]
        levels = range(1,4 if mode=='fixed' else 6)
        chunks = [p.laws(x[i:i+64],(0,),levels) for i in range(0,count,64)]
        keys = [0]+[f'up{j}' for j in levels]+['bayes']
        obs = [np.concatenate([z[k] for z in chunks])[sl] for k in keys]
        print(mode,grammar,'ancestor levels',keys)
        print('KL left after each level',*[mean_se(excess(obs[-1],loglaw(z)).mean(1)) for z in obs])
        print('value of next level',*[mean_se(excess(v,loglaw(u)).mean(1)) for u,v in zip(obs,obs[1:])])
        masks = matched_masks(p,x)
        print('aligned balanced sibling / quartet query counts',*[int(w.sum()) for w in masks])
        for path in paths:
            state = torch.load(path,weights_only=True,map_location='cpu')
            a = state['args']
            model = Model(p,a['d'],a['layers'],a['heads']).eval()
            model.load_state_dict(state['model'])
            q = torch.cat([model(z) for z in torch.from_numpy(x).split(128)]).double().softmax(-1).numpy()[sl]
            print(path,'gain',*[gain(q,v,u) for u,v in zip(obs,obs[1:])])
            print('matched gain',*[gain(q*w,v*w,u*w) for u,v,w in zip(obs,obs[1:],masks)])


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--count',type=int,default=1024)
    ap.add_argument('paths',nargs='+')
    args = ap.parse_args()
    evaluate(args.paths,args.count)
