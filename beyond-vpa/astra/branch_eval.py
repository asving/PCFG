"""Fresh-data comparison. python branch_eval.py runs/branch/*.pt"""
import argparse
from collections import defaultdict
import numpy as np
import torch
from cluster.branch.run import Model, process, laws, loglaw, MODES
from evidence import gain, mean_se


def excess(p,lp):
    return 1000*(p*(loglaw(p)-lp)).sum(-1)


@torch.no_grad()
def evaluate(files,count):
    groups = defaultdict(list)
    for path in files:
        state = torch.load(path,weights_only=True,map_location='cpu')
        groups[state['args']['grammar'],MODES.index(state['mode'])].append(path)
    print('N',count,'KL mnat (sequence SE), suffix projections (SE), late half unless indicated')
    for (grammar,m),paths in sorted(groups.items()):
        mode = MODES[m]
        p = process(mode,grammar)
        x,y = p.sample(np.random.default_rng(72190),count)
        sl = np.s_[:,p.t//2:]
        def late(z):
            return z[sl].mean(1)
        ref = laws(p,x,(0,4,8))
        bayes = ref.pop('bayes')
        assert (np.take_along_axis(bayes,y[...,None],-1)>0).all()
        prices = {w:late(excess(bayes,loglaw(q))) for w,q in ref.items()}
        print(mode,'grammar',grammar,'window KL', {w:mean_se(v) for w,v in prices.items()})
        less = {'visible':'blind','partial':'blind','known':'hidden'}.get(mode)
        if less:
            # Observer ignores action bits or outline and gets all colours.
            obs = laws(process(less,grammar),x,())['bayes']
            price = late(excess(bayes,loglaw(obs)))
            print('value of side information',mean_se(price))
        for path in paths:
            state = torch.load(path,weights_only=True,map_location='cpu')
            a = state['args']
            model = Model(p,a['d'],a['layers'],a['heads']).eval()
            model.load_state_dict(state['model'])
            lp = torch.cat([model(z) for z in torch.from_numpy(x).split(128)]).double().log_softmax(-1).numpy()
            q = np.exp(lp)
            loss = excess(bayes,lp)
            print(path,'all',mean_se(loss.mean(1)),'late',mean_se(late(loss)),'last',mean_se(loss[:,-1]),
                  'fraction recovered vs w0',round(1-late(loss).mean()/prices[0].mean(),4))
            print('projection beyond 4/8',*[gain(q[sl],bayes[sl],ref[w][sl]) for w in (4,8)],
                  'improvement vs w8',mean_se(prices[8]-late(loss)))
            if less:
                print('side projection',gain(q[sl],bayes[sl],obs[sl]),
                      'improvement vs exact',less,mean_se(price-late(loss)))


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--count',type=int,default=1024)
    ap.add_argument('paths',nargs='+')
    args = ap.parse_args()
    evaluate(args.paths,args.count)
