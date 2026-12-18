"""Fresh conditional-pair tests for turn_scale. See SCALE.md for estimands."""
import torch
import numpy as np
from cluster.turn import filter_laws, kl, network
from evidence import mean_se
from relay import pairs, ratio
from scale import Fit, fit_path
from timing import replay


def model_for(order,seed,l):
    state = torch.load(fit_path(Fit(order,seed,l,'hid'),12000),weights_only=True,map_location='cpu')
    model = network(*state['cfg']).eval()
    model.load_state_dict(state['model'])
    return model


def draw(rng,m,b):
    # A query for read m (one based) only uses the first m logical source
    # symbols. Add the remaining 32-m iid symbols to match the model input.
    x,dp,_,_ = pairs(rng,b,m,4,.1,False,8)
    extra = np.broadcast_to(rng.integers(4,size=(b,32-m)),(2,b,32-m))
    x = np.concatenate([extra,x],2)
    src = x[:,:,:32][:,:,::-1].reshape(2*b,32)
    read = np.pad((x[:,:,33:].reshape(2*b,m-1)-5)//2, ((0,0),(0,33-m)))
    law = filter_laws(src,np.zeros_like(read),read,4,.1,False,())[0]['bayes'][:,m-1].reshape(2,b,4)
    assert np.allclose(law[1]-law[0],dp)
    assert np.array_equal(x[0,:,:33],x[1,:,:33]) and np.array_equal(x[0,:,-8:],x[1,:,-8:])
    return torch.as_tensor(x),law


def decomposition():
    rng = np.random.default_rng(62523)
    # Equal weight on each of the 16 late read indices.
    data = [(m,*draw(rng,m,128)) for m in range(17,33) for _ in range(2)]
    print('L2, late reads 17-32. 4096 independent pairs. Probability errors scaled by 1000.')
    for s in range(3):
        scores = []
        for order in ['anchor','fifo']:
            model = model_for(order,s,2)
            out = []
            for m,xx,p in data:
                x = xx.flatten(0,1).clone()
                if order=='fifo':
                    x[:,:32] = x[:,:32].flip(1)
                h = model.blocks(model.tok(x)+model.pos.weight[:32+m])
                q = model.readout(h[:,-1]).double().softmax(-1).numpy().reshape(p.shape)
                err = q-p
                term1 = (err[0]*err[1]).sum(-1)
                term2 = .5*((err[0]-err[1])**2).sum(-1)
                mse = (err**2).sum(-1).mean(0)
                assert np.allclose(mse,term1+term2)
                out.append(np.stack([kl(p,q).mean(0),1000*mse,1000*term1,1000*term2]))
            scores.append(np.concatenate(out,1))
        for order,z in zip(['stack','fifo','fifo-stack'],[*scores,scores[1]-scores[0]]):
            print(s,order,*[f'{label} {mean_se(v)}' for label,v in zip(['KL','MSE','conditional_bias2','variance'],z)])


def timing():
    rng = np.random.default_rng(62524)
    for m in (24,32):
        data = [draw(rng,m,64) for _ in range(24)]
        dp = np.concatenate([p[1]-p[0] for _,p in data])
        print('Stack, L6, N=1536 pairs at read',m)
        for s in range(3):
            model = model_for('anchor',s,6)
            outs = [replay(model,x,4,8) for x,p in data]
            align = {key:(np.concatenate([z[key] for z in outs])*dp).sum(1) for key in outs[0]}
            print(s,'gain',ratio(align['full'],(dp**2).sum(1)),
                  *[f'{key} {ratio(v,align["full"])}' for key,v in align.items() if key!='full'])


if __name__=='__main__':
    with torch.no_grad():
        decomposition()
        timing()
