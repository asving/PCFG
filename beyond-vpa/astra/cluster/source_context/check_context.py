"""Small CPU checks. No cluster or outside files required."""
import torch
from turn import network
from grid import grid,partition
torch.set_num_threads(2)
torch.manual_seed(321)
n = 32
x = torch.randint(0,4,(8,n*2))
x[:,n] = 4
x[:,n+1:] = torch.randint(5,13,(8,n-1))
xr = x.clone()
xr[:,:n] = x[:,:n].flip(1)
target = torch.randint(0,4,(8*n,))
make = lambda r: network(n,4,128,2,4,radius=r)
m = make(0)
r = make(0)
r.load_state_dict(m.state_dict())
with torch.no_grad():
    r.pos.weight[:n].copy_(m.pos.weight[:n].flip(0))
a,b = m(x),r(xr)
print('self-only matched order logit max error', float((a-b).abs().max()))
torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-6)
for out in [a,b]:
    torch.nn.functional.cross_entropy(out.flatten(0,1),target).backward()
for (name,u),(_,v) in zip(m.named_parameters(),r.named_parameters()):
    g = v.grad.clone()
    if name == 'pos.weight':
        g[:n] = g[:n].flip(0)
    torch.testing.assert_close(g,u.grad,atol=1e-6,rtol=1e-4)
for radius in [0,1,2,4,8,-1]:
    model = make(radius)
    if radius >= 0:
        mask = model.blocks[0].mask
        assert torch.equal(mask[n:],torch.ones(2*n,2*n,dtype=torch.bool).tril()[n:])
        assert mask[:n].sum(1).tolist()==[min(i+1,radius+1) for i in range(n)]
        assert model.blocks[1].mask is None
    y = model(x)
    torch.nn.functional.cross_entropy(y.flatten(0,1),target).backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())
    if radius == -1:
        full = make(31)
        full.load_state_dict(model.state_dict())
        torch.testing.assert_close(full(x),y,atol=2e-6,rtol=1e-5)
fits = list(grid())
assert len(fits)==len({f.name for f in fits})==30
assert set(sum(partition(2),[]))==set(fits)
print('order symmetry of gradients, masks, finite gradients, full radius, shard checks passed')
