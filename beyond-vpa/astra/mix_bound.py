"""Loss if the opener is known and the latent state is ignored."""
import numpy as np
for m in ('binary','split','rich'):
    i=np.arange(4)
    if m=='binary':
        p=.06+.44*(np.arange(2)==0)+.44*(np.arange(2)==i[:,None]//2)
    else:
        p=.03+.22*(i//2==0)+(.44*(i==i[:,None]) if m=='rich' else .22*(i//2==i[:,None]//2))
    assert np.allclose(p.sum(1),1)
    cost=(p*np.log(p/p.mean(0))).sum(1).mean()*1000
    print(m,'return',cost,'all tokens assuming perfect structural prediction',cost*9/37)
