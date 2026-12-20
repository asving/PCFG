from branch_collect import collect
from cluster.weights.law import KINDS
import sys
for j in sys.argv[2:]:
    i=int(j)
    what=sys.argv[1]
    root='weights/'+KINDS[i]
    if what=='growth':
        k=['switch','block','sqrt'][i//2]
        s=i%2
        items=[f'growth_wt/{k}/n{n}L{L}s{s}' for n in (8,16,32) for L in (2,4,6)]
        items+=[f'growth_wt/{k}/growth{s}.txt',f'growth_wt/{k}/check{s}.json',f'sizedtest_wt/{k}/sizedtest{s}.json',f'sizedtest_wt/{k}/sizedtest{s}.txt']
        items+=[f'cross_wt/{KINDS[i]}']
    elif what=='main': items=[root]
    elif what=='more': items=[v+'_wt/'+KINDS[i] for v in ('polarity','swap')]
    elif what=='metrics':
        items=[f'{root}/n{n}L{L}s{s}/stats.json' for n in (8,16,32) for L in (2,4,6) for s in (0,1)]
        items+=[f'{root}/probe{s}.json' for s in (0,1)]
    else: items=[f'{root}/{what}{s}.{ext}' for s in (0,1) for ext in ('txt','json')]
    collect('apwt'+j,items,'wt'+what+j)
