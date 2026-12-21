from branch_collect import collect
from cluster.spans.tiles import KINDS
import sys
which=sys.argv[1]
for v in sys.argv[2:]:
    i=int(v)
    if which=='rest':
        items=[f'{w}/shard{i}' for w in ['barrier','order','counttest','table']]+['shuffle/'+KINDS[i]]
    else: items=[f'{which}/{KINDS[i]}']
    collect('apsp'+v,items,'sp'+which+v)
