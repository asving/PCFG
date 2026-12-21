from branch_collect import collect
from cluster.compose.law import MODES
import subprocess as sp
import sys
from pathlib import Path
phase=sys.argv[1]
for j in (s for s in sys.argv[2:] if s.isdigit()):
    i=int(j)
    items=[group+'/'+MODES[i] for group in dict(transfer=['recombine','strata'],outside=['outside'],cross=['crossed'],causal=['heads','sibling'],extra=['warm','longkey','extrapolate'])[phase] if not ((group=='sibling' and i==2) or (group=='extrapolate' and i==5))]
    count=2 if phase=='transfer' else 1 if phase in ('outside','cross') else (6 if i!=2 else 3) if phase=='causal' else (4 if i==5 else 7)
    check=sp.check_output(["ssh","workspace.actl-ws-asving-apco"+j+".devspace","cd /home/dev/out; for f in "+" ".join(p+"/*.txt" for p in items)+"; do tail -n 1 $f; done"],text=True)
    if check.splitlines()!=['complete']*count:
        print(j,check,flush=True)
        continue
    if phase=='cross' and i<3 and '--failed' in sys.argv: items.append('cross/'+MODES[i])
    collect('apco'+j,items,'comp'+phase+j)
