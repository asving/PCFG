from branch_collect import collect
from cluster.compose.law import MODES
import sys
for j in sys.argv[2:]:
    i=int(j)
    group=sys.argv[1]
    if group=="compose":
        import subprocess as sp
        sp.run(["ssh","workspace.actl-ws-asving-apco"+j+".devspace","cd /home/dev/out/compose/"+MODES[i]+" && test $(grep -l ^complete train*.txt | wc -l) = 3"],check=True)
    collect('apco'+j,[group+'/'+MODES[i]],group+j)
