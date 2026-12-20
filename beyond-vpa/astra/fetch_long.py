import subprocess as sp
import sys
from pathlib import Path
from branch_collect import collect
for i in map(int,sys.argv[1:]):
    host=f'apmix{i}'
    m=('balanced','latin')[i//3]
    paths=[f'longmix/{m}{i%3}_{s}' for s in range(2)]
    sp.run(['ssh',f'workspace.actl-ws-asving-{host}.devspace',
        'cd /home/dev/out/longmix && for k in {1..120}; do if [ $(ls */path48000.json 2>/dev/null | wc -l) = 2 ]; then exit 0; fi; sleep 2; done; exit 1'],check=True)
    collect(host,paths,'longmix'+str(i))
