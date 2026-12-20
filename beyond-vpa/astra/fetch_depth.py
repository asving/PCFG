from branch_collect import collect
import sys
import subprocess as sp
for i in map(int,sys.argv[1:]):
    host=f'apmix{i}'
    m=('cap','skip')[i//3]
    paths=[f'depth/{m}{i%3}_{s}' for s in (0,1)]
    sp.run(['ssh',f'workspace.actl-ws-asving-{host}.devspace',
        'cd /home/dev/out/depth && for k in {1..120}; do if [ $(ls */stats.json 2>/dev/null | wc -l) = 2 ]; then exit 0; fi; sleep 2; done; exit 1'],check=True)
    collect(host,paths,'depth'+str(i))
