"""Archive disjoint fit directories and metrics. Run once per completed shard."""
import hashlib
from pathlib import Path
import subprocess as sp
import sys
import shlex
from cluster.branch.grid import partition

def collect(host,items,label):
    root = Path('cluster/out')
    root.mkdir(exist_ok=True,parents=True)
    ssh = ['ssh','-o','BatchMode=yes','workspace.actl-ws-asving-'+host+'.devspace']
    names = shlex.join(items)
    archive = '/mnt/simplex-shared/pcfg-beyond-vpa'
    cmd = f'cd /home/dev/out && set -e && cp -r --parents {names} {archive}/ && find {names} -type f -print0 | sort -z | xargs -0 md5sum'
    digest = sp.check_output(ssh+[cmd],text=True)
    md5 = dict((line[34:],line[:32]) for line in digest.splitlines())
    assert len(md5)>0 and all(any(k==name or k.startswith(name+'/') for name in items) and '..' not in k for k in md5)
    (Path('runs')/(label+'.md5')).write_text(digest)
    check = sp.run(ssh+[f'cd {archive} && md5sum -c --quiet -'],text=True,input=digest,check=True)
    print(label,'archived',len(md5),'files on shared, MD5 verified',flush=True)
    for attempt in range(4):
        wanted = [k for k,v in md5.items() if not (root/k).exists() or
                  hashlib.md5((root/k).read_bytes()).hexdigest()!=v]
        if not wanted:
            break
        print('pass',attempt,'fetch',len(wanted),flush=True)
        with sp.Popen(ssh+['cd /home/dev/out && tar cf - '+shlex.join(wanted)+' && sleep 3'],stdout=sp.PIPE) as proc:
            sp.run(['tar','xf','-','-C',str(root)],stdin=proc.stdout)
            proc.wait()
    for path,expected in md5.items():
        assert hashlib.md5((root/path).read_bytes()).hexdigest()==expected,path
    print(label,'local MD5 verified',len(md5),flush=True)

if __name__=='__main__':
    i=sys.argv[1]
    if i=='joint':
        collect('apbscore',['joint'],'joint')
    else:
        shard=int(i)
        fits=partition(4)[shard]
        if len(sys.argv)>2:
            fits=[f for f in fits if f.layers==6]
        dirs=['branch/'+f.name for f in fits]
        measures=['measure/'+f.name.replace('/','_')+'.json' for f in fits]
        collect('apbranch'+str(shard%2),measures+dirs,'branch'+i+('L6' if len(sys.argv)>2 else ''))
