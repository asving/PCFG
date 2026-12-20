"""Generate a remote Python command. No source or working tree writes on the pod."""
from pathlib import Path
import hashlib, shlex, sys
root = Path(__file__).parent/'cluster/branch'
run = (root/'run.py').read_text()
program = (root/'processes.py').read_text()+'\n'+run[:run.index('if __package__')] + run[run.index('torch.set_num_threads'):]
grid = (root/'grid.py').read_text()
grid = grid.replace("str(Path(__file__).with_name('run.py').resolve())","'-c',program")
grid = grid.replace("cmd=cmd, files=sizes","cmd=cmd[:3]+[digest]+cmd[4:], files=sizes")
digest = hashlib.sha256(program.encode()).hexdigest()
if __name__=='__main__':
    prefix = 'cd /home/dev && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && '
    if sys.argv[1]=='address':
        body = program.split("if __name__==")[0]+Path('cluster/joint/joint.py').read_text().split("if __name__==")[0]+Path('cluster/joint/address.py').read_text()
        cmd=shlex.join(['setsid','nohup','python','-u','-c',body,'out/joint'])
        print(prefix+'{ '+cmd+' > out/joint/address.txt 2>&1 </dev/null & echo $!; }')
    elif sys.argv[1]=='heads':
        body = program.split("if __name__==")[0]+Path('cluster/joint/joint.py').read_text().split("if __name__==")[0]+Path('cluster/joint/heads.py').read_text()
        print(prefix+'{')
        for seed in ('0','1'):
            cmd=shlex.join(['setsid','nohup','python','-u','-c',body,'out/joint',seed])
            print(cmd+f' > out/joint/heads{seed}.txt 2>&1 </dev/null & echo $!')
        print('}')
    elif sys.argv[1]=='joint':
        body = program.split("if __name__==")[0]+Path('cluster/joint/joint.py').read_text()
        print(prefix+'mkdir -p out/joint && {')
        for fixed in ('0','1'):
            for seed in ('0','1'):
                cmd = shlex.join(['setsid','nohup','python','-u','-c',body,fixed,seed,'6000','out/joint'])
                print(cmd+f' > out/joint/{fixed}_{seed}.log 2>&1 </dev/null & echo $!')
        print('}')
    elif sys.argv[1] in ('refs','score','test'):
        body = program.split("if __name__==")[0]+Path('branch_grid_eval.py').read_text()
        cmd = shlex.join(['setsid','nohup','python','-u','-c',body]+sys.argv[1:])
        print(prefix+'{ '+cmd+f' > /home/dev/{sys.argv[1]}.log 2>&1 </dev/null & echo $!; }}')
    elif sys.argv[1]=='run':
        print(prefix+shlex.join(['python','-u','-c',program]+sys.argv[2:]))
    else:
        shard = int(sys.argv[1])
        cmd = shlex.join(['setsid','nohup','python','-u','-c',f'program={program!r}\ndigest={digest!r}\n'+grid,
                          '--shards','4','--shard',str(shard),'--jobs','3','--device','cuda','--out','/home/dev/out/branch'])
        inner = cmd+f' > /home/dev/branch{shard}.log 2>&1 </dev/null'
        if len(sys.argv)>2:
            inner = shlex.join(['setsid','nohup','bash','-c',
                f'for k in {{1..180}}; do if grep -q "^complete {shard-2}$" /home/dev/branch{shard-2}.log; then '+inner+'; exit $?; fi; sleep 5; done; exit 1'])+f' > /home/dev/wait{shard}.log 2>&1 </dev/null'
        print(prefix+'{ '+inner+' & echo $!; }')
