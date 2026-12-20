"""Generate detached in-memory cluster commands from local source."""
import shlex,sys
from pathlib import Path
src=Path('cluster/mix')
program=(src/'blocks.py').read_text()+'\n'+(src/'mix.py').read_text()
def command(body,args,log):
    cmd=shlex.join(['setsid','nohup','python','-u','-c',body,*map(str,args)])
    print(cmd+f' > {log} 2>&1 </dev/null & echo $!')
if __name__=='__main__':
    i=int(sys.argv[1])
    run=sys.argv[2] if len(sys.argv)>2 else 'train'
    print('cd /home/dev && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && {')
    if run in ('train','matched'):
        name='mix'
        if run=='matched':
            name='matched'
            program=program.replace("if __name__==",(src/'restrict.py').read_text()+"\nif __name__==")
        kind=['balanced','latin'][i//3]
        for s in range(2):
            out=f'out/{name}/{kind}{i%3}_{s}'
            print('mkdir -p '+out)
            command(program,[i%3,s,kind,12000,out],out+'/train.txt')
    else:
        body=program.split("if __name__==")[0]+(src/'restrict.py').read_text().split('Grammar=Restricted')[0]+(src/(run+'.py')).read_text()
        print('mkdir -p out/mix')
        command(body,[i],f'out/mix/{run}{i}.txt')
    print('}')
