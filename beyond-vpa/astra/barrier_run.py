from pathlib import Path
import sys
from mix_command import command
src=Path('cluster/spans')
def program(run):
    p='\n'.join((src/f'{f}.py').read_text() for f in ('blocks','barrier'))
    if run!='barrier':
        p=p.split("if __name__==")[0]+(src/f'{run}.py').read_text()
    if run=='order':
        p=p.replace("    for s in range(steps+1):","""    plan=np.minimum(g.r,1+np.arange(0,steps,32)*g.r//(steps*3//4))
    # Keep every fully active buffer at the end. Only reorder the earlier levels.
    count=int((plan<g.r).sum())
    if mode=='shuffled':
        np.random.default_rng(74631).shuffle(plan[:count])
    for s in range(steps+1):""").replace("if mode=='staged': active=min(g.r,1+s*g.r//(steps*3//4))","if mode in ('staged','shuffled'): active=int(plan[s//32])")
    return p
if __name__=='__main__':
    i,run=sys.argv[1:3]
    out=f'out/{run}/shard{i}'
    print(f'cd /home/dev && mkdir -p {out} && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && {{')
    for s in range(2):
        command(program(run),[i,s,out],f'{out}/{run}{s}.txt')
    print('}')
