from pathlib import Path
import sys
from cluster.spans.tiles import KINDS
from mix_command import command
src=Path('cluster/spans')
def program(run):
    p='\n'.join((src/f'{f}.py').read_text() for f in ('blocks','tiles','catalan','train'))
    if run in ('route','shuffle'):
        p=p.split("if __name__==")[0]+(src/'trace.py').read_text().split("if __name__==")[0]
    if run!='train':
        p=p.split("if __name__==")[0]+(src/f'{run}.py').read_text()
    return p
if __name__=='__main__':
    i,run=sys.argv[1:3]
    kind=KINDS[int(i)]
    out='out/'+('spans' if run in ('train','trace') else 'longsp' if run in ('long','route') else run)+'/'+kind
    print(f'cd /home/dev && mkdir -p {out} && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && {{')
    for s in range(2):
        command(program(run),[kind,s,out],f'{out}/{run}{s}.txt')
    print('}')
