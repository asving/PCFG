from pathlib import Path
import sys
from cluster.compose.law import MODES
from mix_command import command
src=Path('cluster/compose')
def program(run):
    p='\n'.join((src/f'{f}.py').read_text() for f in ('blocks','law','train'))
    if run in ('cross','strata'):
        p=p.split("if __name__==")[0]+(src/'heads.py').read_text().split('@torch.no_grad()')[0]
    if run=='strata':
        p+=(src/'cross.py').read_text().split('def experiment(')[0].rsplit('@torch.no_grad()',1)[0]
    if run!='train':
        p=p.split("if __name__==")[0]+(src/f'{run}.py').read_text()
    return p
if __name__=='__main__':
    i,run=sys.argv[1:3]
    mode=MODES[int(i)]
    out='out/'+('compose' if run=='train' else ('crossed' if run=='cross' else run))+'/'+mode
    print(f'cd /home/dev && mkdir -p {out} && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && {{')
    for s in ([int(i)%3] if run in ('longkey','cross','recombine','outside','strata') else range(3)): command(program(run),[mode,s,out],f'{out}/{run}{s}.txt')
    print('}')
