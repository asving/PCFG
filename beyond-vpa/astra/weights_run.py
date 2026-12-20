from pathlib import Path
import shlex,sys,subprocess
from cluster.weights.law import KINDS
from mix_command import command
src=Path('cluster/weights')
def program(run):
    p='\n'.join((src/f'{f}.py').read_text() for f in ['blocks','law','train'])
    if run in ('patch','polarity','swap'):
        p=p.split("if __name__==")[0]+(src/"probe.py").read_text().split("if __name__==")[0]
    if run=='cross':
        p=p.split("if __name__==")[0]+(src/'polarity.py').read_text().split("if __name__==")[0]
    if run=='sizedtest':
        for name in ['growth','probe','patch']:
            p=p.split("if __name__==")[0]+(src/f'{name}.py').read_text().split("if __name__==")[0]
        p=p.replace("rng2.random((b,n-1))\n        rng2.integers(2,size=b)","""if g.kind=='switch':
            rng2.integers(2,size=(b,1))
            rng2.integers(1,n+1,size=(b,1))
        else:
            rng2.integers(2,size=(b,g.index[-1]+1))""")
    if run!='train':
        p=p.split("if __name__==")[0]+(src/f'{run}.py').read_text()
    if run=='polarity':
        p=p.replace('g=Law(kind,n)','g=Polar(kind,n)').replace('reshape(-1,5)','reshape(-1,g.k)')
    return p
if __name__=='__main__':
    i,run=sys.argv[1:3]
    kind=KINDS[int(i)]
    if run in ('growth','sizedtest'): kind=['switch','block','sqrt'][int(i)//2]
    out='out/'+('weights' if run in ('train','patch','probe') else run+'_wt')+'/'+kind
    print(f'cd /home/dev && mkdir -p {out} && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && {{')
    for s in ([int(i)%2] if run in ('growth','sizedtest') else range(2)):
        command(program(run),[kind,s,out],f'{out}/{run}{s}.txt')
    print('}')
