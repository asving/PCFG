from spans_run import src,program,command
import sys
body=program('trace').split("if __name__==")[0]+(src/'delay.py').read_text()
if __name__=='__main__':
    i=sys.argv[1]
    out=f'out/delay/shard{i}'
    print(f'cd /home/dev && mkdir -p {out} && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && {{')
    for s in range(2): command(body,[i,s,out],f'{out}/delay{s}.txt')
    print('}')
