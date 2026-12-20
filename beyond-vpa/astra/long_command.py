from mix_command import *
i=int(sys.argv[1])
kind=['balanced','latin'][i//3]
print('cd /home/dev && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && {')
for trial in range(2):
    warm=kind=='latin' and trial==1
    seed=0 if warm else trial
    out=f'out/longmix/{kind}{i%3}_{trial}'
    body=program.replace('1000,4000,steps','1000,2000,4000,8000,16000,24000,32000,steps').replace('16000,24000,steps','16000,24000,32000,steps')
    if warm:
        body=body.replace("    for s in range(steps+1):","""    original=g.table.copy()
    u,v=next((i,j) for i in range(1,4) for j in range(1,4) if g.table[i,j]//2!=g.table[0,0]//2)
    g.table[0,0],g.table[u,v]=g.table[u,v],g.table[0,0]
    for s in range(steps+1):
        if s==5984:
            g.table[:]=original""")
    print('mkdir -p '+out)
    command(body,[i%3,seed,kind,48000,out],out+'/train.txt')
print('}')
