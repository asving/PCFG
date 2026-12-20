from mix_command import *
i=int(sys.argv[1])
kind=['direct','coupled'][i//3]
body=program[:program.index('@lru_cache')]+(src/'ambiguity.py').read_text()+'\n'+program[program.index('def train('):]
body=body.replace('Grammar(gid,kind)','Attachment(gid,kind)').replace('reshape(-1,9)','reshape(-1,10)')
body=body[:body.index('    seq,ref,meta=')]+'    report=diagnostics(g)\n'+body[body.index('    graph=None'):]
body=body[:body.index('                logits=torch.cat')] + """                record[s]=m=report(model)
                print(s,m['all'],m['last'],m['gain'],flush=True)
                if s==steps:
""" + body[body.index('                    torch.save'):]
body=body.replace('d=96,depth=4','d=64,depth=3')
print('cd /home/dev && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && {')
for s in (0,1):
    out=f'out/attachment/{kind}{i%3}_{s}'
    print('mkdir -p '+out)
    command(body,[i%3,s,kind,12000,out],out+'/train.txt')
print('}')
