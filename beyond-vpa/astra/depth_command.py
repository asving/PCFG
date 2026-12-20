from mix_command import *
i=int(sys.argv[1])
kind=['cap','skip'][i//3]
body=program.replace('def train(', (src/'depth.py').read_text()+'\ndef train(')
body=body.replace('g=Grammar(gid,kind)','g=Depth(gid,kind)')
body=body.replace('    graph=None',"""    test=Grammar(gid,'balanced')
    xt,rt,mt=test.draw(np.random.default_rng(8154),20000,True)
    xt=torch.as_tensor(xt[:,:-1],device=device)
    graph=None""")
body=body.replace('        mask=h==a','        mask=h==a\n        if not mask.any(): continue')
body=body.replace('for j in range(3,8)]','for j in range(3,8) if j in m]')
body=body.replace('if s in (1000,4000,steps):',"""if s in (1000,4000,12000,steps):
                    lp=torch.cat([model(x) for x in xt.split(512)]).cpu().double().log_softmax(-1).numpy()
                    record[s]['test']=stats(test,mt,rt,lp)
                if s==steps:""")
print('cd /home/dev && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && {')
for s in (0,1):
    out=f'out/depth/{kind}{i%3}_{s}'
    print('mkdir -p '+out)
    command(body,[i%3,s,kind,24000,out],out+'/train.txt')
print('}')
