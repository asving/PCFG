from mix_command import *
def build(m):
    body=program.split("if __name__==")[0]+f"\nMODE={m!r}\n"+(src/'dials.py').read_text()
    body=body.replace('reshape(-1,9)','reshape(-1,g.k)')
    if m!='trade':
        body=body.replace('np.exp(z[:,8])-np.exp(z[:,7])','np.exp(z[:,9:]).sum(1)-np.exp(z[:,7:9]).sum(1)')
    return body

if __name__=='__main__':
    i=int(sys.argv[1])
    print('cd /home/dev && export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 && {')
    if len(sys.argv)==2:
        for m in (['trade'] if i<3 else ['split','rich']):
            for seed in range(2):
                out=f'out/{m}/latin{i%3}_{seed}'
                print('mkdir -p '+out)
                command(build(m)+"if __name__=="+program.split("if __name__==")[1],[i%3,seed,'latin',12000,out],out+'/train.txt')
    else:
        body=program.split("if __name__==")[0]+(src/'restrict.py').read_text().split('Grammar=Restricted')[0]+(src/'test.py').read_text().split('if __name__==')[0]+(src/sys.argv[2]).read_text()
        command(body,[i],f'out/{sys.argv[2]}{i}.log')
    print('}')
