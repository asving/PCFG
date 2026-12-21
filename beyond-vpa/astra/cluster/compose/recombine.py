mode,gid,home=sys.argv[1:]
i=MODES.index(mode)
with torch.cuda.stream(torch.cuda.Stream()):
    for dest in ['variable','variablekey','route']:
        if dest=='route' and int(gid)!=0: continue
        train(int(gid),i//3,dest,Path(home)/dest,steps=12000,save=False,recombine=True)
torch.cuda.synchronize()
print('complete')
