mode,gid,home=sys.argv[1:]
i=MODES.index(mode)
src=['fixed','route',None,'fixedkey','route',None][i]
dst='variable' if i<3 else 'variablekey'
with torch.cuda.stream(torch.cuda.Stream()):
    for s in [0,1]:
        name=f'g{gid}s{s}'
        init=Path('/mnt/simplex-shared/pcfg-beyond-vpa/compose')/src/name/'12000.pt' if src else None
        train(int(gid),s,dst,Path(home)/name,steps=6000,initial=init,offset=6112,save=False)
torch.cuda.synchronize()
print('complete')
