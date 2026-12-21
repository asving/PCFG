mode,gid,home=sys.argv[1:]
# One fit per job, six replications for each condition.
i=MODES.index(mode)
with torch.cuda.stream(torch.cuda.Stream()):
    for dest in ['variablekey','fixedkey']:
        if int(gid)==i%3:
            train(int(gid),i//3,dest,Path(home)/dest,steps=32000,save=None)
torch.cuda.synchronize()
print('complete')
