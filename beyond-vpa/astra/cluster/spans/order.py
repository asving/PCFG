if __name__=='__main__':
    i,seed,home=sys.argv[1:]
    i,seed,home=int(i),int(seed),Path(home)
    r=[8,16][i//3]
    mode=['dense','staged','shuffled'][i%3]
    with torch.cuda.stream(torch.cuda.Stream()):
        for init in (seed,1-seed):
            key=f'{mode}g{seed}s{init}'
            fit(Product(r,seed),init,mode,home/key)
    torch.cuda.synchronize()
    print('complete')
