if __name__=='__main__':
    kind,seed,home=sys.argv[1:]
    seed,home=int(seed),Path(home)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(kind,seed,24,6,home/f'n24L6s{seed}',24000)
    torch.cuda.synchronize()
    print('complete')
