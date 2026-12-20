from branch_collect import collect
import sys
for i in map(int,sys.argv[1:]):
    kind=['balanced','latin'][i//3]
    collect('apmix'+str(i),[f'longmix/{kind}{i%3}_{s}/probe.json' for s in (0,1)],'probe'+str(i))
