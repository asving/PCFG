from branch_collect import collect
import sys
i=int(sys.argv[1])
kind=['balanced','latin'][i//3]
modes=sys.argv[2:] or ['mix','matched']
if 'trade' in modes: kind='latin'
if 'attachment' in modes: kind=['direct','coupled'][i//3]
items=[f'{m}/{kind}{i%3}_{s}' for m in modes for s in (0,1)]
collect('apmix'+str(i),items,modes[0]+str(i))
