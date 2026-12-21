from branch_collect import collect
import sys
for j in sys.argv[1:]:
    collect('apdelay'+j,['delay/shard'+j],'spdelay'+j)
