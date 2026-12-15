#!/bin/bash
# after single_queue.sh: validation and stack readout for each layer count, outputs to /home/dev/out
cd /home/dev/workspace
export OMP_NUM_THREADS=1
while [ ! -f /home/dev/out/single_done ]; do sleep 20; done
for L in 1 2 3 4; do
  R=runs/mess3_single_single_d128_L${L}_T128_s0
  (python validate.py $R > /home/dev/out/single_L$L.validate.txt 2>&1; python stack.py $R > /home/dev/out/single_L$L.stack.txt 2>&1) &
done
wait
cp runs/mess3_single_single_* /home/dev/out/
echo POSTDONE >> /home/dev/out/single_done
