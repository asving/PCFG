#!/bin/bash
# K = 2 hidden-type Mess3 (mess3_two), 4 layers, two seeds; then validation. Outputs outside the synced folder.
cd /home/dev/workspace
mkdir -p /home/dev/out runs
export OMP_NUM_THREADS=1
for s in 0 1; do
  (R=runs/mess3_two_two_d128_L4_T128_s$s
   python train.py --process mess3_two --layers 4 --steps 20000 --batch 64 --device cuda --threads 1 --seed $s --tag two > /home/dev/out/two_s$s.log 2>&1
   python validate.py $R > /home/dev/out/two_s$s.validate.txt 2>&1
   cp $R.* /home/dev/out/) &
done
wait
echo ALLDONE >> /home/dev/out/two_done
