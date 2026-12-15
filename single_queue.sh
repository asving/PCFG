#!/bin/bash
# mess3_single layer sweep on a pod: 4 trainings at once on one GPU, outputs outside the synced folder.
cd /home/dev/workspace
mkdir -p /home/dev/out runs
export OMP_NUM_THREADS=1
for L in 1 2 3 4; do
  python train.py --process mess3_single --layers $L --steps 20000 --batch 64 --device cuda --threads 1 --seed 0 --tag single \
    > /home/dev/out/single_L$L.log 2>&1 &
done
wait
echo ALLDONE >> /home/dev/out/single_done
