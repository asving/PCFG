# deck's launcher for astra's command.sh grid: same runs, 4 at a time, outputs outside the synced folder.
set -u
export OMP_NUM_THREADS=1
O=/home/dev/out; mkdir -p $O
cp /home/dev/workspace/turn.py $O/
cd $O
run() { python -u turn.py --device cuda --n 32 --d 128 --layers "$1" --batch 64 --lr .001 --steps 12000 --every 500 --save 3000 6000 --seed "$2" --out . > "L$1_s$2.txt" 2>&1; }
for s in 0 1; do for L in 4 2 6; do run $L $s & while [ "$(jobs -r | wc -l)" -ge 4 ]; do sleep 5; done; done; done
wait
mkdir -p /mnt/simplex-shared/pcfg-beyond-vpa/turn && cp -r $O/* /mnt/simplex-shared/pcfg-beyond-vpa/turn/
echo ALLDONE > $O/DONE
