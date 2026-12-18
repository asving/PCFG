# deck's wrapper: run one shard of astra's grid detached; copy results to shared storage at the end
set -u
export OMP_NUM_THREADS=1
cd /home/dev/workspace
SHARDS=3 SHARD=$1 bash command.sh > /home/dev/shard.log 2>&1
mkdir -p /mnt/simplex-shared/pcfg-beyond-vpa/turn_scale && cp -r /home/dev/out/turn_scale/* /mnt/simplex-shared/pcfg-beyond-vpa/turn_scale/
echo ALLDONE > /home/dev/out/DONE
