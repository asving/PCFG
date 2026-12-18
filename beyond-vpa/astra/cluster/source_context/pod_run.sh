# deck's wrapper: one shard of astra's source_context grid, detached; results also copied to shared storage
set -u
export OMP_NUM_THREADS=1
cd /home/dev/workspace
SHARDS=2 SHARD=$1 bash command.sh > /home/dev/shard.log 2>&1
mkdir -p /mnt/simplex-shared/pcfg-beyond-vpa/source_context && cp -r /home/dev/out/source_context/* /mnt/simplex-shared/pcfg-beyond-vpa/source_context/
echo ALLDONE > /home/dev/out/DONE
