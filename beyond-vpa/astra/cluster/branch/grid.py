"""Portable launcher for branch. Needs run.py, processes.py, NumPy and PyTorch.
Run from this directory. Each pod sees one GPU. SHARD in command.sh is zero based.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys


@dataclass(frozen=True)
class Fit:
    group: str
    seed: int
    layers: int
    grammar: int = 0
    steps: int = 12000
    d: int = 128

    @property
    def name(self):
        return f'{self.group}/g{self.grammar}_L{self.layers}_s{self.seed}'

    def checkpoints(self,smoke):
        return [1,2] if smoke else [1500,3000,6000,self.steps]

    def command(self, path, device, smoke=False):
        checkpoints = self.checkpoints(smoke)
        cmd = [sys.executable, '-u', str(Path(__file__).with_name('run.py').resolve()),
               '--device', device, '--grammar', self.grammar, '--d', self.d, '--layers', self.layers,
               '--heads', 4, '--batch', 4 if smoke else 64, '--lr', .001,
               '--steps', checkpoints[-1], '--every', 1 if smoke else 500, '--save', *checkpoints[:-1],
               '--eval_seqs', 8 if smoke else 512, '--seed', self.seed, '--out', path,
               '--mode', self.group]
        return list(map(str, cmd))

    def weight(self):
        return self.steps*self.layers*self.d**2


def grid():
    for s in range(2):
        for l in (2,4,6):
            for mode in ('visible','partial','blind'):
                yield Fit(mode,s,l)
            for g in range(3):
                for mode in ('fixed','known','hidden'):
                    yield Fit(mode,s,l,g)


def partition(parts):
    queues = [[] for _ in range(parts)]
    work = [0]*parts
    for fit in sorted(grid(), key=Fit.weight, reverse=True):
        j = work.index(min(work))
        queues[j].append(fit)
        work[j] += fit.weight()
    return queues


def launch(fit, args):
    folder = args.out / fit.name
    folder.mkdir(exist_ok=True, parents=True)
    cmd = fit.command(folder, args.device, args.smoke)
    marker = folder/'done.json'
    if marker.is_file():
        saved = json.loads(marker.read_text())
        if saved['fit'] != vars(fit) or saved['smoke'] != args.smoke:
            raise RuntimeError(f'{fit.name} has an incompatible completion marker')
        if all((folder/name).is_file() and (folder/name).stat().st_size == size
               for name, size in saved['files'].items()):
            return 'skipped'
    print('start', fit.name, flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    with (folder/'train.txt').open('w') as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    files = ['train.txt'] + [
        f'{fit.group}_g{fit.grammar}_L{fit.layers}_d{fit.d}_s{fit.seed}_{s}.pt'
        for s in fit.checkpoints(args.smoke)]
    sizes = {name:(folder/name).stat().st_size for name in files}
    if min(sizes.values()) == 0:
        raise RuntimeError(f'{fit.name} empty output')
    pending = marker.with_suffix('.tmp')
    pending.write_text(json.dumps(dict(fit=vars(fit), smoke=args.smoke, cmd=cmd, files=sizes), indent=2))
    pending.replace(marker)
    return 'done'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('out'))
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Two updates for one example per group')
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or args.jobs < 1:
        parser.error('require 0 <= shard < shards and positive jobs')
    fits = partition(args.shards)[args.shard]
    if args.smoke:
        args.out /= 'smoke'
        fits = list({f.group:f for f in fits}.values())
    print('shard', args.shard, 'of', args.shards, 'fits', len(fits),
          'planned updates', sum(2 if args.smoke else f.steps for f in fits))
    if args.list:
        for f in fits:
            print(f.name, ' '.join(f.command(args.out / f.name, args.device, args.smoke)))
        return
    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(launch, f, args): f for f in fits}
        for future in as_completed(futures):
            fit = futures[future]
            try:
                print(future.result(), fit.name, flush=True)
            except Exception as exc:
                print('FAILED', fit.name, exc, file=sys.stderr, flush=True)
                failed.append(fit.name)
    if failed:
        sys.exit(f'Failed fits: {failed}')
    print('complete', args.shard, flush=True)


if __name__ == '__main__':
    main()
