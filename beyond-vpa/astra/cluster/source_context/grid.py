"""Portable launcher for source_context. Only dependency beyond turn.py is stdlib.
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
    cue: str
    radius: int
    n: int = 32
    steps: int = 12000
    d: int = 128

    @property
    def name(self):
        return f'r{self.radius}/{self.group}/{self.cue}_L{self.layers}_s{self.seed}'

    def command(self, path, device, smoke=False):
        steps = 2 if smoke else self.steps
        checkpoints = [1] if smoke else [s for s in (3000, 6000, 12000, 18000, 24000) if s < steps]
        cmd = [sys.executable, '-u', str(Path(__file__).with_name('turn.py').resolve()),
               '--device', device, '--n', self.n, '--d', self.d, '--layers', self.layers,
               '--heads', self.d//32, '--batch', 4 if smoke else 64, '--lr', .001,
               '--steps', steps, '--every', 1 if smoke else 500, '--save', *checkpoints,
               '--eval_seqs', 8 if smoke else 512, '--seed', self.seed, '--out', path,
               '--cue', self.cue, '--radius', self.radius]
        if self.group == 'fifo':
            cmd.append('--fifo')
        return list(map(str, cmd))

    def weight(self):
        # Scheduling estimate only, proportional to dense projection work.
        return self.n*self.steps*self.layers*self.d**2


def grid():
    # r=0 identical by symmetry. The previous FIFO full cell uses the same
    # initialization, RNG, data and kernel. Reuse those three checkpoints.
    for s in range(3):
        for r in [1,2,4,8]:
            for order in ['fifo','stack']:
                yield Fit(order, s, 2, 'hid', r)
        yield Fit('fifo', s, 2, 'hid', 0)
        yield Fit('stack', s, 2, 'hid', -1)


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
    order = 'fifo' if fit.group == 'fifo' else 'stack'
    steps = [1,2] if args.smoke else [s for s in (3000, 6000, 12000, 18000, 24000, 36000) if s <= fit.steps]
    files = ['train.txt'] + [
        f'{fit.cue}_{order}_n{fit.n}_d{fit.d}_L{fit.layers}_s{fit.seed}_{s}.pt' for s in steps]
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
        fits = list({(f.group,f.radius):f for f in fits}.values())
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
