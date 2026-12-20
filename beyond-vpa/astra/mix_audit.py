"""Audit the local copies against the pod digests and validate the run matrix."""
import json, hashlib, math
from pathlib import Path
root=Path('cluster/out')
folders=['mix','matched','trade','split','rich','longmix','attachment','depth']
files=set()
for group in ('mix','trade','split','longmix','probe','attachment','depth'):
    for path in Path('runs').glob(group+'[0-5].md5'):
        for line in path.read_text().splitlines():
            digest,name=line.split()
            assert name not in files
            files.add(name)
            assert hashlib.md5((root/name).read_bytes()).hexdigest()==digest
actual={str(f.relative_to(root)) for folder in folders for f in (root/folder).rglob('*') if f.is_file()}
assert files==actual
print('MD5 verified',len(files),'local files')
def finite(x):
    if isinstance(x,dict):
        return all(finite(v) for v in x.values())
    if isinstance(x,list):
        return all(finite(v) for v in x)
    return not isinstance(x,float) or math.isfinite(x)
count=0
for folder in folders:
    paths=sorted((root/folder).glob('*/stats.json'))
    assert len(paths)==(6 if folder in ('trade','split','rich') else 12)
    for p in paths:
        z=json.loads(p.read_text())
        name,trial=p.parent.name.split('_')
        assert z['g']==int(name[-1]) and z['kind']==name[:-1]
        assert z['seed']==(0 if folder=='longmix' and name.startswith('latin') else int(trial))
        assert z['steps']=={'longmix':48000,'depth':24000}.get(folder,12000)
        assert str(z['steps']) in z['records'] and finite(z)
        assert (p.parent/f"{z['steps']}.pt").exists()
        for f in p.parent.glob('*.json'):
            assert finite(json.loads(f.read_text()))
    print(folder,len(paths),'fits')
    count+=len(paths)
print(count,'complete fits')
