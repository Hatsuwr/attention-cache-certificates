from pathlib import Path
import hashlib
base=Path(__file__).resolve().parent
lines=(base/'RELEASE_SHA256SUMS').read_text(encoding='utf8').splitlines()
seen=set()
for line in lines:
    digest,name=line.split('  ',1)
    p=(base/name).resolve()
    if base not in p.parents or p in seen or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
        raise SystemExit('Invalid or changed file: '+name)
    seen.add(p)
if not seen:raise SystemExit('Empty inventory')
# The dependency search path can put Mathlib's Cache library first.
lean=base/'lean'
if (lean/'Cache').exists() or not (lean/'P13Cache'/'Softmax.lean').is_file():
    raise SystemExit('Keep the project library separate from Mathlib Cache.')
if 'public import P13Cache.Softmax' not in (lean/'CacheCheck.lean').read_text(encoding='utf8'):
    raise SystemExit('Check the module root in CacheCheck.lean.')
print('Verified',len(seen),'files.')
