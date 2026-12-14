"""Stage the pinned compiler dependency for an offline Docker build."""
from pathlib import Path
import argparse,hashlib,json,shutil
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--compiler-archive',required=True,type=Path);a=p.parse_args()
lock=json.loads((root/'compiler_dependency_lock.json').read_text())
source=a.compiler_archive.expanduser().resolve()
h=hashlib.sha256()
with source.open('rb')as f:
    for block in iter(lambda:f.read(8<<20),b''):h.update(block)
if source.stat().st_size!=lock['size_bytes']or h.hexdigest()!=lock['sha256']:
    raise SystemExit('Compiler archive differs from the pinned V101 dependency')
target=root/'vendor_compiler'/lock['filename'];target.parent.mkdir(exist_ok=True)
if source!=target.resolve():shutil.copy2(source,target)
print(json.dumps(dict(status='ready',compiler_archive=str(target),sha256=lock['sha256'],old_custom_image_required=False)))
