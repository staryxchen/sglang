"""Install the exact frozen compiler without a previous custom image or network."""
from pathlib import Path
import argparse,hashlib,json,platform,sys,tarfile
root=Path(__file__).resolve().parent
lock=json.loads((root/'compiler_dependency_lock.json').read_text())
p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);a=p.parse_args()
assert sys.version_info[:2]==(3,12)and platform.system()=='Linux'and platform.machine()=='x86_64'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()
assert a.archive.stat().st_size==lock['size_bytes']and sha(a.archive)==lock['sha256']
target=Path(lock['target']);target.mkdir(parents=True,exist_ok=True)
assert not any(target.iterdir()),'Compiler installation target must be empty'
with tarfile.open(a.archive,'r:gz')as t:t.extractall(target,filter='data')
manifest=json.loads((root/'compiler_runtime_sha256.json').read_text())
for n,d in manifest.items():assert sha(target/n)==d,n
print(json.dumps(dict(status='passed',compiler_files=len(manifest),old_custom_image_required=False,gpu_used=False)))
