"""Install only the 36 frozen FlashInfer V101 overlays in the active environment."""
from pathlib import Path
import hashlib,json,shutil,sysconfig
root=Path(__file__).resolve().parent
site=Path(sysconfig.get_paths()['purelib'])
expected=json.loads((root/'payload/installed_overlay_manifest.json').read_text())
for absolute,digest in expected.items():
    relative=absolute.split('/site-packages/',1)[1]
    source=root/'third_party/flashinfer_overlay'/relative
    assert hashlib.sha256(source.read_bytes()).hexdigest()==digest,relative
    target=site/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==digest,relative
print(json.dumps(dict(status='passed',installed_overlays=len(expected),gpu_used=False)))
