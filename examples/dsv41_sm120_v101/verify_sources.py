"""Verify a patched checkout, or the installed source build, without using GPUs."""
from pathlib import Path
import argparse,hashlib,importlib.metadata,json,sysconfig
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--installed',action='store_true');a=p.parse_args()
repo=Path('/sgl-workspace/sglang') if a.installed else root.parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
expected=json.loads((root/'image_source_expected.json').read_text())
for name,digest in expected.items():assert sha(repo/name)==digest,name
runtime=json.loads((root/'runtime_manifest.json').read_text())
runtime_root=root/'payload/runtime'
for name,digest in runtime.items():assert sha(runtime_root/name)==digest,name
overlays=json.loads((root/'payload/installed_overlay_manifest.json').read_text())
site=Path(sysconfig.get_paths()['purelib']) if a.installed else root/'third_party/flashinfer_overlay'
for absolute,digest in overlays.items():
    name=absolute.split('/site-packages/',1)[1]
    assert sha(site/name)==digest,name
manifest_root=site/'flashinfer/moe_ep/kernel_src/sm120/cake_mxfp4_megamoe/src'
seal=json.loads((manifest_root/'cake_sm120_megamoe_manifest.json').read_text())
assert seal['arch']=='sm_120a'
for name,digest in seal['device']['sources'].items():assert sha(manifest_root/name)==digest,name
for item in seal['device']['instances']+[seal['binding'],seal['geometry']]:
    assert sha(manifest_root/item['path'])==item['sha256'],item['path']
if a.installed:
    baseline=json.loads((root/'BASELINE.json').read_text())
    import triton
    from triton.backends.nvidia.compiler import get_ptxas
    assert triton.__version__==baseline['triton']
    compiler_root=Path(baseline['compiler_dependency']['target'])
    compiler_files=json.loads((root/'compiler_runtime_sha256.json').read_text())
    for n,d in compiler_files.items():assert sha(compiler_root/n)==d,n

    assert importlib.metadata.version('sglang')=='0.5.22'
    assert importlib.metadata.version('flashinfer-python')=='0.7.1'
    assert importlib.metadata.version('torch')==baseline['torch']
    assert sha(Path(get_ptxas(120).path))==baseline['ptxas_sha256']
    for name,digest in json.loads((root/'flashinfer_base_source_expected.json').read_text()).items():
        assert sha(site/name)==digest,name
    native=json.loads((runtime_root/'flashinfer071_native_v44_cpu_manifest.json').read_text())
    for name,digest in native['files'].items():assert sha(Path(name))==digest,name
    cpp=json.loads((runtime_root/'flashinfer071_native_cpp_v47_manifest.json').read_text())
    data=site/'flashinfer/data'
    for name,digest in cpp['files'].items():assert sha(data/name)==digest,name
print(json.dumps(dict(status='passed',release='V101',installed=a.installed,
    sglang_source_files=len(expected),runtime_files=len(runtime),flashinfer_overlay_files=len(overlays),
    cake_generated_source_seal=True,gpu_used=False)))
