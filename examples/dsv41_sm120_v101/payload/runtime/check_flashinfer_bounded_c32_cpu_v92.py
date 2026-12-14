"""CPU import/selection test; no GPU attention or model-quality claim."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import cached_flashinfer_bounded_c32_v92 as runtime
from flashinfer_hot_mla_bounded_c32_v92 import HotFlashInfer, shape_qualified

assert not torch.cuda.is_available()
B = Path('/test')
selection = json.loads((B / 'tc_head_tiles_v32_selection.json').read_text())
fi = HotFlashInfer(B / 'flashinfer_bounded_c32_selection_v92.json',
                  B / 'flashinfer071_native_v44_cpu_manifest.json', selection['selected']['ptx_sha256'])
cases = [(q,512,p,True) for q in [512,640,736,832,928,1024,2048,4096] for p in [128,256]]
cases += [(q,top,page,False) for q,top,page in [(0,512,128),(511,512,128),(513,512,128),(2047,512,128),(4095,512,128),(512,128,128),(1024,128,256),(1024,512,64),(1024,512,512),(4097,512,256)]]
for q, top, page, wanted in cases:
    assert shape_qualified(q, top, page) == wanted
    assert fi.eligible(dict(O_ptr=SimpleNamespace(shape=(q, 64, 512)), topk=top, page_size=page)) == wanted
assert callable(runtime.make_hook) and not runtime._installed
result = dict(status='passed_cpu_import_and_shape_selector', cuda_available=False, cases=len(cases),
              helper_sha256=hashlib.sha256((B / 'flashinfer_hot_mla_bounded_c32_v92.py').read_bytes()).hexdigest(),
              runtime_sha256=hashlib.sha256(Path(runtime.__file__).read_bytes()).hexdigest(),
              native_metadata=fi.metadata,
              scope='Actual image CPU imports, native source/version identity and ten exact shape-selector cases. No GPU kernels, model forwards, precision or performance qualified here.')
Path('/out/result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
