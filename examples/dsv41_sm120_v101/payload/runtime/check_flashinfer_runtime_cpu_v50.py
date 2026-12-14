"""CPU import/selection test; no GPU attention or model-quality claim."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import cached_flashinfer_h32_bf16split_0522_v50 as runtime
from flashinfer_hot_mla_bf16split_v50 import HotFlashInfer, shape_qualified

assert not torch.cuda.is_available()
B = Path('/test')
selection = json.loads((B / 'tc_head_tiles_v32_selection.json').read_text())
fi = HotFlashInfer(B / 'flashinfer_h32_bf16split_selection_v50.json',
                  B / 'flashinfer071_native_v44_cpu_manifest.json', selection['selected']['ptx_sha256'])
cases = [(2048, 512, 128, True), (2048, 512, 256, True),
         (2048, 128, 128, False), (2048, 128, 256, False),
         (1024, 512, 128, False), (1856, 512, 256, False),
         (4096, 512, 128, False), (2048, 512, 64, False),
         (2048, 512, 512, False), (0, 512, 128, False)]
for q, top, page, wanted in cases:
    assert shape_qualified(q, top, page) == wanted
    assert fi.eligible(dict(O_ptr=SimpleNamespace(shape=(q, 64, 512)), topk=top, page_size=page)) == wanted
assert callable(runtime.make_hook) and not runtime._installed
result = dict(status='passed_cpu_import_and_shape_selector', cuda_available=False, cases=len(cases),
              helper_sha256=hashlib.sha256((B / 'flashinfer_hot_mla_bf16split_v50.py').read_bytes()).hexdigest(),
              runtime_sha256=hashlib.sha256(Path(runtime.__file__).read_bytes()).hexdigest(),
              native_metadata=fi.metadata,
              scope='Actual image CPU imports, native source/version identity and ten exact shape-selector cases. No GPU kernels, model forwards, precision or performance qualified here.')
Path('/out/result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
