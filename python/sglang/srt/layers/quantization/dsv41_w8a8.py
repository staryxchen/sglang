"""Fixed, role-independent MXFP8 shape dispatch for DeepSeek V4.1 / SM120.

Import is CPU-only. Both disabled and enabled workers share one early runtime
initialization after CUDA set_device and before model loading/graph capture.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
import hashlib
import importlib
import json
import logging
import os
from pathlib import Path

_LOG = logging.getLogger(__name__)
_STATE = None
_PROFILE_PATH = Path(__file__).with_name('configs') / 'dsv41_sm120_runtime_v1.json'
_CONFIG_PATH = Path(__file__).with_name('configs') / 'dsv41_sm120_w8a8_unified_v1.json'
_SWITCH = 'SGLANG_DSV41_W8A8_GEMM_IMPL'
_LIBRARIES = (
    'flashinfer.gemm.gemm_mm_mxfp8_cute_dsl',
    'flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x',
    'flashinfer.gemm.gemm_base',
    'flashinfer.autotuner',
    'flashinfer.cute_dsl.utils',
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate configuration field: ' + key)
        result[key] = value
    return result


def _read(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=_object)


def contract_id(contract):
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()[:24]


def physical_contract(a, b, sx, sw, out_dtype, use_8x4_sf_layout=False):
    m, k = a.shape
    n = b.shape[1]
    return dict(kind='dense_mxfp8', m=m, n=n, k=k, a=_layout(a), b=_layout(b),
                sx=_layout(sx), sw=_layout(sw),
                out=dict(shape=[m,n], stride=[n,1], dtype=str(out_dtype), alignment_mod32=0),
                out_dtype=str(out_dtype), use_8x4_sf_layout=bool(use_8x4_sf_layout),
                out_buffer_required=False)

def _layout(tensor):
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()),
                dtype=str(tensor.dtype), alignment_mod32=tensor.data_ptr() % 32)


def eligible(a, b, sx, sw, out_dtype, use_8x4_sf_layout=False):
    import torch
    if (use_8x4_sf_layout or out_dtype != torch.bfloat16
            or not all(torch.is_tensor(v) for v in (a, b, sx, sw))
            or a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]
            or a.shape[0] <= 0 or b.shape[1] % 128 or a.shape[1] % 128
            or b.shape[1] < 128 or a.shape[1] < 128
            or a.dtype != torch.float8_e4m3fn or b.dtype != torch.float8_e4m3fn
            or not a.is_cuda or any(v.device != a.device for v in (b, sx, sw))
            or a.device.index != torch.cuda.current_device()
            or a.stride() != (a.shape[1], 1) or b.stride() != (1, a.shape[1])
            or a.data_ptr() % 32 or b.data_ptr() % 32):
        return False
    for scale in (sx, sw):
        if scale.dtype != torch.uint8 or scale.ndim != 1 or not scale.is_contiguous() or scale.data_ptr() % 16:
            return False
    groups = ((a.shape[1] // 32 + 3) // 4) * 4
    return sx.numel() == ((a.shape[0]+127)//128)*128*groups and sw.numel() == ((b.shape[1]+127)//128)*128*groups


@lru_cache(maxsize=None)
def _runner(pid, device_index, out_dtype):
    import torch
    if pid != os.getpid() or device_index != torch.cuda.current_device():
        raise RuntimeError('Explicit tactic runner must be created in its current worker/device')
    # Installed factory is private: its exact source hash is pinned in every
    # accepted table. Do not recreate internal classes or alter library globals.
    from flashinfer.gemm.gemm_mm_mxfp8_cute_dsl import _b12x_gemm_mxfp8_runner
    import flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x
    # Public mm_mxfp8 constructs the installed b12x runner with PDL=True.
    # Retain that existing launch policy; only tile/prefetch may vary.
    return _b12x_gemm_mxfp8_runner(12, 0, True, out_dtype)


def _inputs(a, b, sx, sw, out):
    # The installed b12x runner does not consume the workspace slot.
    return [a, b, sx, sw, out.dtype, out, None]


def normalize_tactic(tactic):
    if len(tactic) != 6:
        raise ValueError('Invalid tactic arity')
    tile, cluster, swap, prefetch, kernel, store = tactic
    if (tuple(cluster) != (1, 1) or swap is not False or type(prefetch) is not bool
            or kernel != 'sm120' or store is not None):
        raise ValueError('Only original unswapped b12x tile/prefetch configurations are allowed')
    return (tuple(tile), (1, 1), False, prefetch, 'sm120', None)


@lru_cache(maxsize=None)
def _valid_tile(n,k,out_dtype,tile):
    import cutlass
    from flashinfer.cute_dsl.utils import torch_to_cutlass_dtype
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm120_b12x import Sm120B12xBlockScaledDenseGemmKernel
    return Sm120B12xBlockScaledDenseGemmKernel.can_implement(
        cutlass.Float8E4M3FN,cutlass.Float8E8M0FNU,32,torch_to_cutlass_dtype(out_dtype),
        tile,(1,1),n,k,1,'k','k','n',swap_ab=False)


def run_tactic(a, b, sx, sw, out_dtype, tactic, out=None):
    import torch
    if not eligible(a,b,sx,sw,out_dtype):
        raise ValueError('Unsupported explicit MXFP8 tactic ABI')
    tactic = normalize_tactic(tactic)
    if out is None:
        out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=out_dtype)
    if (out.shape != (a.shape[0],b.shape[1]) or out.dtype != out_dtype
            or out.device != a.device or out.stride() != (b.shape[1],1)
            or out.data_ptr() % 16):
        raise ValueError('Invalid explicit tactic output buffer')
    runner = _runner(os.getpid(), a.device.index, out_dtype)
    if not _valid_tile(b.shape[1],a.shape[1],out_dtype,tactic[0]):
        raise ValueError('Tactic not legal for this native contract')
    return runner.forward(_inputs(a,b,sx,sw,out), tactic=tactic)


def _table_key(contract):
    m, n, k = (contract[name] for name in ('m', 'n', 'k'))
    if any(type(v) is not int or v <= 0 for v in (m, n, k)) or n % 128 or k % 128:
        raise ValueError('Invalid MXFP8 dimensions')
    groups = ((k // 32 + 3) // 4) * 4
    expected = dict(kind='dense_mxfp8', m=m, n=n, k=k,
        a=dict(shape=[m,k],stride=[k,1],dtype='torch.float8_e4m3fn',alignment_mod32=0),
        b=dict(shape=[k,n],stride=[1,k],dtype='torch.float8_e4m3fn',alignment_mod32=0),
        sx=dict(shape=[((m+127)//128)*128*groups],stride=[1],dtype='torch.uint8',alignment_mod32=contract['sx']['alignment_mod32']),
        sw=dict(shape=[((n+127)//128)*128*groups],stride=[1],dtype='torch.uint8',alignment_mod32=contract['sw']['alignment_mod32']),
        out=dict(shape=[m,n],stride=[n,1],dtype='torch.bfloat16',alignment_mod32=0),
        out_dtype='torch.bfloat16',use_8x4_sf_layout=False,out_buffer_required=False)
    if (contract != expected or contract['sx']['alignment_mod32'] not in (0,16)
            or contract['sw']['alignment_mod32'] not in (0,16)):
        raise ValueError('Unsupported fixed-table physical ABI')
    return (m,n,k,contract['sx']['alignment_mod32'],contract['sw']['alignment_mod32'])


@dataclass(frozen=True)
class WorkerState:
    pid: int
    device: int
    impl: str
    profile_sha256: str
    config_sha256: str | None
    entries: object


def initialize_worker(device, gpu_id, model_type):
    """One common early import/ABI check for baseline and fixed-table workers."""
    global _STATE
    if device != 'cuda' or model_type != 'deepseek_v41':
        return
    import torch
    if (not torch.cuda.is_initialized() or torch.cuda.current_device() != gpu_id
            or torch.cuda.is_current_stream_capturing()):
        raise RuntimeError('Initialize unified MXFP8 after set_device, before graph capture')
    impl = os.environ.get(_SWITCH, 'baseline')
    if impl not in ('baseline', 'sm120'):
        raise ValueError(f'{_SWITCH} must be baseline or sm120')
    enabled = impl == 'sm120'
    profile_sha = _sha(_PROFILE_PATH)
    config_sha = _sha(_CONFIG_PATH) if enabled else None
    identity = (os.getpid(), gpu_id, impl, profile_sha, config_sha)
    if _STATE is not None:
        if identity != (_STATE.pid, _STATE.device, _STATE.impl,
                        _STATE.profile_sha256, _STATE.config_sha256):
            raise RuntimeError('Unified MXFP8 worker configuration is immutable')
        return
    if torch.cuda.get_device_capability(gpu_id) != (12,0):
        if enabled:
            raise ValueError('Fixed MXFP8 table requires SM120')
        _STATE = WorkerState(*identity, MappingProxyType({}))
        return
    profile = _read(_PROFILE_PATH)
    import flashinfer
    if (profile['schema_version'] != 1 or profile['torch_version'] != torch.__version__
            or profile['flashinfer_version'] != flashinfer.__version__
            or profile['sm_count'] != torch.cuda.get_device_properties(gpu_id).multi_processor_count):
        raise ValueError('Unified MXFP8 runtime version/hardware mismatch')
    # This installed b12x module changes a CUTLASS scheduler at import time.
    # Import it once here in BOTH arms; never reload or add another monkeypatch.
    for name in _LIBRARIES:
        module = importlib.import_module(name)
        if _sha(module.__file__) != profile['library_sources'][name]:
            raise ValueError('Unified MXFP8 library source mismatch: ' + name)
    entries = {}
    if enabled:
        table = _read(_CONFIG_PATH)
        if (table['schema_version'] != 2 or table['config_version'] != 'dsv41-sm120-w8a8-unified-v1'
                or table['runtime_profile_sha256'] != profile_sha):
            raise ValueError('Unified MXFP8 fixed-table schema/runtime mismatch')
        for gid, entry in table['entries'].items():
            if contract_id(entry['contract']) != gid or entry['backend'] != 'b12x':
                raise ValueError('Invalid fixed MXFP8 table key/backend')
            key = _table_key(entry['contract'])
            if key in entries:
                raise ValueError('Duplicate fixed MXFP8 physical contract')
            action = entry['action']
            if action == 'fixed_tactic':
                tactic = normalize_tactic(entry['tactic'])
                if not _valid_tile(key[1], key[2], torch.bfloat16, tactic[0]):
                    raise ValueError('Illegal fixed MXFP8 tactic')
            elif action == 'public_default' and entry['tactic'] is None:
                tactic = None
            else:
                raise ValueError('Invalid fixed MXFP8 action')
            entries[key] = (action, tactic)
        if len(entries) != 171:
            raise ValueError('Version 1 table must contain 171 physical contracts')
    _STATE = WorkerState(*identity, MappingProxyType(entries))
    _LOG.info('Unified MXFP8 initialized: impl=%s entries=%d profile=%s config=%s',
              impl, len(entries), profile_sha, config_sha)


def maybe_dispatch(original, a, b, sx, sw, out_dtype, use_8x4_sf_layout=False, backend='auto'):
    state = _STATE
    if state is not None:
        import torch
        if state.pid != os.getpid() or state.device != torch.cuda.current_device():
            raise RuntimeError('Unified MXFP8 state belongs to another worker/device')
    if (state is None or not state.entries or backend not in ('cutlass', 'b12x')
            or not eligible(a,b,sx,sw,out_dtype,use_8x4_sf_layout)):
        return original(a,b,sx,sw,out_dtype=out_dtype,
                        use_8x4_sf_layout=use_8x4_sf_layout,backend=backend)
    key = (a.shape[0], b.shape[1], a.shape[1], sx.data_ptr()%32, sw.data_ptr()%32)
    entry = state.entries.get(key)
    if entry is None:
        return original(a,b,sx,sw,out_dtype=out_dtype,
                        use_8x4_sf_layout=use_8x4_sf_layout,backend=backend)
    action, tactic = entry
    if action == 'public_default':
        from flashinfer.autotuner import autotune
        with autotune(False, skip_ops={'mxfp8_gemm'}):
            return original(a,b,sx,sw,out_dtype=out_dtype,
                            use_8x4_sf_layout=False,backend='b12x')
    # A selected kernel failure is an error, never an implicit base fallback.
    return run_tactic(a,b,sx,sw,out_dtype,tactic)


