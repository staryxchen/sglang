"""Native FI0.7.1 dual BF16QK/FP8PV hot512 MLA; touched-page conversion is inside every call.

Only operator-qualified query2048/TopK512/page128-or256 shapes are eligible.
The caller supplies hot EXTEND provenance. Captured calls consume FI outputs
and compare unconsumed H32 shadows; timed calls do not run reference checks.
"""
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path

import torch
import triton
from flashinfer.mla._sparse_mla_sm120 import _sparse_mla_sm120_paged_attention
from sglang.kernels.ops.attention import flash_mla_sm120 as page_module
from historical_tensorcore_matched import _sm120_mla_tensorcore_matched_kernel


def shape_qualified(queries, topk, page):
    return (queries, topk, page) in [(q,512,p) for q in [512, 640, 736, 832, 928, 1024, 2048, 4096] for p in [128,256]]


class HotFlashInfer:
    def __init__(self, selection_path, manifest_path, reference_ptx):
        sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        selection = json.loads(Path(selection_path).read_text())
        native = json.loads(Path(manifest_path).read_text())
        assert selection['threshold'] == .97
        expected = {(q,512,p) for q in [512, 640, 736, 832, 928, 1024, 2048, 4096] for p in [128,256]}
        actual = {(r['queries'], r['topk'], r['page']) for r in selection['selected_families']
                  if r['selected_for_model_trial'] and r['quality_passed']}
        assert expected == actual
        assert sha(manifest_path) == selection['native_manifest_sha256']
        cpp_path=Path(selection_path).parent/selection['native_cpp_manifest_file']
        assert sha(cpp_path)==selection['native_cpp_manifest_sha256']
        cpp=json.loads(cpp_path.read_text())
        cpp_root=Path('/opt/sglang/lib/python3.12/site-packages/flashinfer/data')
        assert all(sha(cpp_root/n)==h for n,h in cpp['files'].items())

        assert native['version'] == importlib.metadata.version('flashinfer-python') == '0.7.1'
        assert all(sha(p) == h for p, h in native['files'].items())
        assert sha(page_module.__file__) == native['split_source_sha256']
        self.reference_ptx = set(reference_ptx)
        self.metadata = dict(version='0.7.1', threshold=.97, helper_sha256=sha(__file__),
            selection_sha256=sha(selection_path), native_manifest_sha256=sha(manifest_path),
            native_source_sha256=native['files'], page_split_source_sha256=native['split_source_sha256'],
            selected_families=sorted(expected), native_cpp_manifest_sha256=sha(cpp_path), numeric_route='DSV4dualBF16QK_FP8PV', scope=__doc__)

    def eligible(self, v):
        return shape_qualified(v['O_ptr'].shape[0], v['topk'], v['page_size'])

    def run(self, v, phase, cache_kind, shadow):
        assert cache_kind == 'hot' and self.eligible(v)
        out, lse, raw = v['O_ptr'], v['LSE_ptr'], v['cache_uint8_ptr']
        q = out.shape[0]
        ps, pb = v['page_size'], v['page_bytes']
        assert v['H'] == 64 and v['NOPE_PAD'] == 512 and v['ROPE_DIM'] == 64 and v['NOPE_DIM_RT'] == 448
        assert v['scale_section_off'] == ps * 576
        assert out.is_contiguous() and lse.is_contiguous() and out.dtype == torch.bfloat16 and lse.dtype == torch.float32
        assert raw.dtype == torch.uint8 and raw.stride() == (1,) and raw.numel() % pb == 0
        # This exact adapter was included in the selected operator ABBA times.
        # It is recreated and copied for every current input; no KV data reuse.
        cache = raw.as_strided((raw.numel() // pb, ps, 1, 584), (pb, 584, 584, 1))
        split = page_module._split_kv_pages_to_64(cache, ps, touched_indices=v['indices_ptr'])
        original = v['indices_ptr']
        first, second = original[:, :256].contiguous(), original[:, 256:].contiguous()
        lengths = v['topk_len_ptr'] if v['has_topk_len'] else None
        first_len = lengths.clamp(min=0, max=256) if lengths is not None else None
        second_len = (lengths-256).clamp(min=0, max=256) if lengths is not None else None
        _sparse_mla_sm120_paged_attention(v['Q_ptr'], split, first, out, lse,
            v['sm_scale'], topk_length=first_len, attn_sink=None,
            extra_kv_cache=split, extra_indices=second, extra_topk_length=second_len,
            mid_out=None, mid_lse=None, lse_scale=math.log(2), prefill_impl='mg')
        phase['flashinfer_calls'] = phase.get('flashinfer_calls', 0) + 1
        phase['flashinfer_partition_calls']=phase.get('flashinfer_partition_calls',0)+1
        phase['flashinfer_page_conversion_calls'] = phase.get('flashinfer_page_conversion_calls', 0) + 1
        classes = phase.setdefault('flashinfer_cache_classes', {})
        classes[cache_kind] = classes.get(cache_kind, 0) + 1
        key = f'{q}_{v["topk"]}_{ps}'
        shape = phase.setdefault('flashinfer_shapes', {}).setdefault(key,
            dict(queries=q, topk=v['topk'], page=ps, calls=0, shadow_calls=0))
        shape['calls'] += 1
        if not shadow:
            return None
        reference_out = torch.empty_like(out)
        reference_lse = torch.empty_like(lse)
        reference_binary = _sm120_mla_tensorcore_matched_kernel[(q, triton.cdiv(v['H'], 32))](
            v['Q_ptr'], v['cache_fp8_ptr'], v['cache_uint8_ptr'], v['cache_bf16_ptr'], v['indices_ptr'], v['topk_len_ptr'],
            v['cache_fp8_ptr'], v['cache_uint8_ptr'], v['cache_bf16_ptr'], v['indices_ptr'], v['topk_len_ptr'], v['Q_ptr'], reference_out, reference_lse,
            SCALE=v['sm_scale'], HEADS=v['H'], SQB=v['stride_qb'], SQH=v['stride_qh'], SI1=v['stride_ib'], SI2=v['stride_ib'],
            PBS1=ps, PAGE1=pb, PBS2=ps, PAGE2=pb, TOP1=v['topk'], TOP2=0,
            HAS_L1=v['has_topk_len'], HAS_L2=False, HAS_EXTRA=False, HAS_SINK=False,
            HM=32, TN=32, num_warps=8, num_stages=1)
        reference_ptx = hashlib.sha256(reference_binary.asm['ptx'].encode()).hexdigest()
        # local: PTX digest is Triton-version specific; recorded, not enforced.
        phase['reference_ptx_known'] = reference_ptx in self.reference_ptx
        checks = phase.setdefault('flashinfer_checks', dict(calls=0, tensors=0, bytes=0,
            all_bytes_equal=True, min_cosine=1., max_abs=0., reference_ptx_sha256=[]))
        if reference_ptx not in checks['reference_ptx_sha256']:
            checks['reference_ptx_sha256'].append(reference_ptx)
        assert torch.isfinite(out).all().item() and torch.isfinite(reference_out).all().item()
        for actual, reference in [(out, reference_out), (lse, reference_lse)]:
            assert not torch.isnan(actual).any().item() and not torch.isnan(reference).any().item()
            fa, fb = torch.isfinite(actual), torch.isfinite(reference)
            assert torch.equal(fa, fb) and torch.equal(actual[~fa], reference[~fb])
            equal = torch.equal(actual.view(torch.uint8), reference.view(torch.uint8))
            cosine, maximum = 1., 0.
            if not equal:
                x = torch.where(fa, actual, 0.).double().reshape(-1)
                y = torch.where(fb, reference, 0.).double().reshape(-1)
                xx, yy, dot = torch.dot(x, x).item(), torch.dot(y, y).item(), torch.dot(x, y).item()
                cosine = 1. if xx == yy == 0 else 0. if xx == 0 or yy == 0 else max(-1., min(1., dot / math.sqrt(xx) / math.sqrt(yy)))
                maximum = float((x - y).abs().max().item())
                del x, y
            assert math.isfinite(cosine) and cosine >= .97, ('FI shadow cosine', key, cosine)
            checks['tensors'] += 1
            checks['bytes'] += actual.numel() * actual.element_size()
            checks['all_bytes_equal'] &= equal
            checks['min_cosine'] = min(checks['min_cosine'], cosine)
            checks['max_abs'] = max(checks['max_abs'], maximum)
        checks['calls'] += 1
        shape['shadow_calls'] += 1
        return reference_binary
