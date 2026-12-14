"""SM12x V41 reader parity over real footer-scale cache writes.

Keep this separate from the byte-exact writer suite: it requires FlashInfer's
SM120 sparse-MLA implementation, including its direct BF16 prefill path.
"""

import math
import unittest

import torch

from sglang.kernels.ops.attention.dsv4.attn import fused_store_cache
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.attention.dsv4.torch_quant import dequantize_k_cache_v41
from sglang.kernels.ops.attention.flash_mla_sm120 import (
    flash_mla_with_kvcache_sm120,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.deepseek_v4.dsv41_kv_quant_reference import (
    dequantize_k_cache_v41_fp4,
)
from sglang.test.test_utils import CustomTestCase

# This runner is a 5090 (SM120), unlike the H100/B200 kernel runners.
register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_IS_SM12X = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() in ((12, 0), (12, 1))
)
_DIM = 512
_HEADS = 16
_TOPK = 128
_SCALE = _DIM**-0.5


def _cache(layout, page_size, generator):
    num_pages = 3
    values = torch.randn(
        num_pages * page_size,
        _DIM,
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    # Exercise per-group scale addressing, not just a uniform unit scale.
    group_scales = torch.exp2(
        torch.arange(_DIM, device="cuda").div(32, rounding_mode="floor") % 4 - 2
    )
    values = (values * group_scales + 0.25).to(torch.bfloat16)
    raw = torch.zeros(
        num_pages, layout.page_bytes(page_size), dtype=torch.uint8, device="cuda"
    )
    fused_store_cache(
        values,
        raw,
        torch.arange(values.shape[0], dtype=torch.int32, device="cuda"),
        page_size=page_size,
        type="flashmla",
        layout=layout,
    )
    # The last dimension advertises the ABI, not an interleaved per-token row:
    # within each page all payload bytes precede all scale bytes.
    bpt = layout.bytes_per_token
    view = raw.as_strided(
        (num_pages, page_size, 1, bpt), (raw.stride(0), bpt, bpt, 1)
    ).view(torch.float8_e4m3fn)
    dequantize = (
        dequantize_k_cache_v41_fp4
        if layout is KVLayout.V41_FP4
        else dequantize_k_cache_v41
    )
    return raw, view, dequantize(raw, page_size).reshape(-1, _DIM)


def _indices(num_tokens, page_size, generator):
    indices = torch.randint(
        0,
        3 * page_size,
        (num_tokens, 1, _TOPK),
        dtype=torch.int32,
        device="cuda",
        generator=generator,
    )
    # Explicitly cross both page boundaries and leave holes inside live rows.
    indices[:, 0, :4] = torch.tensor(
        [page_size - 1, page_size, 2 * page_size - 1, 2 * page_size],
        dtype=torch.int32,
        device="cuda",
    )
    indices[:, :, 7::11] = -1
    lengths = (
        torch.tensor([0, 17, 95, _TOPK], dtype=torch.int32, device="cuda")
        .repeat((num_tokens + 3) // 4)[:num_tokens]
        .contiguous()
    )
    return indices, lengths


def _inputs(num_tokens, extra_layout, extra_page_size, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    raw, cache, rows = _cache(KVLayout.V41, 256, generator)
    indices, lengths = _indices(num_tokens, 256, generator)
    q = torch.randn(
        num_tokens,
        1,
        _HEADS,
        _DIM,
        generator=generator,
        device="cuda",
        dtype=torch.bfloat16,
    )
    # Sink mass is comparable to the KV partition function, so omitting it
    # cannot accidentally pass as it might with a tiny sink and 128 keys.
    sink = torch.linspace(
        math.log(_TOPK) - 2,
        math.log(_TOPK) + 2,
        _HEADS,
        device="cuda",
        dtype=torch.float32,
    )
    kwargs = dict(
        q=q,
        k_cache=cache,
        indices=indices,
        topk_length=lengths,
        attn_sink=sink,
        head_dim_v=_DIM,
        softmax_scale=_SCALE,
    )
    raw_caches = [raw]
    all_rows = [rows]
    if extra_layout is not None:
        extra_raw, extra_cache, extra_rows = _cache(
            extra_layout, extra_page_size, generator
        )
        extra_indices, extra_lengths = _indices(num_tokens, extra_page_size, generator)
        # Main and extra lengths must not be confused with one another. Keep
        # row zero empty in both so a fully masked query is also exercised.
        extra_lengths[1::4] = 63
        kwargs.update(
            extra_k_cache=extra_cache,
            extra_indices_in_kvcache=extra_indices,
            extra_topk_length=extra_lengths,
        )
        raw_caches.append(extra_raw)
        all_rows.append(extra_rows)
    return kwargs, raw_caches, all_rows


def _reference(kwargs, all_rows):
    gathered, masks = [], []
    for rows, index_key, length_key in zip(
        all_rows,
        ("indices", "extra_indices_in_kvcache"),
        ("topk_length", "extra_topk_length"),
    ):
        indices = kwargs[index_key][:, 0]
        valid = (indices >= 0) & (
            torch.arange(indices.shape[-1], device="cuda") < kwargs[length_key][:, None]
        )
        gathered.append(rows[indices.clamp_min(0).long()].float())
        masks.append(valid)
    kv = torch.cat(gathered, dim=1)
    valid = torch.cat(masks, dim=1)
    scores = torch.einsum("bhd,bkd->bhk", kwargs["q"][:, 0].float(), kv) * _SCALE
    scores.masked_fill_(~valid[:, None], -torch.inf)
    # Append a zero-valued sink to compute its denominator contribution with
    # ordinary torch softmax, including the all-KV-masked case.
    sink = kwargs["attn_sink"][None, :, None].expand(scores.shape[0], -1, -1)
    weights = torch.softmax(torch.cat((scores, sink), dim=-1), dim=-1)[..., :-1]
    return torch.einsum("bhk,bkd->bhd", weights, kv).unsqueeze(1)


@unittest.skipUnless(_IS_SM12X, "FlashInfer V41 sparse MLA requires SM120/SM121")
class TestV41FlashMLASM120(CustomTestCase):
    def assert_output(self, result, reference, precision="bf16"):
        out, lse = result
        self.assertIsNone(lse)
        self.assertEqual(out.shape, reference.shape)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out).all().item())
        error = torch.linalg.vector_norm(out.float() - reference)
        scale = torch.linalg.vector_norm(reference).clamp_min(1e-12)
        # These compare to the *stored/dequantized* keys/values, not the
        # pre-quantized inputs. BF16 Q/P rounding is ~0.2-0.3% in upstream
        # #45851; the opt-in MXFP8 route is ~3.2-3.9%. Leave bounded headroom
        # for reduction order without hiding a cache-format/scale error.
        self.assertLess((error / scale).item(), 0.01 if precision == "bf16" else 0.08)
        if precision == "bf16":
            torch.testing.assert_close(out.float(), reference, rtol=0.02, atol=0.005)
        else:
            # MXFP8 Q/P errors are relative to a head's output magnitude,
            # not to individual elements that can cancel to nearly zero.
            head_error = torch.linalg.vector_norm(out.float() - reference, dim=-1)
            head_scale = torch.linalg.vector_norm(reference, dim=-1).clamp_min(1e-12)
            self.assertLess((head_error / head_scale).max().item(), 0.08)
        self.assertEqual(torch.count_nonzero(out[0]).item(), 0)

    def test_decode_and_prefill_dequantized_parity(self):
        """V41 must bypass V4 repacking; formats/precision must not share stale plans."""
        # Start with default, then demand BF16 accuracy on the same metadata:
        # a wrapper keyed only by format/device would retain MXFP8 precision.
        cases = [
            (4, KVLayout.V41_FP4, 128, "default"),
            (4, None, 0, "bf16"),
            (4, KVLayout.V41_FP4, 128, "bf16"),
            (4, KVLayout.V41, 256, "bf16"),
            (4, KVLayout.V41_FP4, 256, "bf16"),
            (65, None, 0, "bf16"),
            (65, KVLayout.V41_FP4, 128, "bf16"),
            (65, KVLayout.V41, 256, "bf16"),
        ]
        for num_tokens, extra_layout, extra_page_size, precision in cases:
            with self.subTest(
                tokens=num_tokens,
                extra=extra_layout,
                page=extra_page_size,
                precision=precision,
            ):
                kwargs, _, rows = _inputs(
                    num_tokens, extra_layout, extra_page_size, seed=41
                )
                reference = _reference(kwargs, rows)
                with envs.SGLANG_SM120_V41_PRECISION.override(precision):
                    self.assert_output(
                        flash_mla_with_kvcache_sm120(**kwargs), reference, precision
                    )

    def test_cuda_graph_reads_updated_queries_and_both_cache_formats(self):
        """Captured dispatch must read live KV/query tensors after format switches."""
        captures = []
        with envs.SGLANG_SM120_V41_PRECISION.override("bf16"):
            for extra_layout, extra_page_size in (
                (None, 0),
                (KVLayout.V41_FP4, 128),
                (KVLayout.V41, 256),
            ):
                kwargs, raw_caches, rows = _inputs(
                    4, extra_layout, extra_page_size, seed=53
                )
                reference = _reference(kwargs, rows)
                warmup = torch.cuda.Stream()
                warmup.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(warmup):
                    for _ in range(2):
                        result = flash_mla_with_kvcache_sm120(**kwargs)
                torch.cuda.current_stream().wait_stream(warmup)
                self.assert_output(result, reference)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = flash_mla_with_kvcache_sm120(**kwargs)
                captures.append(
                    (graph, result, kwargs, raw_caches, extra_layout, extra_page_size)
                )

            # Replay old captures after all three formats have used the shared
            # runtime resources. Keep storage addresses but replace their data.
            for graph, result, kwargs, raw_caches, layout, page_size in captures:
                with self.subTest(extra=layout):
                    updated, new_raw, new_rows = _inputs(4, layout, page_size, seed=79)
                    kwargs["q"].copy_(updated["q"])
                    for cache, replacement in zip(raw_caches, new_raw):
                        cache.copy_(replacement)
                    for key in ("indices", "extra_indices_in_kvcache"):
                        if key in kwargs:
                            kwargs[key].copy_(updated[key])
                    reference = _reference(kwargs, new_rows)
                    graph.replay()
                    self.assert_output(result, reference)


if __name__ == "__main__":
    unittest.main()
