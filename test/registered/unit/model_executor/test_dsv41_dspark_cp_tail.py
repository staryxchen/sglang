"""Regress the DSpark/CP8 compact-output boundary and its KV injection map.

CPU tests use the real CP gather with mocked transport, the real eager runner,
real logits pruning/capture and the real DSpark prefill/injector entry points.
The target transformer and the draft's final KV projection are deterministic
test doubles; these tests do not qualify full-model accuracy or PD transport.
"""

import contextlib
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention import deepseek_v4_backend as backend_module
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp import interleave as cp_interleave
from sglang.srt.layers.cp import utils as cp_utils
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    InterleaveCPStrategy,
)
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
    compute_position_torch,
)
from sglang.srt.model_executor.runner.eager_runner import EagerRunner
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)


def make_batch(lengths, prefixes=None, device="cpu"):
    prefixes = prefixes or [0] * len(lengths)
    total = sum(lengths)
    seqs = [p + n for p, n in zip(prefixes, lengths)]
    counts = [len(range(r, total, 8)) for r in range(8)]
    physical = (max(counts) + 7) // 8 * 8
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(lengths),
        input_ids=torch.arange(total, device=device),
        req_pool_indices=torch.arange(len(lengths), device=device),
        seq_lens=torch.tensor(seqs, device=device),
        out_cache_loc=torch.arange(total, device=device) * 13 + 101,
        seq_lens_sum=sum(seqs),
    )
    batch.positions = torch.cat(
        [torch.arange(p, p + n, device=device) for p, n in zip(prefixes, lengths)]
    )
    batch.seq_lens_cpu = torch.tensor(seqs)
    batch.extend_seq_lens_cpu = list(lengths)
    batch.extend_seq_lens = torch.tensor(lengths, device=device)
    batch.extend_logprob_start_lens_cpu = list(lengths)
    batch.capture_hidden_mode = CaptureHiddenMode.FULL
    batch.attn_cp_metadata = InterleaveContextParallelMetadata(
        total_seq_lens=total,
        bs=len(lengths),
        per_rank_actual_token=[physical] * 8,
        per_rank_logical_token=counts,
    )
    indices = []
    offset = 0
    for n in lengths:
        indices.extend(range(offset + max(0, n - 128), offset + n))
        offset += n
    return batch, torch.tensor(indices, dtype=torch.int64, device=device), prefixes


def payloads(batch):
    row = batch.input_ids.to(torch.float32)[:, None]
    hidden = row + torch.arange(4, device=row.device)[None, :] / 4
    return [hidden, hidden + 100000, hidden + 200000, hidden + 300000]


def local_payloads(batch, tail_indices, rank, compact):
    arrays = payloads(batch)
    if compact:
        indices = tail_indices[tail_indices % 8 == rank]
        rows = max(int((tail_indices % 8 == r).sum()) for r in range(8))
    else:
        indices = torch.arange(rank, len(batch.input_ids), 8, device=batch.input_ids.device)
        rows = batch.attn_cp_metadata.per_rank_actual_token[rank]
    result = []
    for array in arrays:
        padded = array.new_zeros((rows, array.shape[1]))
        padded[: len(indices)] = array[indices]
        result.append(padded)
    return result


def actual_logits(ids, hidden, lm_head, metadata, aux, **kwargs):
    if isinstance(metadata, ForwardBatch):
        metadata = LogitsMetadata.from_forward_batch(metadata)
    pre = kwargs.get("hidden_states_before_norm")
    pruned, pruned_pre, pruned_aux, samples, _, _ = LogitsProcessor._get_pruned_states(
        None, hidden, pre, aux, metadata
    )
    stored = LogitsProcessor._get_hidden_states_to_store(
        None, hidden, pre, aux, pruned, pruned_pre, pruned_aux, samples, metadata
    )
    return LogitsProcessorOutput(next_token_logits=pruned @ lm_head, hidden_states=stored)


def run_boundary(batch, tail_indices, rank, *, bounded=True, capture=True, packed=False,
                 transport=None, device="cpu"):
    """Run the actual eager CP boundary; only model compute/transport are replaced."""
    compact = bounded and capture
    p = SimpleNamespace(attn_cp_rank=rank, attn_cp_size=8, attn_cp_group=None)
    strategy = InterleaveCPStrategy(8)
    arrays = [local_payloads(batch, tail_indices, r, compact) for r in range(8)]
    lens = [min(n, 128) for n in batch.extend_seq_lens_cpu]
    with mock.patch.object(backend_module, "get_parallel", return_value=p):
        layout = DeepseekV4AttnBackend._late_layer_tail_cp_layout(
            None, batch, tail_indices, lens
        )
    tail = SimpleNamespace(cp_metadata=layout["cp_metadata"],
                           token_indices=layout["local_token_indices"],
                           global_token_indices=tail_indices,
                           extend_seq_lens_cpu=lens,
                           extend_seq_lens=torch.tensor(lens, device=device))
    mine = arrays[rank]
    aux = torch.cat(mine[2:], dim=-1) if packed else mine[2:]

    class Body:
        late_layer_start = 21 if bounded else None

        def __call__(self, ids, positions, fb, **kwargs):
            assert fb.attn_cp_metadata is batch.attn_cp_metadata
            return ((mine[0], mine[1]), aux) if capture else (mine[0], mine[1])

    head = torch.arange(28, dtype=torch.float32, device=device).reshape(4, 7) / 8
    seen = {}

    def logits(*args, **kwargs):
        seen.update(input_ids=args[0], metadata=args[3])
        return actual_logits(*args, **kwargs)

    model = SimpleNamespace(model=Body(), capture_aux_hidden_states=capture,
        pp_group=SimpleNamespace(is_last_rank=True), lm_head=head,
        get_input_embeddings=lambda: lambda ids: ids.to(torch.float32)[:, None],
        logits_processor=logits)
    runner = SimpleNamespace(model_runner=SimpleNamespace(model=model,
        attn_backend=SimpleNamespace(tail_forward_metadata=SimpleNamespace(late_layer_tail=tail))))
    call = [0]

    def gather(out, local):
        i = call[0]
        expected = [x[i] for x in arrays] if i < 2 or not packed else [torch.cat(x[2:], dim=-1) for x in arrays]
        torch.testing.assert_close(local, expected[rank], rtol=0, atol=0)
        if transport is None:
            out.copy_(torch.cat(expected))
        else:
            transport(out, local)
        call[0] += 1

    full_metadata = batch.attn_cp_metadata
    with contextlib.ExitStack() as stack:
        for module in (cp_base, cp_interleave, cp_utils):
            stack.enter_context(mock.patch.object(module, "get_parallel", return_value=p))
        stack.enter_context(mock.patch.object(cp_utils, "get_cp_strategy", return_value=strategy))
        stack.enter_context(mock.patch.object(cp_utils, "get_moe_a2a_backend", return_value=SimpleNamespace(is_none=lambda: True)))
        stack.enter_context(mock.patch.object(cp_interleave, "use_symmetric_memory", side_effect=lambda *a, **k: contextlib.nullcontext()))
        stack.enter_context(mock.patch.object(cp_interleave, "is_allocation_symmetric", return_value=False))
        stack.enter_context(mock.patch.object(cp_interleave, "attn_cp_all_gather_into_tensor", side_effect=gather))
        if device == "cpu":
            stack.enter_context(mock.patch("torch.cuda.current_stream", return_value=None))
        output = EagerRunner._execute_extend_cp(runner, batch, {})
    assert batch.attn_cp_metadata is full_metadata
    assert not hasattr(batch, "input_ids_global")
    selected = tail_indices if compact else torch.arange(len(batch.input_ids), device=device)
    expected_aux = torch.cat(payloads(batch)[2:], dim=-1)[selected]
    if capture:
        torch.testing.assert_close(output.hidden_states, expected_aux, rtol=0, atol=0)
    last = torch.cumsum(torch.tensor(batch.extend_seq_lens_cpu, device=device), 0) - 1
    torch.testing.assert_close(output.next_token_logits, payloads(batch)[0][last] @ head, rtol=0, atol=0)
    if compact:
        torch.testing.assert_close(output.hidden_states_token_indices, tail_indices)
        torch.testing.assert_close(seen["input_ids"], batch.input_ids[tail_indices])
        assert seen["metadata"].extend_seq_lens_cpu == lens
    else:
        assert output.hidden_states_token_indices is None
    return output


@contextlib.contextmanager
def cpu_request_window_backend(cp_size, rank):
    """Run real metadata publication/reindexing with CPU kernel substitutes."""
    obj = DeepseekV4AttnBackend.__new__(DeepseekV4AttnBackend)
    obj.page_size = 1
    obj.cuda_int32_kwargs = {"device": "cpu", "dtype": torch.int32}
    obj.index_topk = 512
    obj.present_ratios = (1, 2)
    obj.low_ratios = (1, 2)
    obj.has_c4 = False
    obj.has_c128 = False
    obj.encoder_replay = False
    obj.trtllm_attn = False
    obj.req_to_token = torch.zeros((8, 1024), dtype=torch.int32)
    obj.token_to_kv_pool = SimpleNamespace(
        request_window=SimpleNamespace(capacity=256, activate=mock.Mock()),
        translate_loc_from_full_to_swa=mock.Mock(
            side_effect=AssertionError("request-window writes must not translate")
        ),
    )
    seen = {}

    def expand(**kwargs):
        lengths = kwargs["extend_seq_lens_cpu"]
        seqs = kwargs["seq_lens_cpu"]
        seq = torch.cat([torch.arange(s - n + 1, s + 1, dtype=torch.int32)
                         for s, n in zip(seqs, lengths)])
        req = torch.repeat_interleave(kwargs["req_pool_indices"], torch.tensor(lengths))
        pad = kwargs["padded_num_tokens"] - kwargs["num_tokens"]
        return SimpleNamespace(
            seq_lens_casual=torch.nn.functional.pad(seq, (0, pad)),
            req_pool_indices_repeated=torch.cat([req, req[-1:].expand(pad)]),
        )

    def build_pages(**kwargs):
        seq = kwargs["seq_lens_casual"]
        rows = torch.arange(len(seq), dtype=torch.int32)
        return SimpleNamespace(seq_lens_casual=seq, positions_casual=seq - 1,
                               page_table=torch.stack([rows * 3, rows * 3 + 1], dim=1))

    original_reindex = backend_module.DSV4AttnMetadata.apply_cp_reindex

    def reindex(core, *args, **kwargs):
        seen["num_tokens"] = kwargs["num_tokens"]
        seen["local_index"] = kwargs["local_index"]
        seen["query"] = {
            name: value.clone()
            for name in core._CP_REINDEX_FIELDS + core._CP_REINDEX_OPTIONAL_FIELDS
            if (value := getattr(core, name, None)) is not None
        }
        seen["global"] = {
            name: (value, value.clone())
            for name in core._CP_GLOBAL_FIELDS
            if (value := getattr(core, name, None)) is not None
        }
        layout = core.request_window_layout
        seen["layout"] = layout
        seen["layout_tensors"] = {
            name: (value, value.clone()) for name in type(layout).__struct_fields__
            if isinstance(value := getattr(layout, name), torch.Tensor)
        }
        original_reindex(core, *args, **kwargs)

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(backend_module, "get_parallel",
            return_value=SimpleNamespace(attn_cp_size=cp_size, attn_cp_rank=rank)))
        stack.enter_context(mock.patch.object(backend_module, "is_cp_active", return_value=True))
        stack.enter_context(mock.patch.object(backend_module.ExpandPrefillCausally,
                                              "execute", side_effect=expand))
        stack.enter_context(mock.patch.object(backend_module.BuildPageTablePositions,
                                              "execute", side_effect=build_pages))
        stack.enter_context(mock.patch.object(backend_module, "_low_ratio_compression_metadata",
            side_effect=lambda ratio, seq, loc: (loc // ratio, (seq // ratio).clamp_min(1))))
        stack.enter_context(mock.patch.object(backend_module.DSV4AttnMetadata,
                                              "init_flashmla_related"))
        stack.enter_context(mock.patch.object(backend_module.DSV4AttnMetadata,
                                              "apply_cp_reindex", new=reindex))
        yield obj, seen


class TestDSparkCPTail(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def assert_request_window_cp_metadata(self, obj, metadata, batch, seen,
                                         *, cp_size, rank, global_rows, physical_rows):
        core = metadata.core_attn_metadata
        layout = core.request_window_layout
        self.assertIs(layout, seen["layout"])
        self.assertEqual(layout.write_loc.shape[0], global_rows)
        self.assertEqual(layout.req.shape[0], global_rows)
        self.assertEqual(layout.pos.shape[0], global_rows)
        self.assertEqual(layout.commit_mask.shape[0], global_rows)
        self.assertTrue(torch.all(layout.commit_rows < global_rows))
        self.assertEqual(seen["num_tokens"], global_rows)
        index = seen["local_index"]
        if index is None:
            index = slice(rank, None, cp_size)
        for name, before in seen["query"].items():
            with self.subTest(query_field=name):
                self.assertEqual(before.shape[0], physical_rows)
                torch.testing.assert_close(getattr(core, name), before[index], rtol=0, atol=0)
                if name == "swa_page_indices":
                    self.assertTrue(torch.all(before[global_rows:] == -1))
                elif name == "swa_topk_lengths":
                    self.assertTrue(torch.all(before[global_rows:] == 0))
        for name, (before, values) in seen["global"].items():
            with self.subTest(global_field=name):
                current = getattr(core, name)
                self.assertEqual(current.data_ptr(), before.data_ptr())
                self.assertEqual(current.shape[0], global_rows)
                self.assertEqual(before.shape[0], global_rows)
                torch.testing.assert_close(current, values, rtol=0, atol=0)
                torch.testing.assert_close(before, values, rtol=0, atol=0)
        torch.testing.assert_close(core.swa_out_cache_loc, layout.write_loc[:global_rows],
                                   rtol=0, atol=0)
        obj.forward_metadata = metadata
        self.assertIs(obj.get_swa_out_cache_loc(batch), core.swa_out_cache_loc)
        obj.token_to_kv_pool.request_window.activate.assert_called_once_with(layout)
        obj.token_to_kv_pool.translate_loc_from_full_to_swa.assert_not_called()
        for name, (before, values) in seen["layout_tensors"].items():
            with self.subTest(layout_field=name):
                self.assertIs(getattr(layout, name), before)
                torch.testing.assert_close(before, values, rtol=0, atol=0)

    def test_request_window_cp_prefill_keeps_12_global_writes_for_64_query_rows(self):
        for rank in range(8):
            with self.subTest(rank=rank):
                batch, _, _ = make_batch([12], [1000])
                full_cp_metadata = batch.attn_cp_metadata
                with cpu_request_window_backend(8, rank) as (obj, seen):
                    metadata = obj.init_forward_metadata_prefill(
                        max_seq_len=1012,
                        req_pool_indices=batch.req_pool_indices,
                        seq_lens=batch.seq_lens,
                        seq_lens_cpu=batch.seq_lens_cpu.tolist(),
                        out_cache_loc=batch.out_cache_loc,
                        num_tokens=12,
                        extend_seq_lens=batch.extend_seq_lens,
                        extend_seq_lens_cpu=batch.extend_seq_lens_cpu,
                        forward_batch=batch,
                    )
                    self.assert_request_window_cp_metadata(
                        obj, metadata, batch, seen, cp_size=8, rank=rank,
                        global_rows=12, physical_rows=64,
                    )
                self.assertIs(batch.attn_cp_metadata, full_cp_metadata)
                self.assertEqual(metadata.core_attn_metadata.seq_lens_casual.shape[0], 8)
                torch.testing.assert_close(metadata.core_attn_metadata.raw_out_loc,
                                           batch.out_cache_loc, rtol=0, atol=0)

    def test_request_window_ragged_cp_tail_keeps_global_writes_and_full_layout(self):
        for cp_size in (2, 4, 8):
            for lengths in ([129, 3], [7, 129, 257]):
                for rank in range(cp_size):
                    with self.subTest(cp_size=cp_size, lengths=lengths, rank=rank):
                        batch, indices, _ = make_batch(lengths, [1000 + i for i in range(len(lengths))])
                        full_cp_metadata = batch.attn_cp_metadata
                        counts = [int((indices % cp_size == r).sum()) for r in range(cp_size)]
                        physical_rows = max(counts) * cp_size
                        with cpu_request_window_backend(cp_size, rank) as (obj, seen):
                            metadata = obj._build_late_layer_tail_metadata(batch)
                            self.assert_request_window_cp_metadata(
                                obj, metadata, batch, seen, cp_size=cp_size, rank=rank,
                                global_rows=len(indices), physical_rows=physical_rows,
                            )
                        tail = metadata.late_layer_tail
                        self.assertIs(batch.attn_cp_metadata, full_cp_metadata)
                        self.assertIs(seen["local_index"], tail.cp_metadata.local_index)
                        self.assertEqual(tail.cp_metadata.per_rank_logical_token, counts)
                        self.assertEqual(tail.cp_metadata.per_rank_actual_token,
                                         [max(counts)] * cp_size)
                        self.assertEqual(tail.pad_rows, max(counts) - counts[rank])
                        self.assertEqual(metadata.core_attn_metadata.seq_lens_casual.shape[0], max(counts))
                        torch.testing.assert_close(tail.global_token_indices, indices)
                        torch.testing.assert_close(metadata.core_attn_metadata.raw_out_loc,
                                                   batch.out_cache_loc[indices], rtol=0, atol=0)
                        self.assertIs(tail.swa_out_cache_loc, metadata.core_attn_metadata.swa_out_cache_loc)
                        self.assertEqual(tail.swa_out_cache_loc.shape[0], len(indices))
                        selected = indices[indices % cp_size == rank]
                        torch.testing.assert_close(tail.token_indices, (selected - rank) // cp_size)
                        torch.testing.assert_close(tail.positions[:len(selected)], batch.positions[selected])
                        torch.testing.assert_close(tail.positions[len(selected):],
                                                   torch.zeros(tail.pad_rows, dtype=tail.positions.dtype))
                        torch.testing.assert_close(metadata.low_ratio_pos_i64, batch.positions[indices])
                        torch.testing.assert_close(metadata.low_ratio_req_indices,
                            torch.repeat_interleave(batch.req_pool_indices,
                                                    torch.tensor([min(n, 128) for n in lengths])))
                        if lengths == [129, 3] and cp_size == 8:
                            self.assertEqual(len(indices), 131)
                            self.assertEqual(physical_rows, 136)

    def test_cp_tail_layout_uses_cpu_lengths_without_device_readback(self):
        cases = ([0, 0], [0, 1], [1, 2, 3], [7, 129, 6167], [129, 3],
                 [8192, 3, 257], [128] * 8, [4096] * 8)
        for cp_size in (2, 4, 8):
            for lengths in cases:
                batch, indices, _ = make_batch(lengths)
                tail_lens = [min(n, 128) for n in lengths]
                global_rows = indices.tolist()
                by_rank = [[i for i, row in enumerate(global_rows) if row % cp_size == r]
                           for r in range(cp_size)]
                counts = [len(rows) for rows in by_rank]
                max_local = max(counts)
                expected_gather = [0] * len(global_rows)
                for r, rows in enumerate(by_rank):
                    for slot, row in enumerate(rows):
                        expected_gather[row] = r * max_local + slot
                for rank in range(cp_size):
                    with self.subTest(lengths=lengths, cp_size=cp_size, rank=rank):
                        p = SimpleNamespace(attn_cp_rank=rank, attn_cp_size=cp_size)
                        with mock.patch.object(backend_module, "get_parallel", return_value=p), \
                             mock.patch.object(torch, "bincount", side_effect=AssertionError("histogram readback")), \
                             mock.patch.object(torch.Tensor, "nonzero", side_effect=AssertionError("dynamic shape")), \
                             mock.patch.object(torch.Tensor, "tolist", side_effect=AssertionError("device readback")), \
                             mock.patch.object(torch.Tensor, "item", side_effect=AssertionError("device scalar")):
                            layout = DeepseekV4AttnBackend._late_layer_tail_cp_layout(
                                None, batch, indices, tail_lens
                            )
                        cp = layout["cp_metadata"]
                        self.assertEqual(cp.per_rank_logical_token, counts)
                        self.assertEqual(cp.per_rank_actual_token, [max_local] * cp_size)
                        self.assertEqual(cp.gather_index.tolist(), expected_gather)
                        selected = [global_rows[i] for i in by_rank[rank]]
                        self.assertEqual(layout["local_token_indices"].tolist(),
                                         [(row - rank) // cp_size for row in selected])
                        pad = max_local - counts[rank]
                        start = len(global_rows) + sum(max_local - c for c in counts[:rank])
                        self.assertEqual(cp.local_index.tolist(), by_rank[rank] + list(range(start, start + pad)))
                        expected_lens, offset = [], 0
                        for n, t in zip(lengths, tail_lens):
                            expected_lens.append(len([row for row in selected if offset <= row < offset + n]))
                            offset += n
                        self.assertEqual(layout["local_lens_cpu"], expected_lens)
                        expected_positions = torch.cat([batch.positions[selected], batch.positions.new_zeros(pad)])
                        torch.testing.assert_close(layout["local_positions"], expected_positions)

    def test_tail_lengths_upload_and_repeat_are_explicitly_async(self):
        from sglang.kernels.ops.attention import dsv4_attn_metadata_kernels as metadata_kernels

        batch, expected_indices, _ = make_batch([7, 129, 257])
        obj = DeepseekV4AttnBackend.__new__(DeepseekV4AttnBackend)
        obj.token_to_kv_pool = SimpleNamespace(request_window=None,
                                             translate_loc_from_full_to_swa=lambda loc: loc * 2)
        obj.init_forward_metadata_prefill = mock.Mock(side_effect=lambda **kwargs:
            backend_module.DSV4Metadata(core_attn_metadata=SimpleNamespace(), indexer_metadata=None))
        with mock.patch.object(backend_module, "get_parallel", return_value=SimpleNamespace(attn_cp_rank=5, attn_cp_size=8)), \
             mock.patch.object(backend_module, "is_cp_active", return_value=True), \
             mock.patch.object(metadata_kernels, "async_h2d", wraps=metadata_kernels.async_h2d) as length_upload, \
             mock.patch.object(backend_module, "async_h2d", wraps=backend_module.async_h2d) as backend_upload, \
             mock.patch.object(torch, "repeat_interleave", wraps=torch.repeat_interleave) as repeat:
            metadata = obj._build_late_layer_tail_metadata(batch)
        self.assertEqual(length_upload.call_args.kwargs["dtype"], torch.int64)
        self.assertEqual(length_upload.call_args.args[0], [[7, 129, 257], [7, 128, 128], [7, 129, 257]])
        self.assertEqual(backend_upload.call_args_list[0].args[0], [7, 128, 128])
        self.assertEqual(backend_upload.call_args_list[0].kwargs["dtype"], torch.int32)
        self.assertTrue(all("output_size" in call.kwargs for call in repeat.call_args_list))
        torch.testing.assert_close(metadata.late_layer_tail.global_token_indices, expected_indices)
        torch.testing.assert_close(metadata.low_ratio_req_indices,
                                  torch.tensor([0] * 7 + [1] * 128 + [2] * 128))

    def test_cp_moe_count_upload_is_async_and_cached(self):
        batch, _, _ = make_batch([129, 3])
        strategy = InterleaveCPStrategy(8)
        with mock.patch.object(cp_base, "get_parallel", return_value=SimpleNamespace(attn_cp_rank=5)), \
             mock.patch.object(cp_interleave, "async_h2d", wraps=cp_interleave.async_h2d) as upload:
            count = strategy.moe_num_token_non_padded(batch)
            self.assertIs(strategy.moe_num_token_non_padded(batch), count)
        upload.assert_called_once()
        self.assertEqual(upload.call_args.args[0], [batch.attn_cp_metadata.per_rank_logical_token[5]])
        self.assertEqual(count.shape, torch.Size([]))
        self.assertEqual(count.dtype, torch.int32)
        self.assertEqual(int(count), batch.attn_cp_metadata.per_rank_logical_token[5])

    def test_tail_layout_rejects_invalid_cpu_lengths(self):
        from sglang.kernels.ops.attention import dsv4_attn_metadata_kernels as metadata_kernels

        for lengths, seqs, tail in (([-1], [1], 128), ([1], [0], 128),
                                    ([1, 2], [1], 128), ([1], [1], -1)):
            with self.subTest(lengths=lengths, seqs=seqs, tail=tail), self.assertRaises(ValueError):
                metadata_kernels.late_layer_tail_layout(
                    extend_lens_cpu=lengths, seq_lens_cpu=seqs, tail_len=tail, device=torch.device("cpu")
                )
        batch, indices, _ = make_batch([129, 3])
        with mock.patch.object(backend_module, "get_parallel", return_value=SimpleNamespace(attn_cp_rank=5, attn_cp_size=8)):
            for lengths, rows in (([128], indices), ([130, 3], indices), ([128, -1], indices), ([128, 3], indices[:-1])):
                with self.subTest(lengths=lengths), self.assertRaises(ValueError):
                    DeepseekV4AttnBackend._late_layer_tail_cp_layout(None, batch, rows, lengths)

    def test_output_reuses_global_indices_without_layout_rebuild(self):
        from sglang.kernels.ops.attention import dsv4_attn_metadata_kernels as metadata_kernels
        from sglang.srt.model_executor.runner import dsv41_dspark_cp_output

        batch, indices, _ = make_batch([129, 3])
        original_cp_metadata = batch.attn_cp_metadata
        tail = backend_module.LateLayerTail(
            token_indices=torch.arange(17),
            positions=torch.zeros(17, dtype=torch.int64),
            extend_seq_lens=torch.tensor([128, 3], dtype=torch.int32),
            extend_seq_lens_cpu=[128, 3],
            swa_out_cache_loc=torch.zeros(17, dtype=torch.int64),
            cp_metadata=SimpleNamespace(total_seq_lens=131),
            global_token_indices=indices,
        )
        expected_input_ids = batch.input_ids.index_select(0, indices)
        with mock.patch.object(
            metadata_kernels, "late_layer_tail_layout", side_effect=AssertionError("layout rebuilt")
        ), mock.patch.object(
            torch, "tensor", side_effect=AssertionError("CPU tensor uploaded")
        ), mock.patch.object(
            torch.Tensor, "tolist", side_effect=AssertionError("device lengths read back")
        ), mock.patch.object(
            dsv41_dspark_cp_output.LogitsMetadata,
            "from_forward_batch",
            return_value=SimpleNamespace(),
        ):
            gather_batch, input_ids, logits_metadata, reused = (
                dsv41_dspark_cp_output.prepare_dspark_cp_tail_output(batch, tail)
            )
        self.assertIs(reused, indices)
        self.assertIs(logits_metadata.extend_seq_lens_cpu, tail.extend_seq_lens_cpu)
        self.assertIs(gather_batch.attn_cp_metadata, tail.cp_metadata)
        self.assertIs(batch.attn_cp_metadata, original_cp_metadata)
        torch.testing.assert_close(input_ids, expected_input_ids)

    def test_output_rejects_missing_or_invalid_global_indices(self):
        from sglang.srt.model_executor.runner import dsv41_dspark_cp_output

        batch, indices, _ = make_batch([129, 3])
        tail = SimpleNamespace(
            cp_metadata=SimpleNamespace(total_seq_lens=131),
            extend_seq_lens_cpu=[128, 3],
            global_token_indices=None,
        )
        with self.assertRaisesRegex(RuntimeError, "precomputed global tail indices"):
            dsv41_dspark_cp_output.prepare_dspark_cp_tail_output(batch, tail)
        for invalid in (indices.to(torch.int32), indices.unsqueeze(0)):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                tail.global_token_indices = invalid
                with self.assertRaisesRegex(RuntimeError, "invalid layout"):
                    dsv41_dspark_cp_output.prepare_dspark_cp_tail_output(batch, tail)
        tail.global_token_indices = indices[:-1]
        with self.assertRaisesRegex(RuntimeError, "tail length differs"):
            dsv41_dspark_cp_output.prepare_dspark_cp_tail_output(batch, tail)
        tail.global_token_indices = indices
        tail.extend_seq_lens_cpu = [128, 4]
        with self.assertRaisesRegex(RuntimeError, "tail lengths differ"):
            dsv41_dspark_cp_output.prepare_dspark_cp_tail_output(batch, tail)
        tail.extend_seq_lens_cpu = [128, 3]
        tail.cp_metadata.total_seq_lens = 130
        with self.assertRaisesRegex(RuntimeError, "tail length differs"):
            dsv41_dspark_cp_output.prepare_dspark_cp_tail_output(batch, tail)

    def test_original_customer_guard(self):
        batch, indices, _ = make_batch([6167])
        with mock.patch.object(cp_base, "get_parallel", return_value=SimpleNamespace(attn_cp_rank=5)):
            with self.assertRaisesRegex(RuntimeError, "rank=5, got=16, expected_at_least=771"):
                InterleaveCPStrategy(8).gather_hidden_states(torch.zeros(16, 4), batch)

    def test_boundary_lengths_and_rank_order(self):
        for lengths in ([8], [32], [64], [127], [128], [129], [136], [6167], [8193],
                        [32, 512], [7, 129, 6167], [64, 64], [8192, 3, 257]):
            for rank in range(8):
                with self.subTest(lengths=lengths, rank=rank):
                    batch, indices, _ = make_batch(lengths, [1000 + i for i in range(len(lengths))])
                    run_boundary(batch, indices, rank)

    def test_packed_aux_and_full_history_controls(self):
        for options in (dict(packed=True), dict(bounded=False), dict(capture=False)):
            for rank in range(8):
                with self.subTest(options=options, rank=rank):
                    batch, indices, _ = make_batch([6167, 31])
                    run_boundary(batch, indices, rank, **options)

    def test_worker_injects_the_original_tail_slots(self):
        batch, indices, prefixes = make_batch([31, 6167, 3], [0, 1024, 999])
        output = run_boundary(batch, indices, 5)
        original_hidden = output.hidden_states.clone()
        received = {}
        draft = SimpleNamespace(write_target_hidden_kv=lambda **kw: received.update(kw))
        model_runner = SimpleNamespace(device="cpu", prefill_attention_backend_str="torch_native")
        injector = TargetHiddenKvInjector(draft_model=draft,
            draft_model_runner=SimpleNamespace(token_to_kv_pool=SimpleNamespace(), kv_index_translator=None),
            model_runner=model_runner, device="cpu", verify_num_draft_tokens=8, block_pos_offsets=torch.arange(8))
        result = SimpleNamespace(logits_output=output, next_token_ids=torch.zeros(3, dtype=torch.int64),
            kv_loc_plan=SimpleNamespace(write_ids=lambda *a, **k: batch.out_cache_loc))
        worker = SimpleNamespace(_target_hidden_projection_enabled=False,
            _replay_draft_swa=lambda *a, **k: None,
            target_worker=SimpleNamespace(forward_batch_generation=lambda *a, **k: result),
            model_runner=model_runner, _tp_sync=SimpleNamespace(sync=lambda *a: None), _kv_injector=injector)
        schedule = SimpleNamespace(forward_mode=ForwardMode.EXTEND, seq_lens=batch.seq_lens,
            extend_lens=batch.extend_seq_lens_cpu, prefix_lens=prefixes,
            out_cache_loc=batch.out_cache_loc, req_pool_indices=batch.req_pool_indices)
        with mock.patch.object(dspark_worker_v2, "is_unified_kv_triton", return_value=False), \
             mock.patch.object(dspark_worker_v2, "is_pin_memory_available", return_value=False), \
             mock.patch.object(dspark_worker_v2, "compute_position", side_effect=lambda backend, p, n, total: compute_position_torch(p, n)), \
             mock.patch.object(dspark_worker_v2, "make_next_draft_input", return_value=None):
            dspark_worker_v2.DSparkWorkerV2._forward_prefill(worker, schedule, None)
        torch.testing.assert_close(received["target_hidden"], original_hidden, rtol=0, atol=0)
        torch.testing.assert_close(received["cache_loc"], batch.out_cache_loc[indices])
        torch.testing.assert_close(received["positions"], batch.positions[indices])
        self.assertEqual(received["target_hidden"].shape[0], 31 + 128 + 3)
        self.assertIsNone(output.hidden_states_token_indices)


if __name__ == "__main__":
    unittest.main()
