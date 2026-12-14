from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import deepseek_v4_backend as backend
from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
from sglang.srt.mem_cache.kv_loc_plan import IdSpace, IdSpaceKind, KVLocPlan
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.speculative.dspark_components import dspark_kv_inject
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("rows", [[5, 3], [2, 1]])
def test_prefill_k_snapshot_survives_shared_table_update(ratio, rows):
    table = torch.arange(3 * 16).view(3, 16) * 8
    requests = torch.tensor([2, 0])
    lengths = [7, 5]
    expected = torch.cat(
        [table[r, :s:ratio][: s // ratio] // ratio for r, s in zip(requests, lengths)]
    )
    snapshot = scoring.snapshot_prefill_k_slots(lengths, requests, ratio, table)
    torch.testing.assert_close(snapshot, expected)
    table.fill_(99999)
    positions = torch.cat([torch.arange(s - n, s) for s, n in zip(lengths, rows)])
    inputs = SimpleNamespace(
        compress_ratio=ratio,
        positions=positions,
        seq_lens_cpu=lengths,
        rows_per_request=rows,
        rows_per_request_device=torch.tensor(rows),
        req_pool_indices=requests,
        k_slots=snapshot,
        indexer=None,
        x=None,
        q_lora=None,
        freqs_cis=None,
    )
    q = torch.zeros((sum(rows), 1, 1))
    with patch.object(scoring, "_index_q_and_weights", return_value=(q, q, q)):
        data = scoring.get_deep_gemm_prefill_data(inputs, None)
    assert data.k_slots is snapshot
    torch.testing.assert_close(data.compress_lens, ((positions + 1) // ratio).int())
    torch.testing.assert_close(
        data.request_starts,
        torch.tensor(
            [0] * rows[0] + [lengths[0] // ratio] * rows[1], dtype=torch.int32
        ),
    )
    inputs.k_slots = snapshot[:-1]
    with pytest.raises(RuntimeError, match="snapshot does not match"):
        scoring.get_deep_gemm_prefill_data(inputs, None)


def make_backend():
    table = torch.arange(2 * 16).view(2, 16) * 8
    core = SimpleNamespace(swa_out_cache_loc=torch.arange(8))
    full = backend.DSV4Metadata(core_attn_metadata=core, indexer_metadata=None)
    tail = backend.DSV4Metadata(core_attn_metadata=core, indexer_metadata=None)
    obj = backend.DeepseekV4AttnBackend.__new__(backend.DeepseekV4AttnBackend)
    obj.forward_metadata = full
    obj.tail_forward_metadata = tail
    obj.token_to_kv_pool = SimpleNamespace(request_window=None)
    obj.model_runner = SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.DSPARK)
    obj.low_ratios = (1, 2)
    obj.present_ratios = (1, 2, 128)
    obj.hisparse_coordinator = None
    obj.full_topk_indexer = SimpleNamespace(use_deep_gemm_prefill=True)
    obj.prefill_candidates = SimpleNamespace(use_deep_gemm_prefill=True)
    obj.req_to_token = table
    obj._use_sparse_prefill = Mock(return_value=False)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        out_cache_loc=torch.arange(8),
        req_pool_indices=torch.tensor([0, 1]),
        seq_lens_cpu=torch.tensor([7, 5]),
    )
    return obj, batch


@pytest.mark.parametrize("eligible", [True, False])
def test_cp_snapshot_shares_k_addresses_not_query_layout(eligible):
    obj, batch = make_backend()
    obj.full_topk_indexer.use_deep_gemm_prefill = eligible
    parallel = SimpleNamespace(attn_dcp_size=1, pp_size=1)
    with envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.override(True), patch.object(
        backend, "_is_cuda", True
    ), patch.object(backend, "is_cp_active", return_value=True), patch.object(
        backend, "get_parallel", return_value=parallel
    ), patch(
        "sglang.srt.model_executor.cuda_graph_config.check_cuda_graph_backend",
        return_value=True,
    ), patch.object(
        backend, "is_unified_kv_triton", return_value=False
    ):
        obj.prepare_prefill_shared_read_snapshot(batch, num_qo_tokens=8)
    assert obj.forward_metadata.prefill_shared_reads_snapshotted == eligible
    assert obj.tail_forward_metadata.prefill_shared_reads_snapshotted == eligible
    if eligible:
        assert set(obj.forward_metadata.prefill_index_k_slots) == {1, 2}
        assert (
            obj.tail_forward_metadata.prefill_index_k_slots
            is obj.forward_metadata.prefill_index_k_slots
        )
        assert (
            obj.shared_read_ends(ForwardMode.EXTEND)
            is backend.SharedReadEnds.PRE_REPLAY
        )
    else:
        assert obj.forward_metadata.prefill_index_k_slots == {}


@pytest.mark.parametrize(
    "reason",
    [
        "window",
        "c4",
        "dcp",
        "unified",
        "swa_missing",
        "hisparse",
        "graph",
        "unknown_candidate",
    ],
)
def test_cp_unsupported_paths_keep_coarse_war(reason):
    obj, batch = make_backend()
    parallel = SimpleNamespace(attn_dcp_size=1, pp_size=1)
    if reason == "window":
        obj.token_to_kv_pool.request_window = object()
    elif reason == "c4":
        obj.present_ratios = (1, 4)
    elif reason == "dcp":
        parallel.attn_dcp_size = 2
    elif reason == "swa_missing":
        obj.forward_metadata.core_attn_metadata.swa_out_cache_loc = None
    elif reason == "hisparse":
        obj.hisparse_coordinator = object()
    elif reason == "unknown_candidate":
        obj.prefill_candidates = SimpleNamespace()
    with envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.override(True), patch.object(
        backend, "_is_cuda", True
    ), patch.object(backend, "is_cp_active", return_value=True), patch.object(
        backend, "get_parallel", return_value=parallel
    ), patch(
        "sglang.srt.model_executor.cuda_graph_config.check_cuda_graph_backend",
        return_value=reason != "graph",
    ), patch.object(
        backend, "is_unified_kv_triton", return_value=reason == "unified"
    ):
        obj.prepare_prefill_shared_read_snapshot(batch, num_qo_tokens=8)
    assert not obj.forward_metadata.prefill_shared_reads_snapshotted


def test_dspark_plan_stages_swa_once_and_injection_never_rereads_mapping():
    table = torch.arange(32) * 3
    translate = Mock(side_effect=lambda ids: table[ids])
    full = IdSpace(key="full")
    swa = IdSpace(key="swa", write=translate)
    reader = SimpleNamespace(
        space=lambda kind: swa if kind is IdSpaceKind.SLIDING_WINDOW else full
    )
    plan = KVLocPlan(
        source=reader,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([4]),
        seq_lens_cpu=torch.tensor([4]),
        write_virtual=torch.tensor([3, 4, 5, 6]),
    )
    pool = SimpleNamespace(
        set_swa_key_buffer_radix_fused_norm_rope=Mock(),
        translate_loc_from_full_to_swa=Mock(side_effect=AssertionError("late read")),
    )
    draft = SimpleNamespace(write_target_hidden_kv=Mock())
    injector = dspark_kv_inject.TargetHiddenKvInjector(
        draft_model=draft,
        draft_model_runner=SimpleNamespace(
            token_to_kv_pool=pool, kv_index_translator=reader
        ),
        model_runner=SimpleNamespace(device="cpu"),
        device="cpu",
        verify_num_draft_tokens=8,
        block_pos_offsets=torch.arange(8),
    )
    with patch.object(dspark_kv_inject, "is_unified_kv_triton", return_value=False):
        assert injector.stage_prefill_shared_reads(SimpleNamespace(kv_loc_plan=plan))
        staged = injector.prefill_swa_ids_for(plan)
        expected = staged.clone()
        table.fill_(99999)
        assert injector.prefill_swa_ids_for(plan) is staged
        selected = torch.tensor([1, 3])
        injector.inject_target_hidden(
            target_hidden=torch.zeros((2, 4)),
            cache_loc=torch.tensor([4, 6]),
            positions=torch.tensor([1, 3]),
            precomputed_swa_loc=staged[selected],
        )
    assert translate.call_count == 1
    torch.testing.assert_close(
        draft.write_target_hidden_kv.call_args.kwargs["swa_loc"],
        expected[selected].int(),
    )
    pool.translate_loc_from_full_to_swa.assert_not_called()
    with patch.object(dspark_kv_inject, "is_unified_kv_triton", return_value=False):
        assert not injector.stage_prefill_shared_reads(
            SimpleNamespace(kv_loc_plan=None)
        )


@pytest.mark.parametrize("use_tail", [False, True])
def test_snapshot_missing_swa_write_loc_does_not_fallback_to_shared_table(use_tail):
    obj, batch = make_backend()
    if use_tail:
        obj.forward_metadata = obj.tail_forward_metadata
    obj.forward_metadata.prefill_shared_reads_snapshotted = True
    obj.forward_metadata.core_attn_metadata.swa_out_cache_loc = None
    with pytest.raises(RuntimeError, match="missing its SWA write addresses"):
        obj.get_swa_out_cache_loc(batch)


@pytest.mark.parametrize("use_tail", [False, True])
def test_snapshot_missing_index_k_does_not_fallback_to_shared_table(use_tail):
    obj, batch = make_backend()
    if use_tail:
        obj.forward_metadata = obj.tail_forward_metadata
    obj.forward_metadata.prefill_shared_reads_snapshotted = True
    layer = SimpleNamespace(compress_ratio=1)
    with pytest.raises(RuntimeError, match="missing its index-K addresses"):
        obj._make_low_ratio_prefill_indexer_inputs(
            layer, torch.zeros((8, 4)), None, None, None, batch, [5, 3]
        )


def test_ineligible_snapshot_resets_full_and_tail_state():
    obj, batch = make_backend()
    old_slots = {1: torch.arange(12)}
    for metadata in (obj.forward_metadata, obj.tail_forward_metadata):
        metadata.prefill_shared_reads_snapshotted = True
        metadata.prefill_index_k_slots = old_slots
    with envs.SGLANG_ENABLE_PREFILL_WAR_READ_DONE.override(False):
        obj.prepare_prefill_shared_read_snapshot(batch, num_qo_tokens=8)
    for metadata in (obj.forward_metadata, obj.tail_forward_metadata):
        assert not metadata.prefill_shared_reads_snapshotted
        assert metadata.prefill_index_k_slots == {}
    assert 1 in old_slots


@pytest.mark.parametrize("refresh", [False, True])
def test_metadata_reuse_resets_batch_owned_k_snapshot(refresh):
    old_slots = {1: torch.arange(12)}
    metadata = backend.DSV4Metadata(core_attn_metadata=Mock(), indexer_metadata=None)
    other = backend.DSV4Metadata(core_attn_metadata=Mock(), indexer_metadata=None)
    metadata.prefill_shared_reads_snapshotted = True
    metadata.prefill_index_k_slots = old_slots
    if refresh:
        metadata.refresh_for_breakable_cuda_graph_replay_(other)
    else:
        metadata.copy_(other)
    assert not metadata.prefill_shared_reads_snapshotted
    assert metadata.prefill_index_k_slots == {}
    assert 1 in old_slots
