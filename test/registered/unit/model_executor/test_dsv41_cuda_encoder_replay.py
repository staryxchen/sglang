import ast
import importlib.util
import sys
from contextlib import nullcontext
from enum import IntEnum
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[4] / "python/sglang/srt"
spec = importlib.util.spec_from_file_location(
    "cuda_encoder_replay_under_test", ROOT / "model_executor/encoder_swa_replay.py"
)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


class Mode(IntEnum):
    NULL = 0
    LAST = 1
    FULL = 2


def load_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = [node for node in ast.walk(tree)
             if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in nodes} == set(names)
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec",
                 flags=__import__("__future__").annotations.compiler_flag), namespace)


def make_batch(prefixes=(0, 64, 256)):
    reqs = [NS(full_untruncated_fill_ids=list(range(1024))) for _ in prefixes]
    slots = list(range(1, 2 * len(reqs), 2))
    batch = NS(
        reqs=reqs,
        prefix_lens=list(prefixes),
        extend_lens=[16] * len(reqs),
        encoder_swa_reset=[True] * len(reqs),
        req_pool_indices=torch.tensor(slots, dtype=torch.int32),
        req_pool_indices_cpu=torch.tensor(slots),
        global_num_tokens=[999],
        global_num_tokens_for_logprob=[999],
        multimodal_inputs=[NS(offsets=[(120, 270)]) for _ in reqs],
        forward_mode=NS(is_extend_without_speculative=lambda: True),
        return_hidden_states_mode=Mode.NULL,
        spec_info=None,
    )
    runner = NS(
        device="cpu",
        is_draft_worker=False,
        token_to_kv_pool=NS(request_window=NS(reset=MagicMock()), page_size=256),
        req_to_token_pool=NS(req_to_token=torch.arange(8192).reshape(8, 1024)),
        model=NS(model=NS(engram_hasher=NS(max_ngram_size=4))),
        forward=MagicMock(),
    )
    return batch, runner


@pytest.fixture
def forward_info(monkeypatch):
    module = ModuleType("sglang.srt.model_executor.forward_batch_info")
    module.CaptureHiddenMode = Mode
    module.features = NS(return_hidden_states_mode="null", enable_return_hidden_states=False)
    module.get_exec = lambda: NS(features=module.features)
    load_functions(ROOT / "model_executor/forward_batch_info.py", {
        "get_server_return_hidden_states_mode", "get_required_capture_hidden_mode",
        "resolve_capture_hidden_mode",
    }, module.__dict__)
    constructed = []

    def init_new(batch, runner, **kwargs):
        positions = torch.cat(
            [torch.arange(start, end) for start, end in zip(batch.prefix_lens, batch.seq_lens_cpu)]
        )
        fb = NS(positions=positions, batch=batch, **kwargs)
        constructed.append(fb)
        return fb

    module.ForwardBatch = NS(init_new=init_new)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return constructed


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_replay_owns_cp_counts_image_offsets_and_slots(cp_size, forward_info):
    batch, runner = make_batch()
    batch.attn_cp_size = cp_size
    original_ids = [list(req.full_untruncated_fill_ids) for req in batch.reqs]
    original_mm = batch.multimodal_inputs
    replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    assert len(forward_info) == 1
    fb = forward_info[0]
    aux = fb.batch
    assert fb.encoder_swa_replay
    assert aux.prefix_lens == [0, 128]
    assert aux.extend_lens == [64, 128]
    assert aux.global_num_tokens == [192]
    assert aux.global_num_tokens_for_logprob == [2]
    assert aux.req_pool_indices.tolist() == [3, 5]
    assert aux.multimodal_inputs[0] is original_mm[1]
    assert aux.multimodal_inputs[1] is original_mm[2]
    assert aux.multimodal_inputs[1].offsets == [(120, 270)]
    assert aux.out_cache_loc.tolist() == (
        runner.req_to_token_pool.req_to_token[3, :64].tolist()
        + runner.req_to_token_pool.req_to_token[5, 128:256].tolist()
    )
    assert aux.engram_history.tolist() == [[0, 0, 0], [125, 126, 127]]
    assert batch.global_num_tokens == [999]
    assert batch.multimodal_inputs is original_mm
    assert [req.full_untruncated_fill_ids for req in batch.reqs] == original_ids
    assert runner.token_to_kv_pool.request_window.reset.call_args.args[0].tolist() == [1, 3, 5]


@pytest.mark.parametrize("prefix,expected", [(0, 0), (2, 2), (64, 64), (128, 128), (256, 128), (1024, 128)])
def test_replay_never_recomputes_more_than_128_old_tokens(prefix, expected, forward_info):
    batch, runner = make_batch((prefix,))
    replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    assert sum(fb.batch.extend_num_tokens for fb in forward_info) == expected


def test_continuing_chunk_does_not_reset_or_replay(forward_info):
    batch, runner = make_batch((256,))
    batch.encoder_swa_reset = [False]
    replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    assert not forward_info
    runner.token_to_kv_pool.request_window.reset.assert_not_called()


def test_odd_boundary_is_rejected_before_reset(forward_info):
    batch, runner = make_batch((255,))
    with pytest.raises(ValueError, match="even cached-prefix"):
        replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    runner.token_to_kv_pool.request_window.reset.assert_not_called()


def test_dspark_rebuild_writes_only_request_owned_restored_rows(forward_info):
    batch, runner = make_batch((256,))
    req = batch.reqs[0]
    req._flexkv_draft_swa_restore_start = 192
    req._flexkv_swa_evicted_seqlen = 256
    runner.forward.return_value = NS(logits_output=NS(hidden_states=torch.arange(256).reshape(128, 2)))
    inject = MagicMock()
    replay.run_encoder_swa_replay(NS(model_runner=runner), batch, replay_draft_swa=inject)
    assert forward_info[0].capture_hidden_mode == Mode.FULL
    assert inject.call_args.kwargs["token_indices"].tolist() == list(range(64, 128))
    assert inject.call_args.kwargs["positions"].tolist() == list(range(192, 256))
    assert req._flexkv_swa_evicted_seqlen == 0


def configure_consumers(monkeypatch, batch, runner, *, overlap=False, dspark=False,
                        disagg="null", serial=False):
    batch.extend_lens = [1024] * len(batch.reqs)
    batch.extend_num_tokens = sum(batch.extend_lens)
    batch.return_logprob = False
    batch.extend_logprob_start_lens = list(batch.extend_lens)
    runner.model.model.hc_pre_from_prev_sublayer = True
    runner.model.model.late_layer_start = 20
    runner.model.model.config = NS(compress_ratios=[0, 2, 1])
    runner.spec_algorithm = NS(is_dspark=lambda: dspark)
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_exec = lambda: NS(
        overlap=NS(enable_two_batch_overlap=overlap),
        features=NS(enable_return_routed_experts=False, enable_return_indexer_topk=False),
    )
    runtime.get_disagg = lambda: NS(disaggregation_mode=disagg)
    runtime.get_parallel = lambda: NS(
        pp_size=1, tp_size=8, attn_cp_size=8, moe_ep_size=8,
        attn_dp_size=1, cp_strategy="interleave",
    )
    runtime.max_prefill_buffer_tokens = lambda: 4096
    environ = ModuleType("sglang.srt.environ")
    environ.envs = NS(
        SGLANG_DSV41_CUDA_FOLD_ENCODER_SWA_REPLAY=NS(get=lambda: True),
        SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY=NS(get=lambda: serial),
        SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS=NS(get=lambda: 0),
    )
    padding = ModuleType("sglang.srt.layers.cp.padding")
    load_functions(ROOT / "layers/cp/padding.py", {
        "physical_rank_rows", "interleave_rank_lengths",
    }, padding.__dict__)
    monkeypatch.setitem(sys.modules, padding.__name__, padding)
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setitem(sys.modules, environ.__name__, environ)


def configure_serial_fold(monkeypatch, batch, runner, *, stager=None):
    configure_consumers(monkeypatch, batch, runner, serial=True)
    model = runner.model.model
    model._cake_megamoe_ready = True
    model._cake_max_tokens_per_rank = 4096
    model._cake_weight_stager = stager
    batch.multimodal_inputs = [None] * len(batch.reqs)
    batch.input_ids = torch.arange(batch.extend_num_tokens)
    batch.out_cache_loc = torch.arange(batch.extend_num_tokens) + 4096
    batch.prefill_input_ids_cpu = None
    model.engram_hasher = None


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_replay_keeps_authoritative_slot_metadata(fold, dtype, monkeypatch):
    from sglang.srt.mem_cache.allocator.cpu_owned_pages import CpuSlotMetadata

    batch, runner = make_batch((256, 0))
    configure_serial_fold(monkeypatch, batch, runner)
    metadata = CpuSlotMetadata()
    runner.device = "cuda"
    runner.req_to_token_pool._cpu_kv_slots = metadata
    host_rows = runner.req_to_token_pool.req_to_token.to(dtype=dtype)
    runner.req_to_token_pool.req_to_token = metadata.upload(host_rows, "cuda")
    original = batch.out_cache_loc.clone()
    batch.out_cache_loc = metadata.upload(original, "cuda")
    batch.input_ids = batch.input_ids.cuda()
    batch.req_pool_indices = batch.req_pool_indices.cuda()
    rows = [(0, 128, 256)]
    if fold:
        result, _ = replay._build_folded_extend(batch=batch, runner=runner, rows=rows)
        expected = torch.cat([torch.zeros(128, dtype=original.dtype), original])
    else:
        result = replay._build_replay_batch(batch=batch, runner=runner, rows=rows)
        expected = host_rows[1, 128:256].long()
    assert result.out_cache_loc.dtype == torch.int64
    torch.testing.assert_close(metadata.host(result.out_cache_loc), expected)
    torch.testing.assert_close(result.out_cache_loc.cpu(), expected)
    torch.testing.assert_close(metadata.host(batch.out_cache_loc), original)
    namespace = {"torch": torch}
    load_functions(ROOT / "model_executor/forward_batch_info.py", {"_pad_cache_locs", "_pad_tensor_to_size"}, namespace)
    cls = type("PaddingUnderTest", (), {name: namespace[name] for name in ("_pad_cache_locs", "_pad_tensor_to_size")})
    padded = cls()
    padded.out_cache_loc = result.out_cache_loc
    padded.origin_out_cache_loc = result.out_cache_loc
    n = expected.numel() + 7
    padded._pad_cache_locs(runner, n)
    expected_padded = torch.cat([expected, torch.zeros(7, dtype=expected.dtype)])
    torch.testing.assert_close(metadata.host(padded.out_cache_loc), expected_padded)
    torch.testing.assert_close(padded.origin_out_cache_loc.cpu(), expected_padded)
    same = padded.out_cache_loc
    padded._pad_cache_locs(runner, n)
    assert padded.out_cache_loc is same


@pytest.mark.parametrize("stager", [None, NS(parity=False), NS(parity=True)])
def test_serial_fold_without_tbo_keeps_sinks_floor_and_original_batch(
    stager, forward_info, monkeypatch,
):
    batch, runner = make_batch((256, 0))
    configure_serial_fold(monkeypatch, batch, runner, stager=stager)
    original_ids, original_slots = batch.input_ids.clone(), batch.out_cache_loc.clone()
    folded, floor = replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    assert folded.prefix_lens == [128, 0]
    assert folded.extend_lens == [1152, 1024]
    assert not folded.out_cache_loc[:128].any()
    torch.testing.assert_close(folded.out_cache_loc[128:], original_slots)
    torch.testing.assert_close(folded.input_ids[:128], torch.arange(128, 256))
    torch.testing.assert_close(folded.input_ids[128:], original_ids)
    assert floor.tolist() == [128] * 1152 + [0] * 1024
    assert batch.prefix_lens == [256, 0] and batch.extend_lens == [1024, 1024]
    torch.testing.assert_close(batch.out_cache_loc, original_slots)
    runner.forward.assert_not_called()
    assert not forward_info


@pytest.mark.parametrize("new_tokens,min_tokens,serial,accepted", [
    (128, 0, True, True), (612, 0, True, True), (895, 0, True, True),
    (895, 1024, True, False), (896, 1024, True, True),
    (612, 740, True, True), (612, 741, True, False),
    (127, 0, True, False), (895, 0, False, False), (896, 0, False, True),
])
def test_fold_minimum_counts_combined_rows_without_relaxing_tail_or_tbo(
    new_tokens, min_tokens, serial, accepted, forward_info, monkeypatch,
):
    batch, runner = make_batch((256,))
    if serial:
        configure_serial_fold(monkeypatch, batch, runner, stager=NS(parity=True))
    else:
        configure_consumers(monkeypatch, batch, runner, overlap=True)
        batch.input_ids = torch.arange(new_tokens)
        batch.out_cache_loc = torch.arange(new_tokens) + 4096
        runner.model.model.engram_hasher = None
    batch.extend_lens = [new_tokens]
    batch.extend_num_tokens = new_tokens
    batch.input_ids = torch.arange(new_tokens)
    batch.out_cache_loc = torch.arange(new_tokens) + 4096
    flags = sys.modules["sglang.srt.environ"].envs
    flags.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS.get = lambda: min_tokens
    result = replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    assert (result is not None) == accepted
    if accepted:
        folded, floor = result
        assert folded.extend_lens == [new_tokens + 128]
        assert not folded.out_cache_loc[:128].any()
        assert floor.tolist() == [128] * (new_tokens + 128)
        runner.forward.assert_not_called()
    else:
        runner.forward.assert_called_once()


@pytest.mark.parametrize("min_tokens", [-1, 1 << 63])
def test_serial_minimum_rejects_invalid_values(min_tokens, forward_info, monkeypatch):
    batch, runner = make_batch((256,))
    configure_serial_fold(monkeypatch, batch, runner)
    flags = sys.modules["sglang.srt.environ"].envs
    flags.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS.get = lambda: min_tokens
    with pytest.raises(ValueError, match="nonnegative int64"):
        replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    runner.forward.assert_not_called()


@pytest.mark.parametrize("mutation", [
    "master_off", "serial_off", "not_ready", "mm", "historical_mm",
    "capacity", "padded_buffer", "small", "short_tail", "full", "logprob",
    "canary", "routed", "indexer", "ratio",
])
def test_serial_fold_guard_falls_back_to_auxiliary(mutation, forward_info, monkeypatch):
    batch, runner = make_batch((256,))
    configure_serial_fold(monkeypatch, batch, runner, stager=NS(parity=True))
    model = runner.model.model
    runtime = sys.modules["sglang.srt.runtime_context"]
    envs = sys.modules["sglang.srt.environ"].envs
    if mutation == "master_off":
        envs.SGLANG_DSV41_CUDA_FOLD_ENCODER_SWA_REPLAY.get = lambda: False
    elif mutation == "serial_off":
        envs.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY.get = lambda: False
    elif mutation == "not_ready":
        model._cake_megamoe_ready = False
    elif mutation == "mm":
        batch.multimodal_inputs = [object()]
    elif mutation == "historical_mm":
        batch.reqs[0].multimodal_inputs = object()
    elif mutation == "capacity":
        model._cake_max_tokens_per_rank = 143
    elif mutation == "padded_buffer":
        batch.extend_lens = [1025]
        batch.extend_num_tokens = 1025
        runtime.max_prefill_buffer_tokens = lambda: 1153
    elif mutation == "small":
        batch.extend_lens = [895]
        batch.extend_num_tokens = 895
        envs.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS.get = lambda: 1024
    elif mutation == "short_tail":
        batch.extend_lens = [127]
        batch.extend_num_tokens = 1024
    elif mutation == "full":
        batch.return_hidden_states_mode = Mode.FULL
    elif mutation == "logprob":
        batch.return_logprob = True
        batch.extend_logprob_start_lens = [0]
    elif mutation == "canary":
        runner.canary_manager = object()
    elif mutation in ("routed", "indexer"):
        features = runtime.get_exec().features
        setattr(features, "enable_return_" + ("routed_experts" if mutation == "routed" else "indexer_topk"), True)
        runtime.get_exec = lambda: NS(overlap=NS(enable_two_batch_overlap=False), features=features)
    elif mutation == "ratio":
        model.config.compress_ratios = [0, 4]
    assert replay.run_encoder_swa_replay(NS(model_runner=runner), batch) is None
    runner.forward.assert_called_once()
    assert forward_info[0].encoder_swa_replay


@pytest.mark.parametrize("capture", [Mode.NULL, Mode.LAST, Mode.FULL])
def test_serial_fold_dspark_output_mapping(capture, forward_info, monkeypatch):
    batch, runner = make_batch((256,))
    configure_serial_fold(monkeypatch, batch, runner)
    runner.spec_algorithm = NS(is_dspark=lambda: True)
    batch.return_hidden_states_mode = capture
    folded, _ = replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    output = NS(hidden_states=torch.arange(1152).reshape(-1, 1), hidden_states_token_indices=None)
    replay.drop_folded_dspark_rows(
        output, extend_lens=batch.extend_lens, folded_extend_lens=folded.extend_lens,
    )
    assert output.hidden_states.flatten().tolist() == list(range(128, 1152))
    output.hidden_states = torch.zeros(128, 1)
    output.hidden_states_token_indices = torch.arange(128)
    replay.drop_folded_dspark_rows(
        output, extend_lens=batch.extend_lens, folded_extend_lens=folded.extend_lens,
        tail_lens=[128],
    )
    assert output.hidden_states_token_indices.tolist() == list(range(896, 1024))


@pytest.mark.parametrize("count,local,accepted", [
    (1024, 128, True), (32704, 4088, True), (32705, 4096, True),
    (32768, 4096, True), (32769, 4104, False),
])
def test_serial_fold_uses_cp_physical_capacity(count, local, accepted, monkeypatch):
    batch, runner = make_batch((256,))
    configure_serial_fold(monkeypatch, batch, runner)
    batch.extend_num_tokens = count - 128
    reason, rows = replay._serial_fold_admission(
        batch, runner.model.model, [(0, 128, 256)], buffer_rows=65536,
    )
    assert rows == local
    assert (reason == "serial_fold") == accepted


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("count", [0, 1, 7, 8, 9, 1023, 1024, 32705, 32769])
def test_shared_padding_plan_matches_runtime(count, cp_size, monkeypatch):
    batch, runner = make_batch((256,))
    configure_serial_fold(monkeypatch, batch, runner)
    padding = sys.modules["sglang.srt.layers.cp.padding"]
    load_functions(ROOT / "layers/cp/padding.py", {"pad_logical_token_to_physical"}, padding.__dict__)
    padding.get_cp_padding_align_size = lambda: cp_size
    logical = padding.interleave_rank_lengths(count, cp_size)
    metadata = NS(per_rank_actual_token=logical)
    padding.pad_logical_token_to_physical(metadata)
    expected = ((count + cp_size - 1) // cp_size + cp_size - 1) // cp_size * cp_size
    assert metadata.per_rank_actual_token == [expected] * cp_size
    assert sum(metadata.per_rank_logical_token) == count


@pytest.mark.parametrize("field", ["input_embeds", "replace_embeds", "replace_positions"])
def test_serial_replay_rejects_unreconstructable_embeddings_before_reset(
    field, forward_info, monkeypatch,
):
    batch, runner = make_batch((256,))
    configure_serial_fold(monkeypatch, batch, runner)
    setattr(batch, field, torch.zeros(1024, 2))
    with pytest.raises(ValueError, match="custom input embeddings"):
        replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    runner.token_to_kv_pool.request_window.reset.assert_not_called()
    runner.forward.assert_not_called()


def test_serial_fold_does_not_catch_forward_failure(forward_info, monkeypatch):
    batch, runner = make_batch((256,))
    configure_serial_fold(monkeypatch, batch, runner)
    runner.model.model._cake_megamoe_ready = False
    runner.forward.side_effect = RuntimeError("Cake ownership violation")
    with pytest.raises(RuntimeError, match="ownership"):
        replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    runner.forward.assert_called_once()


def test_serial_fold_retains_staged_draft_auxiliary(forward_info, monkeypatch):
    batch, runner = make_batch((256,))
    configure_serial_fold(monkeypatch, batch, runner)
    batch.extend_lens = [16]
    batch.reqs[0]._flexkv_draft_swa_restore_start = 192
    batch.reqs[0]._flexkv_swa_evicted_seqlen = 256
    runner.forward.return_value = NS(logits_output=NS(hidden_states=torch.zeros(128, 2)))
    inject = MagicMock()
    assert replay.run_encoder_swa_replay(
        NS(model_runner=runner), batch, replay_draft_swa=inject,
    ) is None
    inject.assert_called_once()
    assert forward_info[0].capture_hidden_mode == Mode.FULL


def test_serial_configuration_gate_and_conversion_fail_fast(monkeypatch):
    flags = NS(
        SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY=NS(get=lambda: True),
        SGLANG_DSV41_SM120_CAKE_MEGAMOE=NS(get=lambda: True),
        SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS=NS(get=lambda: 0),
    )
    cfg = NS(
        enable_encoder_swa_bounded_replay=True, enable_two_batch_overlap=False,
        nnodes=1, pp_size=1, tp_size=8, attn_cp_size=8, ep_size=8, dp_size=1, dcp_size=1,
        enable_prefill_cp=True, cp_strategy="interleave", moe_a2a_backend="none",
        cuda_graph_config=NS(prefill=NS(backend="disabled"), decode=NS(backend="disabled")),
    )
    check_features = MagicMock()
    namespace = {
        "envs": flags, "resolving_view": lambda _: cfg,
        "model_config_of": lambda _: NS(hf_config=NS(model_type="deepseek_v41")),
        "get_platform": lambda: NS(is_cuda=True, is_sm120=True),
        "attn_dp_enabled_of": lambda _: False, "Backend": NS(DISABLED="disabled"),
        "validate_deepseek_v41_features": check_features,
    }
    load_functions(ROOT / "arg_groups/deepseek_v4_hook.py", {"validate_deepseek_v41_serial_fold"}, namespace)
    validate = namespace["validate_deepseek_v41_serial_fold"]
    validate(cfg)
    check_features.assert_called_once_with(cfg)
    for min_tokens in (-1, 1 << 63):
        flags.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS.get = lambda: min_tokens
        with pytest.raises(ValueError, match="nonnegative int64"):
            validate(cfg)
    flags.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY_MIN_TOKENS.get = lambda: 0
    for field, value in (("enable_two_batch_overlap", True), ("enable_encoder_swa_bounded_replay", False),
                         ("tp_size", 4), ("cp_strategy", "zigzag"), ("moe_a2a_backend", "megamoe")):
        old = getattr(cfg, field)
        setattr(cfg, field, value)
        with pytest.raises(ValueError, match="Serial encoder SWA folding requires"):
            validate(cfg)
        setattr(cfg, field, old)
    flags.SGLANG_DSV41_SM120_CAKE_MEGAMOE.get = lambda: False
    with pytest.raises(ValueError, match="Cake MegaMoE"):
        validate(cfg)
    flags.SGLANG_DSV41_CUDA_SERIAL_FOLD_ENCODER_SWA_REPLAY.get = lambda: False
    validate(NS())
    runtime = ModuleType("sglang.srt.runtime_context")
    runtime.get_exec = lambda: NS(overlap=NS(enable_two_batch_overlap=True))
    runtime.get_parallel = lambda: NS()
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    namespace = {}
    load_functions(ROOT / "models/deepseek_v4_cake_megamoe.py", {"_check_topology"}, namespace)
    with pytest.raises(ValueError, match="TBO disabled"):
        namespace["_check_topology"]()


@pytest.mark.parametrize("server,request_mode,spec_mode,draft,override,expected", [
    ("full", Mode.NULL, None, False, None, Mode.FULL),
    ("last", Mode.NULL, None, False, None, Mode.LAST),
    ("null", Mode.FULL, None, False, None, Mode.FULL),
    ("null", Mode.NULL, Mode.FULL, False, None, Mode.FULL),
    ("full", Mode.FULL, None, True, None, Mode.NULL),
    ("full", Mode.FULL, Mode.FULL, True, None, Mode.FULL),
    ("full", Mode.FULL, Mode.FULL, False, Mode.NULL, Mode.NULL),
])
def test_resolved_capture_uses_request_server_spec_and_explicit_override(
    server, request_mode, spec_mode, draft, override, expected, forward_info,
):
    batch, runner = make_batch((256,))
    info = sys.modules["sglang.srt.model_executor.forward_batch_info"]
    info.features.return_hidden_states_mode = server
    batch.return_hidden_states_mode = request_mode
    batch.spec_info = NS(capture_hidden_mode=spec_mode)
    runner.is_draft_worker = draft
    assert info.resolve_capture_hidden_mode(batch, runner, override) == expected


@pytest.mark.parametrize("source,dspark,disagg,folded", [
    ("server", False, "null", False),
    ("request", False, "null", False),
    ("spec", False, "null", False),
    ("spec", True, "null", True),
    ("spec", True, "prefill", True),
    ("spec", True, "decode", False),
    ("last", False, "null", True),
    ("override", False, "null", True),
])
def test_replay_resolves_capture_none_before_fold(
    source, dspark, disagg, folded, forward_info, monkeypatch,
):
    batch, runner = make_batch((256,))
    configure_consumers(monkeypatch, batch, runner, overlap=True, dspark=dspark, disagg=disagg)
    info = sys.modules["sglang.srt.model_executor.forward_batch_info"]
    override = None
    if source in ("server", "override"):
        info.features.return_hidden_states_mode = "full"
    elif source == "request":
        batch.return_hidden_states_mode = Mode.FULL
    elif source == "spec":
        batch.spec_info = NS(capture_hidden_mode=Mode.FULL)
    elif source == "last":
        info.features.return_hidden_states_mode = "last"
    if source == "override":
        override = Mode.NULL
    sentinel = object()
    fold = MagicMock(return_value=sentinel)
    monkeypatch.setattr(replay, "_build_folded_extend", fold)
    result = replay.run_encoder_swa_replay(NS(model_runner=runner), batch,
                                          capture_hidden_mode=override)
    assert (result is sentinel) == folded
    assert fold.called == folded
    assert runner.forward.called == (not folded)
    if not folded:
        assert not forward_info[0].encoder_swa_replay_encoder_only
        assert forward_info[0].capture_hidden_mode == Mode.NULL


@pytest.mark.parametrize("starts,expected", [([1024, 1024], True), ([1024, 0], True),
                                           ([0, 1024], False), ([1023, 1024], False)])
def test_auxiliary_encoder_skip_uses_only_replayed_request_logprob_reader(
    starts, expected, forward_info, monkeypatch,
):
    batch, runner = make_batch((256, 0))
    configure_consumers(monkeypatch, batch, runner)
    batch.return_logprob = True
    batch.extend_logprob_start_lens = starts
    replay.run_encoder_swa_replay(NS(model_runner=runner), batch)
    fb = forward_info[0]
    assert fb.encoder_swa_replay_encoder_only == expected
    assert not fb.batch.return_logprob
    assert fb.capture_hidden_mode == Mode.NULL


@pytest.mark.parametrize("source_boundary", [False, True])
def test_encoder_only_runs_real_layer_chain_without_tail_reader_or_backend(source_boundary):
    reads = MagicMock(side_effect=AssertionError("encoder-only must not read decoder tail"))
    namespace = {
        "torch": torch, "nullcontext": nullcontext,
        "is_cp_active": lambda fb: False,
        "get_parallel": lambda: NS(attn_dp_size=1),
        "get_forward": lambda: NS(sp_active=False),
        "get_attn_backend": reads,
        "check_cuda_graph_backend": lambda *args: True,
        "Phase": NS(PREFILL="prefill"), "Backend": NS(TC_PIECEWISE="piecewise"),
        "_is_hip": False,
    }

    class State:
        def __init__(self, residual, pre=None):
            self.residual, self.pre = residual, pre

        def materialized(self, cfg):
            return self

    namespace["mhc"] = NS(HcState=State)
    load_functions(ROOT / "models/deepseek_v4.py", {"_forward_layers_hc_pre_from_prev"}, namespace)
    calls = []

    def layer_fn(index):
        def forward(**kwargs):
            calls.append(index)
            return kwargs["state"]
        return forward

    model = NS(pp_group=NS(world_size=1), engram_hasher=None, late_layer_start=20,
               start_layer=0, end_layer=40, tail_writes_source_kv=source_boundary,
               _can_prefetch_engram_rows=lambda fb: False, _check_late_layer_tail_readers=reads,
               layers=[NS(engram=None, hc_cfg=None, forward_hc_pre_from_prev=layer_fn(i))
                       for i in range(40)])
    fb = NS(encoder_swa_replay_encoder_only=True, encoder_swa_replay=True,
            forward_mode=NS(is_extend=lambda: True, is_extend_without_speculative=lambda: True))
    hidden = torch.zeros(4, 2, 3)
    ids = torch.arange(4)
    result = namespace["_forward_layers_hc_pre_from_prev"](
        model, ids, hidden, fb, ids, ids, False, [],
    )
    assert calls == list(range(20 + int(source_boundary)))
    assert result[0] is hidden and result[2] is None
    reads.assert_not_called()


@pytest.mark.parametrize("capture,dspark,logprob,start,rejected", [
    (Mode.FULL, False, False, 1024, True),
    (Mode.FULL, True, False, 1024, False),
    (Mode.LAST, False, True, 0, True),
    (Mode.LAST, True, True, 1023, True),
    (Mode.LAST, False, True, 1024, False),
])
def test_unadapted_whole_extend_readers_remain_explicitly_rejected(
    capture, dspark, logprob, start, rejected,
):
    namespace = {"CaptureHiddenMode": Mode}
    load_functions(ROOT / "models/deepseek_v4.py", {"_check_late_layer_tail_readers"}, namespace)
    model = NS(dspark_layers_to_capture=[20] if dspark else None)
    fb = NS(capture_hidden_mode=capture, return_logprob=logprob,
            extend_logprob_start_lens_cpu=[start], extend_seq_lens_cpu=[1024])
    if rejected:
        with pytest.raises(ValueError, match="decoder SWA bounded replay"):
            namespace["_check_late_layer_tail_readers"](model, fb)
    else:
        namespace["_check_late_layer_tail_readers"](model, fb)


def encoder_gate(cfg, platform):
    tree = ast.parse((ROOT / "arg_groups/deepseek_v4_hook.py").read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "validate_deepseek_v41_features")
    block = next(n for n in fn.body if isinstance(n, ast.If) and ast.unparse(n.test) == "cfg.enable_encoder_swa_bounded_replay")
    exec(compile(ast.Module(body=[block], type_ignores=[]), "encoder_gate", "exec"), {
        "cfg": cfg, "get_platform": lambda: platform,
        "is_gfx95_supported": lambda: False,
        "attn_dp_enabled_of": lambda args: False,
        "Backend": NS(DISABLED="disabled"),
        "envs": NS(SGLANG_RUST_SERVER=NS(get=lambda: False)),
    })


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_pro5000_interleave_cp_admission(cp_size):
    cfg = NS(
        enable_encoder_swa_bounded_replay=True, nnodes=1, pp_size=1,
        enable_prefill_cp=True, cp_strategy="interleave", attn_cp_size=cp_size,
        tp_size=cp_size, dp_size=1, dcp_size=1,
        cuda_graph_config=NS(prefill=NS(backend="disabled")),
        enable_two_batch_overlap=False, enable_unified_cache_external_linker=False,
        enable_unified_memory=False, disaggregation_mode="null", enable_mixed_chunk=False,
        enable_lora=False, enable_session_radix_cache=False,
        max_running_requests=4, chunked_prefill_size=256,
    )
    encoder_gate(cfg, NS(is_cuda=True, is_sm120=True, is_hip=False))
    with pytest.raises(ValueError, match="context parallelism"):
        encoder_gate(cfg, NS(is_cuda=True, is_sm120=False, is_hip=False))
    cfg.disaggregation_mode = "prefill"
    cfg.disaggregation_transfer_backend = "mooncake"
    cfg.disaggregation_enable_kv_checksum = False
    encoder_gate(cfg, NS(is_cuda=True, is_sm120=True, is_hip=False))
    cfg.disaggregation_enable_kv_checksum = True
    with pytest.raises(ValueError, match="this PD layout"):
        encoder_gate(cfg, NS(is_cuda=True, is_sm120=True, is_hip=False))
    cfg.disaggregation_enable_kv_checksum = False
    cfg.disaggregation_mode = "decode"
    with pytest.raises(ValueError, match="this PD layout"):
        encoder_gate(cfg, NS(is_cuda=True, is_sm120=True, is_hip=False))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("layout_name", ["V4", "V41", "V41_FP4"])
@pytest.mark.parametrize("next_length", [4, 12, 244, 257])
def test_request_window_replay_commits_data_and_scales_then_serves_next_chunk(
    device, layout_name, next_length
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    import msgspec

    layout_spec = importlib.util.spec_from_file_location(
        "replay_kv_layout", ROOT.parent / "kernels/ops/attention/dsv4/kv_layout.py"
    )
    layout_module = importlib.util.module_from_spec(layout_spec)
    layout_spec.loader.exec_module(layout_module)
    layout = getattr(layout_module.KVLayout, layout_name)
    namespace = {
        "__name__": __name__, "torch": torch, "msgspec": msgspec,
        "Optional": __import__("typing").Optional,
        "KVLayout": layout_module.KVLayout, "get_is_capture_mode": lambda: False,
    }
    tree = ast.parse((ROOT / "mem_cache/dsv41_request_window.py").read_text())
    names = {"WindowLayout", "RequestWindow", "window_layout", "_first_row_offsets", "copy_packed_tokens", "_capturing"}
    nodes = [node for node in tree.body if getattr(node, "name", None) in names]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "request_window", "exec"), namespace)
    page_size = 256

    def pool_factory(size, layers):
        pages = (size + page_size - 1) // page_size
        return NS(size=size, kv_layout=layout, kv_buffer=[
            torch.zeros((pages, layout.page_bytes(page_size)), dtype=torch.uint8, device=device)
            for _ in range(layers)
        ])

    window = namespace["RequestWindow"](
        pool_factory, num_slots=3, layers=1, page_size=page_size,
        capacity=256, workspace_rows=1024,
    )
    req = torch.tensor([1] * 128 + [2] * 128, device=device)
    pos = torch.arange(128, 256, device=device).repeat(2)
    replay_layout = namespace["window_layout"](
        req, pos, rebuild_history=True, num_groups=2,
    )
    window.reset(torch.tensor([1, 2], device=device))
    window.activate(replay_layout)
    work = window.buffer(0)
    for width, base, delta in (
        (layout.data_bytes, 0, 0),
        (layout.scale_bytes, page_size * layout.data_bytes, 11),
    ):
        loc = replay_layout.write_loc.long()
        cols = torch.arange(width, device=device)
        values = ((pos + req * 7 + delta) % 251).to(torch.uint8)
        work[loc[:, None] // page_size, base + (loc[:, None] % page_size) * width + cols] = values[:, None]
    window.commit(0)
    next_req = torch.tensor([1] * next_length + [2] * next_length, device=device)
    next_pos = torch.arange(256, 256 + next_length, device=device).repeat(2)
    next_layout = namespace["window_layout"](next_req, next_pos, num_groups=2)
    window.activate(next_layout)
    history = window.buffer(0)
    loc = next_layout.history_loc.long()
    for width, base, delta in (
        (layout.data_bytes, 0, 0),
        (layout.scale_bytes, page_size * layout.data_bytes, 11),
    ):
        cols = torch.arange(width, device=device)
        actual = history[loc[:, None] // page_size, base + (loc[:, None] % page_size) * width + cols]
        expected = ((next_layout.history_pos + next_layout.history_req * 7 + delta) % 251).to(torch.uint8)
        torch.testing.assert_close(actual, expected[:, None].expand_as(actual))
    for width, base, delta in (
        (layout.data_bytes, 0, 0),
        (layout.scale_bytes, page_size * layout.data_bytes, 11),
    ):
        write = next_layout.write_loc.long()
        cols = torch.arange(width, device=device)
        values = ((next_pos + next_req * 7 + delta) % 251).to(torch.uint8)
        history[write[:, None] // page_size,
                base + (write[:, None] % page_size) * width + cols] = values[:, None]
    window.commit(0)
    end = 256 + next_length
    last_layout = namespace["window_layout"](
        torch.tensor([1, 2], device=device),
        torch.tensor([end, end], device=device), num_groups=2,
    )
    window.activate(last_layout)
    history = window.buffer(0)
    loc = last_layout.history_loc.long()
    for width, base, delta in (
        (layout.data_bytes, 0, 0),
        (layout.scale_bytes, page_size * layout.data_bytes, 11),
    ):
        cols = torch.arange(width, device=device)
        actual = history[loc[:, None] // page_size,
                         base + (loc[:, None] % page_size) * width + cols]
        expected = ((last_layout.history_pos + last_layout.history_req * 7 + delta) % 251).to(torch.uint8)
        torch.testing.assert_close(actual, expected[:, None].expand_as(actual))
    if device == "cpu":
        window.reset(torch.tensor([1], device=device))
        with pytest.raises(RuntimeError, match="SWA history is missing"):
            window.buffer(0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("slots", [[], [1], [0, 2], [1, 1]])
def test_window_reset_fills_only_owned_slots_without_scalar_upload(device, slots):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    scope = {"torch": torch}
    load_functions(ROOT / "mem_cache/dsv41_request_window.py", {"reset"}, scope)
    tags = torch.arange(3 * 20, dtype=torch.int64, device=device).reshape(3, 20)
    window = NS(tags=tags, capacity=4, prepared=object())
    slot_ids = torch.tensor(slots, dtype=torch.int32, device=device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        scope["reset"](window, slot_ids)
    names = {event.key for event in profile.key_averages()}
    assert "aten::index_fill_" in names
    assert not names.intersection({"aten::item", "aten::_local_scalar_dense", "aten::index_put_"})
    expected = torch.arange(3 * 20, dtype=torch.int64).reshape(3, 20)
    for slot in slots:
        expected[:, slot * 4:(slot + 1) * 4] = -1
    torch.testing.assert_close(window.tags.cpu(), expected)
    assert window.prepared is None


def _window_history_test_scope(device):
    scope = {"torch": torch, "get_is_capture_mode": lambda: False, "_capturing": lambda: False}
    load_functions(ROOT / "mem_cache/dsv41_request_window.py", {"buffer"}, scope)
    tags = torch.tensor([[8, -1], [8, -1]], device=device)
    layout = NS(
        history_valid=torch.tensor([True, False], device=device),
        history_pos=torch.tensor([8, 9], device=device),
        history_req=torch.tensor([0, 0], device=device), pos=torch.tensor([10], device=device),
    )
    workspace = torch.zeros(4, dtype=torch.uint8, device=device)
    window = NS(
        prepared=None, layout=layout, tags=tags,
        _history_src=lambda _: torch.tensor([0, 1], device=device),
        state=NS(kv_buffer=[workspace, workspace], kv_layout=None),
        workspace=NS(kv_buffer=[workspace]), page_size=256,
    )
    return scope, window


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_window_history_uses_async_assert_without_host_equal(monkeypatch):
    scope, window = _window_history_test_scope("cuda")
    kernel = ModuleType("sglang.kernels.ops.kvcache.dsv41_request_window")
    kernel.gather_history = MagicMock()
    monkeypatch.setitem(sys.modules, kernel.__name__, kernel)
    equal = MagicMock(side_effect=AssertionError("host equality must not run"))
    async_assert = MagicMock(wraps=torch._assert_async)
    monkeypatch.setattr(torch, "equal", equal)
    monkeypatch.setattr(torch, "_assert_async", async_assert)
    scope["buffer"](window, 0)
    scope["buffer"](window, 0)
    assert async_assert.call_count == 1
    assert async_assert.call_args.args[0].is_cuda
    equal.assert_not_called()
    scope["buffer"](window, 1)
    assert async_assert.call_count == 2
    scope["get_is_capture_mode"] = lambda: True
    scope["buffer"](window, 0)
    assert async_assert.call_count == 2
    scope["get_is_capture_mode"] = lambda: False
    scope["buffer"](window, 0)
    assert async_assert.call_count == 3
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_missing_history_fails_async_in_isolated_process():
    import os
    import subprocess

    script = (
        "import runpy, sys, torch; from types import ModuleType; "
        "module = runpy.run_path(sys.argv[1]); "
        "scope, window = module['_window_history_test_scope']('cuda'); "
        "kernel = ModuleType('sglang.kernels.ops.kvcache.dsv41_request_window'); "
        "kernel.gather_history = lambda *args, **kwargs: None; "
        "sys.modules[kernel.__name__] = kernel; "
        "window.tags.fill_(-1); scope['buffer'](window, 0); torch.cuda.synchronize()"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(Path(__file__).resolve())],
        env={**os.environ, "CUDA_LAUNCH_BLOCKING": "0"},
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode != 0
    assert "SWA history is missing" in result.stderr
    assert "device-side assert" in result.stderr
