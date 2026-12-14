from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.models import deepseek_v41_cp_tbo as tbo
from sglang.srt.model_executor.encoder_swa_replay import (
    _build_folded_extend,
    _can_fold_cp_tbo,
    _can_skip_decoder_layers,
    drop_folded_dspark_rows,
)


@pytest.mark.parametrize("cp", [2, 4, 8])
@pytest.mark.parametrize("lengths", [[1024], [257, 1023], [513, 511, 127]])
def test_split_keeps_request_positions_and_cp_ownership(cp, lengths):
    prefixes = [128 + i * 256 for i in range(len(lengths))]
    plans = tbo.split_request_ranges(lengths, prefixes, cp)
    assert len(plans) == 2
    assert plans[0][1] % (cp * cp) == 0
    recovered = []
    for start, end, ids, sizes, pres in plans:
        assert sum(sizes) == end - start
        recovered.extend(
            (i, pos) for i, n, p in zip(ids, sizes, pres) for pos in range(p, p + n)
        )
    assert recovered == [
        (i, p)
        for i, (n, start) in enumerate(zip(lengths, prefixes))
        for p in range(start, start + n)
    ]
    tokens = torch.arange(sum(lengths))
    rows = (tokens.numel() + cp * cp - 1) // (cp * cp) * cp
    parent = tbo.pack_cp_rank_order(tokens, cp, rows).reshape(cp, rows)
    for start, end, *_ in plans:
        local_rows = (end - start + cp * cp - 1) // (cp * cp) * cp
        child = tbo.pack_cp_rank_order(tokens[start:end], cp, local_rows).reshape(
            cp, local_rows
        )
        torch.testing.assert_close(
            child, parent[:, start // cp : start // cp + local_rows]
        )


@pytest.mark.parametrize("cp", [2, 4, 8])
def test_child_preserves_virtual_slots_floor_image_ids_and_parent(cp):
    count = 1024
    parent = NS(
        input_ids=torch.arange(count),
        positions=torch.arange(128, 128 + count),
        cp_model_input_ids=torch.arange(count),
        out_cache_loc=torch.arange(count) + 4096,
        out_cache_loc_virtual=torch.arange(count) + 8192,
        encoder_swa_row_floor=torch.full((count,), 128),
        req_pool_indices=torch.tensor([7]),
        req_pool_indices_cpu=torch.tensor([7]),
        rids=["image-request"],
        kv_loc_plan=object(),
        mm_inputs=[object()],
    )
    parent.cp_model_input_ids[0] = 11
    plan = tbo.split_request_ranges([count], [128], cp)[0]
    with patch.object(tbo, "prepare_cp_forward") as prepare:
        child = tbo.make_child_batch(parent, plan, 11)
    prepare.assert_called_once_with(child)
    assert child.extend_prefix_lens_cpu == [128]
    assert child.extend_seq_lens_cpu == [512]
    assert child.req_pool_indices.tolist() == [7]
    assert child.out_cache_loc_virtual.tolist() == list(range(8192, 8704))
    assert child.encoder_swa_row_floor.tolist() == [128] * 512
    assert child.input_ids[0] == 11
    assert child.kv_loc_plan is None
    assert parent.kv_loc_plan is not None
    assert parent.mm_inputs is not None
    assert hasattr(parent, "cp_model_input_ids")


def test_folded_write_sinks_never_point_into_shared_prefix_and_keeps_live_ids():
    batch = NS(
        reqs=[NS(full_untruncated_fill_ids=list(range(2048))) for _ in range(2)],
        input_ids=torch.arange(1536),
        out_cache_loc=torch.arange(1536) + 4096,
        prefix_lens=[256, 512],
        extend_lens=[768, 768],
        extend_num_tokens=1536,
        extend_logprob_start_lens=[768, 768],
        global_num_tokens=[1536],
        return_logprob=False,
        multimodal_inputs=[object(), object()],
    )
    runner = NS(device="cpu", model=NS(model=NS(engram_hasher=None)))
    folded, floor = _build_folded_extend(
        batch=batch, runner=runner, rows=[(0, 128, 256), (1, 384, 512)]
    )
    assert folded.extend_lens == [896, 896]
    assert folded.prefix_lens == [128, 384]
    assert folded.global_num_tokens == [1792]
    assert folded.multimodal_inputs is batch.multimodal_inputs
    for i in range(2):
        start = i * 896
        assert not folded.out_cache_loc[start : start + 128].any()
        torch.testing.assert_close(
            folded.out_cache_loc[start + 128 : start + 896],
            batch.out_cache_loc[i * 768 : (i + 1) * 768],
        )
    assert floor.tolist() == [128] * 896 + [384] * 896
    model = NS(late_layer_start=20, config=NS(compress_ratios=[0, 2, 1]))
    assert _can_fold_cp_tbo(batch, model, [(0, 128, 256)], buffer_rows=4096)
    assert not _can_fold_cp_tbo(batch, model, [(0, 128, 256)], buffer_rows=1024)
    assert not _can_fold_cp_tbo(
        batch, model, [(0, 128, 256)], buffer_rows=4096, full_capture=True
    )
    batch.extend_lens[0] = 64
    assert not _can_fold_cp_tbo(batch, model, [(0, 128, 256)], buffer_rows=4096)


@pytest.mark.parametrize("full_capture", [False, True])
def test_auxiliary_encoder_boundary_is_conservative(full_capture):
    assert _can_skip_decoder_layers(
        20, [128, 256], [(0, 128, 256)], full_capture=full_capture
    ) == (not full_capture)
    assert not _can_skip_decoder_layers(20, [127], [(0, 128, 256)])
    assert not _can_skip_decoder_layers(None, [128], [(0, 128, 256)])


def test_folded_dspark_full_and_narrow_output_restore_original_row_space():
    output = NS(
        hidden_states=torch.arange(20)[:, None], hidden_states_token_indices=None
    )
    drop_folded_dspark_rows(output, extend_lens=[4, 8], folded_extend_lens=[8, 12])
    assert output.hidden_states[:, 0].tolist() == list(range(4, 8)) + list(
        range(12, 20)
    )
    hidden = torch.arange(4)[:, None]
    output = NS(
        hidden_states=hidden, hidden_states_token_indices=torch.tensor([6, 7, 18, 19])
    )
    drop_folded_dspark_rows(
        output, extend_lens=[4, 8], folded_extend_lens=[8, 12], tail_lens=[2, 2]
    )
    assert output.hidden_states is hidden
    assert output.hidden_states_token_indices.tolist() == [2, 3, 10, 11]


@dataclass
class FakeState:
    residual: torch.Tensor
    pre: torch.Tensor = None
    stats: object = None

    def materialized(self, cfg):
        return self

    def with_residual(self, residual):
        return FakeState(residual, self.pre, self.stats)

    def release(self):
        self.residual = None


@pytest.mark.parametrize(
    "case",
    [
        "device_table",
        "shared_table",
        "tp1",
        "cp_size",
        "group_size",
        "rank_order",
        "rank",
        "cpu_hashes",
    ],
)
def test_engram_prefetch_rejects_unverified_collective_backends(case):
    from sglang.srt.environ import envs

    executor = object.__new__(tbo.V41CPTBO)
    executor._event = MagicMock(
        side_effect=AssertionError("Rejected prefetch must not enqueue work")
    )
    parallel = NS(
        attn_cp_size=4 if case == "cp_size" else 2,
        attn_cp_rank=0,
        tp_group=NS(
            world_size=4 if case == "group_size" else 2,
            ranks=[0, 1],
            rank_in_group=1 if case == "rank" else 0,
        ),
        attn_cp_group=NS(ranks=[1, 0] if case == "rank_order" else [0, 1]),
    )
    engram = NS(
        layer_hash_index=0,
        embed=NS(
            tp_size=1 if case == "tp1" else 2,
            host_table=(
                None
                if case == "device_table"
                else NS(layout="shared" if case == "shared_table" else "per_rank")
            ),
        ),
        prepare_rows=MagicMock(
            side_effect=AssertionError("Fallback must stay synchronous")
        ),
        apply_rows=MagicMock(),
    )
    hashes = MagicMock()
    hashes.__getitem__.return_value = NS(is_cuda=case != "cpu_hashes")
    child = NS(hashes=hashes, engram_rows=None)
    with patch.object(
        envs.SGLANG_OPT_DSV41_ENGRAM_PREFETCH, "get", return_value=True
    ), patch.object(tbo, "get_parallel", return_value=parallel):
        executor._prefetch_engram(NS(engram=engram), child)
    engram.prepare_rows.assert_not_called()
    executor._event.assert_not_called()
    assert child.engram_rows is None


def test_tbo_prepare_failure_joins_communication_and_restores_parent_window():
    events = []
    stream = NS(wait_stream=lambda other: events.append("join"))
    backend = NS(
        token_to_kv_pool=NS(
            request_window=NS(activate=lambda layout: events.append(layout))
        ),
        forward_metadata=NS(core_attn_metadata=NS(request_window_layout="parent")),
    )
    executor = object.__new__(tbo.V41CPTBO)
    executor.comm = stream
    executor._states = lambda *args: [NS(context=NS()), NS(context=NS())]
    executor._prepare_attention = MagicMock(side_effect=RuntimeError("source failure"))
    with patch.object(tbo, "get_attn_backend", return_value=backend), patch.object(
        tbo, "forward_context", return_value=nullcontext()
    ), patch.object(torch.cuda, "current_stream", return_value=stream), pytest.raises(
        RuntimeError, match="source failure"
    ):
        executor.run_layers(
            NS(start_layer=0, layers=[NS()]), None, None, None, 1, False, []
        )
    assert events == ["join", "parent"]


def test_tbo_stream_schedule_and_request_window_restoration():
    events = []
    stream = NS(wait_stream=lambda other: events.append("wait"))
    window = NS(activate=lambda layout: events.append(layout))
    backend = NS(
        token_to_kv_pool=NS(request_window=window),
        forward_metadata=NS(core_attn_metadata=NS(request_window_layout="parent")),
    )
    executor = object.__new__(tbo.V41CPTBO)
    executor.comm = stream
    children = [
        NS(
            context=NS(),
            ready=None,
            state=FakeState(torch.full((2, 1, 1), float(i)), torch.ones(2, 1)),
        )
        for i in range(2)
    ]
    executor._states = lambda *args: children
    number = lambda child: next(
        i for i, candidate in enumerate(children) if candidate is child
    )
    executor._prepare_attention = (
        lambda model, layer, child, capture, aux: events.append(
            ("prepare", number(child))
        )
    )
    executor._attention = lambda model, layer, child, capture, aux, **kw: events.append(
        ("attn", number(child))
    )
    executor._start_moe_gather = lambda child: events.append(("gather", number(child)))
    executor._moe = lambda layer, child, **kw: events.append(("moe", number(child)))
    executor._start_moe_scatter = lambda child: events.append(
        ("scatter", number(child))
    )
    executor._finish = lambda layer, child: events.append(("finish", number(child)))
    model = NS(start_layer=0, layers=[NS(hc_cfg=None)] * 2)
    with patch.object(tbo, "get_attn_backend", return_value=backend), patch.object(
        tbo, "forward_context", return_value=nullcontext()
    ), patch.object(torch.cuda, "current_stream", return_value=stream), patch(
        "sglang.srt.models.deepseek_v4_mhc.HcState", FakeState
    ):
        state = executor.run_layers(model, None, None, None, 2, False, [])
    assert events[:13] == [
        ("prepare", 0),
        ("prepare", 1),
        ("attn", 0),
        ("attn", 1),
        ("gather", 0),
        ("gather", 1),
        ("moe", 0),
        ("moe", 1),
        ("finish", 0),
        ("prepare", 0),
        ("scatter", 1),
        ("finish", 1),
        ("prepare", 1),
    ]
    assert events[13:17] == [("attn", 0), ("attn", 1), ("gather", 0), ("gather", 1)]
    assert events[-1] == "parent"
    assert state.residual[:, 0, 0].tolist() == [0, 0, 1, 1]


def _nccl_tbo_worker(rank, size, rendezvous):
    from datetime import timedelta
    import torch.distributed as dist
    from sglang.srt.models import deepseek_v4_mhc as mhc

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=rendezvous,
        rank=rank,
        world_size=size,
        timeout=timedelta(seconds=90),
    )
    try:
        group = NS(
            all_gather_into_tensor=lambda out, value: dist.all_gather_into_tensor(
                out, value
            ),
            reduce_scatter_tensor=lambda out, value: dist.reduce_scatter_tensor(
                out, value
            ),
        )
        parallel = NS(attn_cp_size=size, attn_cp_rank=rank, tp_group=group)
        window = NS(active="parent")
        window.activate = lambda layout: setattr(window, "active", layout)
        backend = NS(
            token_to_kv_pool=NS(request_window=window),
            forward_metadata=NS(core_attn_metadata=NS(request_window_layout="parent")),
        )
        residual = (
            torch.arange(128, device="cuda", dtype=torch.float32).reshape(8, 2, 8) / 100
            + rank
        )
        children = []
        for i in range(2):
            child_backend = NS(
                token_to_kv_pool=backend.token_to_kv_pool,
                forward_metadata=NS(core_attn_metadata=NS(request_window_layout=i)),
            )
            children.append(
                tbo.ChildState(
                    batch=NS(attn_cp_metadata=NS(total_seq_lens=4 * size)),
                    context=NS(attn_backend=child_backend),
                    state=FakeState(
                        residual[i * 4 : (i + 1) * 4].clone(),
                        torch.ones(4, 2, device="cuda"),
                    ),
                    positions=torch.arange(4, device="cuda"),
                    ids=torch.zeros(4, device="cuda", dtype=torch.long),
                    global_ids=torch.zeros(4 * size, device="cuda", dtype=torch.long),
                    hashes=None,
                )
            )

        class Attention:
            attn_tp_size = 1
            layer_id = 0
            is_dsv41 = True
            compress_ratio = 2
            q_head_norm = False
            fuse_wqa_wkv = False
            n_local_heads = 1
            head_dim = 8
            compressor = NS(
                project=lambda value: (value.float() + 0.0039, value.float() + 0.00023)
            )

            def _compute_kv_bf16(self, *args):
                raise AssertionError("Prepared source must use raw projection")

            def wkv(self, value):
                return value, None

            def _compute_q_a(self, value, **kwargs):
                return value, value

            def _compute_q_b(self, value, positions, output):
                return output.copy_(value[:, None])

            def maybe_use_decode_attn_tp(self, batch):
                return nullcontext()

            def __call__(self, *, x, **kwargs):
                assert window.active in (0, 1)
                prepared = kwargs["cp_prepared"]
                assert isinstance(prepared, tbo.PreparedCPAttention)
                torch.testing.assert_close(prepared.q[:, 0], x, rtol=0, atol=0)
                torch.cuda.current_stream().wait_event(prepared.ready)
                prepared.sources.record_stream(torch.cuda.current_stream())
                parts = tbo.unpack_cp_sources(
                    prepared.sources, prepared.widths, size, 4 * size
                )
                gathered = x.new_empty((x.shape[0] * size, x.shape[1]))
                dist.all_gather_into_tensor(gathered, x)
                torch.testing.assert_close(
                    gathered[rank * x.shape[0] : (rank + 1) * x.shape[0]], x
                )
                global_x = (
                    gathered.view(size, 4, -1).transpose(0, 1).reshape(4 * size, -1)
                )
                for actual, expected in zip(
                    parts,
                    (global_x, global_x.float() + 0.0039, global_x.float() + 0.00023),
                    strict=True,
                ):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                return x * 0.1 + 1

        class MLP:
            tp_size = size

            def __call__(self, x, *args, **kwargs):
                return (x * 0.2 + rank) / size

        layer = NS(
            _init_boundaries=lambda: None,
            hc_cfg=None,
            engram=None,
            self_attn=Attention(),
            mlp=MLP(),
            attn_hc=None,
            ffn_hc=None,
        )
        model = NS(start_layer=0, layers=[layer, layer], config=NS(vision_n_layers=0))

        def combine(hc, state):
            return state.residual.mean(dim=1).contiguous()

        def post(hc, output, old, **kwargs):
            return FakeState(
                old + output[:, None], torch.ones(old.shape[:2], device="cuda")
            )

        with patch.object(tbo, "get_parallel", return_value=parallel), patch.object(
            tbo, "get_attn_backend", return_value=backend
        ), patch.object(
            tbo, "forward_context", return_value=nullcontext()
        ), patch.object(
            tbo, "get_forward", return_value=NS(scoped=lambda **kw: nullcontext())
        ), patch(
            "sglang.srt.models.deepseek_v4._every_row_routed",
            return_value=nullcontext(),
        ), patch.object(
            mhc, "HcState", FakeState
        ), patch.object(
            mhc, "combine", side_effect=combine
        ), patch.object(
            mhc, "run_attn_post", side_effect=post
        ), patch.object(
            mhc, "run_moe_post", side_effect=post
        ), patch(
            "sglang.srt.model_executor.forward_context.get_token_to_kv_pool",
            return_value=NS(uniform_fp8=False),
        ), patch(
            "sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate.is_unified_kv_triton",
            return_value=False,
        ):
            executor = tbo.V41CPTBO()
            local = residual[:4].mean(dim=1).to(torch.bfloat16).contiguous()
            reference = local.new_empty((4 * size, local.shape[1]))
            dist.all_gather_into_tensor(reference, local)
            reference = (
                reference.view(size, 4, -1).transpose(0, 1).reshape(4 * size, -1)[:-1]
            )
            project = lambda value: (
                value[:, :3].float() + 0.0039,
                value[:, 3:5].float() + 0.00023,
            )
            from sglang.srt.environ import envs

            for fused in (False, True):
                attention = NS(
                    _compute_kv_bf16=lambda *args: None,
                    is_dsv41=True,
                    compress_ratio=2,
                    q_head_norm=False,
                    fuse_wqa_wkv=fused,
                    q_lora_rank=2,
                    wqkv_a=lambda value: (value, None),
                    wkv=lambda value: (value[:, 2:], None),
                    compressor=NS(project=project),
                    _compute_q_a=lambda value, **kw: (value[:, :2], value[:, :2]),
                )
                with patch(
                    "sglang.kernels.ops.attention.dsv4.unified_kv_kernels.env_gate.is_unified_kv_triton",
                    return_value=False,
                ), patch.object(
                    envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE, "get", return_value=False
                ):
                    prepared = executor._prepare_sources(attention, local, children[0])
                q_lora, q_for_wqb, sources, widths, ready = prepared
                torch.testing.assert_close(q_lora, local[:, :2], rtol=0, atol=0)
                torch.testing.assert_close(q_for_wqb, q_lora, rtol=0, atol=0)
                torch.cuda.current_stream().wait_event(ready)
                sources.record_stream(torch.cuda.current_stream())
                actual_sources = tbo.unpack_cp_sources(
                    sources, widths, size, reference.shape[0]
                )
                for actual_source, expected_source in zip(
                    actual_sources, (reference[:, 2:], *project(reference)), strict=True
                ):
                    torch.testing.assert_close(
                        actual_source, expected_source, rtol=0, atol=0
                    )
            executor._states = lambda *args: children
            actual = executor.run_layers(model, None, None, None, 2, False, []).residual
            _check_engram_prefetch(
                rank, size, group, parallel, executor, model, children, residual
            )
        expected = residual.clone()
        for _ in range(2):
            expected += (expected.mean(dim=1) * 0.1 + 1)[:, None]
            expected += (expected.mean(dim=1) * 0.2 + (size - 1) / 2)[:, None]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        assert window.active == "parent"
        _check_compact_moe(rank, size, group, backend)
        torch.cuda.synchronize()
    finally:
        dist.destroy_process_group()


def _check_engram_prefetch(
    rank, size, group, parallel, executor, model, children, residual
):
    import torch.distributed as dist
    from sglang.srt.environ import envs
    from sglang.srt.layers import engram as engram_module

    group.world_size, group.ranks, group.rank_in_group = size, list(range(size)), rank
    parallel.attn_cp_group = group
    embed = object.__new__(engram_module.EngramEmbedding)
    torch.nn.Module.__init__(embed)
    embed.tp_size, embed.dim, embed.num_embeddings = size, 128, 32
    embed.rows, embed.row_start = 32 // size, rank * (32 // size)
    embed.weight = (
        torch.arange(embed.row_start, embed.row_start + embed.rows, device="cuda")
        .float()[:, None]
        .expand(-1, 128)
        .contiguous()
        .to(torch.float8_e4m3fn)
    )
    embed.scale = torch.ones(embed.rows, 1, device="cuda").to(torch.float8_e8m0fnu)
    embed.host_table = NS(layout="per_rank")
    embed._host_table_ptrs = (embed.weight.data_ptr(), embed.scale.data_ptr())
    streams = []

    class CPEmbeddingEngram:
        layer_hash_index = 0

        def prepare_rows(self, hashes, batch, **kwargs):
            streams.append(torch.cuda.current_stream().cuda_stream)
            return embed(hashes, batch, **kwargs)

        def apply_rows(self, hidden, rows):
            return hidden + rows.float().mean(dim=(1, 2))[:, None, None]

        def __call__(self, hidden, hashes, batch, **kwargs):
            return self.apply_rows(hidden, self.prepare_rows(hashes, batch, **kwargs))

    engram = CPEmbeddingEngram()
    engram.embed = embed
    expected = None
    with patch.object(
        engram_module, "get_parallel", return_value=parallel
    ), patch.object(
        engram_module,
        "attn_cp_all_gather_into_tensor",
        side_effect=lambda output, value: dist.all_gather_into_tensor(output, value),
    ), patch.object(
        model.layers[0], "engram", engram
    ):
        for enabled in (False, True):
            streams.clear()
            for index, child in enumerate(children):
                child.state = FakeState(
                    residual[index * 4 : (index + 1) * 4].clone(),
                    torch.ones(4, 2, device="cuda"),
                )
                child.hashes = (
                    (torch.arange(4, device="cuda") + rank * 4 + index * 3) % 32
                )[:, None, None]
            with patch.object(
                envs.SGLANG_OPT_DSV41_ENGRAM_PREFETCH, "get", return_value=enabled
            ):
                actual = executor.run_layers(
                    model, None, None, None, 2, False, []
                ).residual
            assert len(streams) == 4
            target = (
                executor.comm.cuda_stream
                if enabled
                else torch.cuda.current_stream().cuda_stream
            )
            assert all(stream == target for stream in streams)
            if not enabled:
                expected = actual
            else:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert all(child.engram_rows is None for child in children)


def _check_compact_moe(rank, size, group, backend):
    import torch.distributed as dist
    from sglang.srt.models import deepseek_v4 as model_module
    from sglang.srt.layers.moe import cuda_cp_prepared_moe as packet
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    calls = []

    def gather(value):
        calls.append(("gather", value.dtype, value.shape))
        output = value.new_empty((value.shape[0] * size, value.shape[1]))
        dist.all_gather_into_tensor(output, value.contiguous())
        return output

    def all_reduce(value):
        calls.append(("all_reduce", value.shape))
        dist.all_reduce(value)
        return value

    def reduce_scatter(output, value):
        calls.append(("reduce_scatter", value.shape))
        dist.reduce_scatter_tensor(output, value)

    group.all_reduce = all_reduce
    group.reduce_scatter_tensor = reduce_scatter
    parallel = NS(
        attn_cp_size=size,
        attn_cp_rank=rank,
        tp_group=group,
        attn_dp_size=1,
        tp_size=size,
        moe_dp_size=1,
    )
    counts = [4 - (r % 3 == 1) for r in range(size)]
    batch = NS(
        attn_cp_metadata=NS(per_rank_logical_token=counts),
        forward_mode=NS(is_extend_without_speculative=lambda: True),
    )
    local = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
    ids = torch.arange(4, device="cuda") + 100 + rank * 10
    backend.forward_metadata.late_layer_tail = NS()
    backend.tail_source_kv_layer_id = 20
    layer = NS(
        layer_id=20,
        config=NS(model_type="deepseek_v41"),
        mlp=lambda value, *args, **kwargs: (value.float() * 0.2 + rank) / size,
    )
    method = model_module.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync
    with patch.object(
        model_module, "get_parallel", return_value=parallel
    ), patch.object(
        model_module, "get_attn_backend", return_value=backend
    ), patch.object(
        model_module, "get_platform", return_value=NS(is_sm120=True)
    ), patch.object(
        model_module, "get_forward", return_value=NS(scoped=lambda **kw: nullcontext())
    ), patch.object(
        model_module, "is_cp_active", return_value=True
    ), patch.object(
        model_module, "get_moe_a2a_backend", return_value=NS(is_none=lambda: True)
    ), patch.object(
        model_module, "attn_cp_interleave_gather", side_effect=gather
    ), patch.object(
        model_module, "_every_row_routed", return_value=nullcontext()
    ):
        backend.cuda_cp_tbo_compact = False
        reference = method(layer, local, batch, input_ids=ids, input_ids_global=None)
        assert any(call[0] == "all_reduce" for call in calls)
        calls.clear()
        backend.cuda_cp_tbo_compact = True
        with patch.object(packet, "can_prepare", return_value=False):
            actual = method(layer, local, batch, input_ids=ids, input_ids_global=None)
        torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)
        assert not any(call[0] == "all_reduce" for call in calls)
        assert any(call[0] == "reduce_scatter" for call in calls)
        calls.clear()
        for layer_id, source_id in ((20, None), (21, 20), (39, 20)):
            layer.layer_id = layer_id
            backend.tail_source_kv_layer_id = source_id
            with patch.object(
                packet,
                "can_prepare",
                side_effect=AssertionError("Non-boundary layers must use native MoE"),
            ):
                actual = method(
                    layer, local, batch, input_ids=ids, input_ids_global=None
                )
            torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-5)
            assert any(call[0] == "all_reduce" for call in calls)
            assert not any(call[0] == "reduce_scatter" for call in calls)
            calls.clear()
        layer.layer_id = 20
        backend.tail_source_kv_layer_id = 20

        def topk(value, logits, **kwargs):
            return StandardTopKOutput(
                torch.full((4, 2), 0.5, device="cuda"),
                ids[:, None].expand(4, 2).int().contiguous(),
                None,
            )

        gate = lambda value: value.new_zeros((value.shape[0], 4))
        gate.e_score_correction_bias_vl = None
        layer.mlp = NS(gate=gate, topk=topk, is_hash=False)

        def execute(moe, prepared, routing):
            assert prepared.data.dtype == torch.float8_e4m3fn
            for r, count in enumerate(counts):
                if count < 4:
                    assert (routing.topk_ids[r * 4 + count : (r + 1) * 4] == -1).all()
                    assert not routing.topk_weights[r * 4 + count : (r + 1) * 4].any()
            weighted_ids = (routing.topk_ids.float() * routing.topk_weights).sum(dim=1)
            live = routing.topk_weights.sum(dim=1) > 0
            output = (weighted_ids * 0.01 + rank * live) / size
            return output[:, None].expand(-1, 128).contiguous()

        with patch.object(packet, "can_prepare", return_value=True), patch.object(
            packet, "execute_prepared", side_effect=execute
        ):
            actual = method(layer, local, batch, input_ids=ids, input_ids_global=None)
        expected = ids.float() * 0.01 + (size - 1) / 2
        expected[counts[rank] :] = 0
        torch.testing.assert_close(
            actual, expected[:, None].expand_as(actual), rtol=1e-5, atol=1e-5
        )
        assert calls[0][0:2] == ("gather", torch.uint8)
        assert calls[0][2][1] < 2 * local.shape[1]
        assert not any(call[0] == "all_reduce" for call in calls)
        backend.cuda_cp_tbo_compact = False
        backend.forward_metadata.late_layer_tail = None
        backend.tail_source_kv_layer_id = None
        calls.clear()
        with patch.object(
            model_module.envs.SGLANG_DSV41_CUDA_CP_PREPARED_MOE,
            "get",
            return_value=True,
        ), patch.object(
            model_module, "is_in_breakable_cuda_graph", return_value=False
        ), patch.object(
            packet, "can_prepare", return_value=True
        ), patch.object(
            packet, "execute_prepared", side_effect=execute
        ):
            actual = method(layer, local, batch, input_ids=ids, input_ids_global=None)
        torch.testing.assert_close(
            actual, expected[:, None].expand_as(actual), rtol=1e-5, atol=1e-5
        )
        assert calls[0][0:2] == ("gather", torch.uint8)
        assert any(call[0] == "all_reduce" for call in calls)
        assert not any(call[0] == "reduce_scatter" for call in calls)
    backend.cuda_cp_tbo_compact = False
    backend.forward_metadata.late_layer_tail = None


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_cuda_stream_tbo_nccl_matches_unoverlapped_reference(cp_size, tmp_path):
    if torch.cuda.device_count() < cp_size:
        pytest.skip(f"Requires {cp_size} CUDA GPUs")
    import torch.multiprocessing as mp

    mp.spawn(
        _nccl_tbo_worker,
        args=(cp_size, (tmp_path / "nccl-tbo").as_uri()),
        nprocs=cp_size,
        join=True,
    )


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_cuda_tbo_admission_requires_native_eager_topology(cp_size):
    import ast
    from pathlib import Path

    path = Path(tbo.__file__).parents[1] / "arg_groups/deepseek_v4_hook.py"
    fn = next(
        n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "validate_deepseek_v41_features"
    )
    block = next(
        n
        for n in fn.body
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "cfg.enable_two_batch_overlap"
    )
    cfg = NS(
        enable_two_batch_overlap=True,
        nnodes=1,
        pp_size=1,
        dp_size=1,
        dcp_size=1,
        attn_cp_size=cp_size,
        tp_size=cp_size,
        ep_size=cp_size,
        enable_prefill_cp=True,
        cp_strategy="interleave",
        moe_a2a_backend="none",
        cuda_graph_config=NS(
            prefill=NS(backend="disabled"), decode=NS(backend="disabled")
        ),
        disaggregation_mode="prefill",
        disaggregation_transfer_backend="mooncake",
        enable_mixed_chunk=False,
        enable_unified_memory=False,
        enable_lora=False,
    )
    code = compile(ast.Module(body=[block], type_ignores=[]), "tbo_gate", "exec")
    env = dict(
        cfg=cfg,
        get_platform=lambda: NS(is_cuda=True, is_sm120=True),
        attn_dp_enabled_of=lambda _: False,
        Backend=NS(DISABLED="disabled"),
    )
    exec(code, env)
    cfg.cuda_graph_config.prefill.backend = "graph"
    with pytest.raises(ValueError, match="eager"):
        exec(code, env)
    cfg.cuda_graph_config.prefill.backend = "disabled"
    cfg.moe_a2a_backend = "megamoe"
    with pytest.raises(ValueError, match="A2A none"):
        exec(code, env)


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_encoder_image_cp_constructor_admission_needs_no_cp8_environment(cp_size):
    import ast
    from pathlib import Path

    tree = ast.parse(Path(tbo.__file__).with_name("deepseek_v4.py").read_text())
    cls = next(
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4ForCausalLM"
    )
    init = next(
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    nodes = list(ast.walk(init))
    assignments = [
        n
        for n in nodes
        if isinstance(n, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id in ("encoder_image_cp", "text_only_pp2_cp4")
            for target in n.targets
        )
    ]
    guard = next(
        n
        for n in nodes
        if isinstance(n, ast.If) and "text_only_pp2_cp4" in ast.unparse(n.test)
    )
    parallel = NS(
        cp_strategy="interleave",
        attn_cp_size=cp_size,
        attn_dp_size=1,
        moe_ep_size=cp_size,
        pp_group=NS(world_size=1),
        tp_group=NS(world_size=cp_size),
    )
    namespace = dict(
        parallel=parallel,
        _is_cuda=True,
        get_exec=lambda: NS(features=NS(enable_encoder_swa_bounded_replay=True)),
        get_bool_env_var=lambda _: False,
        get_moe_a2a_backend=lambda: NS(is_none=lambda: True, is_megamoe=lambda: False),
    )
    exec(
        compile(
            ast.Module(body=assignments + [guard], type_ignores=[]),
            "vision_constructor",
            "exec",
        ),
        namespace,
    )
    assert namespace["encoder_image_cp"]


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("lengths", [[1024], [513, 511, 3], [7, 1025, 257]])
def test_compact_planner_keeps_original_owners_and_rank_padded_scatter(cp_size, lengths):
    from sglang.srt.models.deepseek_v41_replay_compact import plan_tail_selection

    tails = [min(length, 128) for length in lengths]
    global_tail, offset = [], 0
    for length, tail in zip(lengths, tails):
        global_tail.extend(range(offset + length - tail, offset + length))
        offset += length
    for begin, end, *_ in tbo.split_request_ranges(lengths, [0] * len(lengths), cp_size):
        child_rows = (end - begin + cp_size * cp_size - 1) // (cp_size * cp_size) * cp_size
        by_rank = [[(row - begin - rank) // cp_size for row in global_tail
                    if begin <= row < end and row % cp_size == rank]
                   for rank in range(cp_size)]
        padded = max(map(len, by_rank))
        for rank in range(cp_size):
            plan = plan_tail_selection(lengths, tails, (begin, end), cp_size, rank, child_rows)
            assert plan["real_local_indices"] == by_rank[rank]
            assert plan["local_indices"] == by_rank[rank] + [0] * (padded - len(by_rank[rank]))
            assert plan["rs_indices"] == [r * child_rows + row for r, rows in enumerate(by_rank)
                                          for row in rows + [0] * (padded - len(rows))]
            assert plan["rows"] == padded
            assert plan["real_rows"] == len(by_rank[rank])
    with pytest.raises(ValueError, match="alignment"):
        plan_tail_selection(lengths, tails, (1, sum(lengths)), cp_size, 0, sum(lengths))


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_packed_child_metadata_uses_one_transfer_and_preserves_cpu_mirror(cp_size):
    parent = NS(input_ids=torch.arange(1281), positions=torch.arange(1281),
                out_cache_loc=torch.arange(1281) + 4096,
                req_pool_indices=torch.tensor([7, 8]), req_pool_indices_cpu=torch.tensor([7, 8]),
                rids=["first", "second"], mm_inputs=None)
    plan = tbo.split_request_ranges([513, 768], [128, 512], cp_size)[1]
    with patch.object(tbo, "prepare_cp_forward"), patch.object(tbo, "_device", wraps=tbo._device) as upload:
        packed = tbo.make_child_batch(parent, plan, 11, pack_metadata=True)
        packed_calls = upload.call_count
        upload.reset_mock()
        normal = tbo.make_child_batch(parent, plan, 11)
        assert packed_calls == 2
        assert upload.call_count == 5
    for name in ("extend_seq_lens", "extend_prefix_lens", "extend_start_loc", "seq_lens", "num_token_non_padded"):
        torch.testing.assert_close(getattr(packed, name), getattr(normal, name), rtol=0, atol=0)
    storage = packed.seq_lens.untyped_storage().data_ptr()
    assert all(getattr(packed, name).untyped_storage().data_ptr() == storage
               for name in ("extend_seq_lens", "extend_prefix_lens", "extend_start_loc", "num_token_non_padded"))
    before = packed.seq_lens.clone()
    packed.seq_lens_cpu.zero_()
    torch.testing.assert_close(packed.seq_lens, before)


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_collective_workspace_disjoint_gathers_scatter_reuse_and_oversize(cp_size):
    from sglang.srt.models.deepseek_v41_workspace import DSV41CPTBOWorkspace

    hidden = torch.zeros(17, 8, dtype=torch.bfloat16)
    workspace = DSV41CPTBOWorkspace.for_child(hidden, 17, cp_size, 7, 12 * 4)
    swa, source = torch.zeros(17, 7, dtype=torch.bfloat16), torch.zeros(17, 12)
    gathered_swa, gathered_source = workspace.attention_gathers(swa, source, cp_size)
    gathered_swa.fill_(3)
    gathered_source.fill_(5)
    assert gathered_swa.untyped_storage().data_ptr() == gathered_source.untyped_storage().data_ptr()
    assert gathered_source.data_ptr() >= gathered_swa.data_ptr() + gathered_swa.numel() * gathered_swa.element_size()
    assert (gathered_swa == 3).all()
    scatter = workspace.reduce_scatter_output(torch.zeros(17 * cp_size, 8), cp_size)
    assert scatter.data_ptr() == gathered_swa.data_ptr()
    assert (gathered_source == 5).all()
    original = workspace._storage
    large_swa, large_source = workspace.attention_gathers(swa.repeat(32, 1), source.repeat(32, 1), cp_size)
    assert workspace._storage is original
    assert large_swa.untyped_storage().data_ptr() != original.untyped_storage().data_ptr()
    assert large_source.untyped_storage().data_ptr() != large_swa.untyped_storage().data_ptr()
    torch.testing.assert_close(gathered_source, torch.full_like(gathered_source, 5))


def _compact_handoff_fixture(cp_size, rank, lengths):
    from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata
    from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import BlockIds

    tails = [min(length, 128) for length in lengths]
    global_tail, local_lens, offset = [], [], 0
    for length, tail in zip(lengths, tails):
        rows = list(range(offset + length - tail, offset + length))
        global_tail.extend(rows)
        local_lens.append(sum(row % cp_size == rank for row in rows))
        offset += length
    counts = [sum(row % cp_size == r for row in global_tail) for r in range(cp_size)]
    tail = NS(cp_metadata=NS(), extend_seq_lens_cpu=tails, local_lens_cpu=local_lens,
              token_indices=torch.tensor([(row - rank) // cp_size for row in global_tail if row % cp_size == rank]),
              pad_rows=max(counts) - counts[rank])

    def core(rows, padded=False):
        obj = object.__new__(DSV4AttnMetadata)
        obj.low_ratios = (1, 2)
        obj.raw_out_loc = rows * 13 + 101
        for ratio in (1, 2):
            for name, width in (("sparse_page_indices", 2), ("sparse_raw_indices", 2), ("sparse_topk_lengths", 0)):
                values = rows * ratio + 100 * ratio
                if width:
                    values = values[:, None] + torch.arange(width)[None, :]
                if padded:
                    values.fill_(-1)
                setattr(obj, f"c{ratio}_{name}", values.to(torch.int32))
        return obj

    target = NS(core_attn_metadata=core(torch.zeros(max(counts), dtype=torch.long), padded=True),
                candidate_metadata=None, late_layer_tail=tail)
    backend = NS(tail_forward_metadata=target, cuda_cp_tbo_tail_metadata_ready=False,
                 forward_metadata=NS(core_attn_metadata=NS(request_window_layout="parent")),
                 token_to_kv_pool=NS(request_window=None))
    children = []
    for slot, plan in enumerate(tbo.split_request_ranges(lengths, [0] * len(lengths), cp_size)):
        begin, end, _, sizes, _ = plan
        rows = (end - begin + cp_size * cp_size - 1) // (cp_size * cp_size) * cp_size
        global_rows = torch.arange(begin + rank, begin + rows * cp_size, cp_size)
        logical_lens, cursor = [], begin
        for size in sizes:
            logical_lens.append(sum(row % cp_size == rank for row in range(cursor, cursor + size)))
            cursor += size
        width = 2 + slot
        blocks = global_rows[:sum(logical_lens), None] + torch.arange(width)[None, :] * 10000
        metadata = NS(core_attn_metadata=core(global_rows),
                      candidate_metadata=BlockIds(blocks=blocks.to(torch.int32), rows_per_request=logical_lens))
        child = NS(batch=NS(tbo_parent_token_range=(begin, end)),
                   context=NS(attn_backend=NS(forward_metadata=metadata)), slot=slot,
                   ids=global_rows, state=FakeState(global_rows[:, None, None].float(), torch.ones(rows, 1)))
        children.append(child)
    batch = NS(extend_seq_lens_cpu=lengths, batch_size=len(lengths))
    executor = object.__new__(tbo.V41CPTBO)
    executor.size, executor.rank = cp_size, rank
    executor._plan_replay_handoff(children, batch, tail)
    return executor, backend, children, batch, tail, global_tail


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("lengths", [[1024], [513, 511, 3], [7, 1025, 257]])
def test_real_compact_selection_sparse_candidate_handoff_and_padding(cp_size, lengths):
    for rank in range(cp_size):
        executor, backend, children, batch, tail, global_tail = _compact_handoff_fixture(cp_size, rank, lengths)
        originals = [child.context.attn_backend.forward_metadata.core_attn_metadata.raw_out_loc.clone()
                     for child in children]
        selected_global = torch.tensor([row for row in global_tail if row % cp_size == rank])
        residuals = []
        for child in children:
            rows = child.state.residual.shape[0]
            child.ffn_residual = child.state.residual.clone()
            child.ffn_stats = tuple(child.ffn_residual[:, 0] + i for i in range(3))
            output = torch.arange(rows * cp_size)[:, None].float()
            selected = executor._select_replay_scatter(child, output)
            torch.testing.assert_close(selected, output[child.replay_selection["rs_indices_gpu"]])
            indices = child.replay_selection["local_indices_gpu"]
            torch.testing.assert_close(child.ffn_residual, child.state.residual[indices])
            for i, stats in enumerate(child.ffn_stats):
                torch.testing.assert_close(stats, child.state.residual[indices, 0] + i)
            residuals.append(child.ffn_residual[:child.replay_selection["real_rows"]])
        joined = executor._join_replay_rows(residuals, tail.pad_rows)
        torch.testing.assert_close(joined[:len(selected_global), 0, 0], selected_global.float())
        assert not joined[len(selected_global):].any()
        executor._publish_compact_replay(backend, children, batch, tail)
        assert backend.cuda_cp_tbo_tail_metadata_ready
        core = backend.tail_forward_metadata.core_attn_metadata
        for ratio in (1, 2):
            expected = selected_global * ratio + 100 * ratio
            torch.testing.assert_close(core.sparse_topk_lengths(ratio)[:len(expected)], expected.to(torch.int32))
            for getter in ("sparse_page_indices", "sparse_raw_indices"):
                torch.testing.assert_close(getattr(core, getter)(ratio)[:len(expected)],
                                           (expected[:, None] + torch.arange(2)[None, :]).to(torch.int32))
                assert (getattr(core, getter)(ratio)[len(expected):] == -1).all()
        candidate = backend.tail_forward_metadata.candidate_metadata
        assert candidate.rows_per_request == tail.local_lens_cpu
        torch.testing.assert_close(candidate.blocks[:, 0], selected_global.to(torch.int32))
        for child, before in zip(children, originals):
            torch.testing.assert_close(child.context.attn_backend.forward_metadata.core_attn_metadata.raw_out_loc, before)


@pytest.mark.parametrize("cp_size", [2, 4, 8])
@pytest.mark.parametrize("source_boundary", [False, True])
@pytest.mark.parametrize("cleanup_failure", [None, "join", "window"])
def test_real_tbo_run_compact_rs_capture_source_guard_and_metadata_lifetime(cp_size, source_boundary, cleanup_failure):
    for rank in range(cp_size):
        executor, backend, children, batch, tail, global_tail = _compact_handoff_fixture(cp_size, rank, [1024, 3])
        events = []
        def cleanup(phase):
            events.append((phase, backend.cuda_cp_tbo_tail_metadata_ready))
            if cleanup_failure == phase:
                raise RuntimeError(phase + " failure")
        def activate(layout):
            assert layout == "parent"
            cleanup("window")
        backend.token_to_kv_pool.request_window = NS(activate=activate)
        stream = NS(wait_event=lambda event: None, wait_stream=lambda other: cleanup("join"))
        executor.comm = stream
        executor._states = lambda *args: children
        executor._prefetch_engram = lambda *args: None
        executor._event = lambda child, name: NS(record=lambda stream: events.append(name))
        def prepare(model, layer, child, capture, aux):
            if capture:
                aux.append(child.state.residual.mean(1))
        executor._prepare_attention = prepare
        def attention(model, layer, child, capture, aux, **kwargs):
            begin, end = child.batch.tbo_parent_token_range
            rows = child.state.residual.shape[0]
            global_ids = torch.arange(begin, begin + rows * cp_size)
            child.global_ids = tbo.pack_cp_rank_order(global_ids, cp_size, rows)
            child.gathered = child.global_ids.float()[:, None]
            child.local = child.state.residual[:, 0]
            child.packet_layout = None
            child.ready = None
            child.ffn_residual = child.state.residual
            child.ffn_stats = (child.state.pre, child.state.pre, child.state.pre)
        executor._attention = attention
        executor._start_moe_gather = lambda child: None
        def scatter(out, wire):
            events.append(("scatter_rows", wire.shape[0]))
            out.copy_(wire.view(cp_size, -1, 1)[rank])
        executor.group = NS(reduce_scatter_tensor=scatter)
        layer = NS(hc_cfg=None, ffn_hc=None, mlp=NS(tp_size=cp_size))
        class MLP:
            tp_size = cp_size
            def __call__(self, value, *args, **kwargs):
                return value + 1000
        layer.mlp = MLP()
        model = NS(start_layer=0, layers=[layer], tail_writes_source_kv=source_boundary)
        aux = []
        with patch.object(tbo, "get_attn_backend", return_value=backend), \
             patch.object(tbo, "get_forward", return_value=NS(scoped=lambda **kwargs: nullcontext())), \
             patch.object(tbo, "forward_context", return_value=nullcontext()), \
             patch.object(torch.cuda, "current_stream", return_value=stream), \
             patch.object(torch.cuda, "stream", return_value=nullcontext()), \
             patch.object(torch.Tensor, "record_stream", return_value=None), \
             patch("sglang.srt.models.deepseek_v4._every_row_routed", return_value=nullcontext()), \
             patch("sglang.srt.models.deepseek_v4_mhc.HcState", FakeState), \
             patch("sglang.srt.models.deepseek_v4_mhc.run_moe_post",
                   side_effect=lambda hc, out, residual, **kwargs: FakeState(
                       residual + out[:, None], kwargs["precomputed"][0])):
            if cleanup_failure is not None:
                with pytest.raises(RuntimeError, match=cleanup_failure + " failure"):
                    executor.run_layers(model, None, batch, None, 1, True, aux, tail=tail)
                assert not backend.cuda_cp_tbo_tail_metadata_ready
                assert events[-1] == (cleanup_failure, not source_boundary)
                continue
            result = executor.run_layers(model, None, batch, None, 1, True, aux, tail=tail)
        assert events[-2:] == [("join", not source_boundary), ("window", not source_boundary)]
        if source_boundary:
            assert isinstance(result, FakeState)
            assert not backend.cuda_cp_tbo_tail_metadata_ready
            expected = torch.cat([child.ids for child in children]).float()
            torch.testing.assert_close(aux[0][:, 0], expected)
            assert result.residual.shape[0] == len(expected)
        else:
            assert isinstance(result, tbo.CPTBOReplayResult)
            assert result.tail is tail
            assert backend.cuda_cp_tbo_tail_metadata_ready
            expected = torch.tensor([row for row in global_tail if row % cp_size == rank]).float()
            torch.testing.assert_close(result.state.residual[:len(expected), 0, 0], expected * 2 + 1000)
            torch.testing.assert_close(aux[0][:len(expected), 0], expected)
            assert result.state.residual.shape[0] == len(expected) + tail.pad_rows
            assert not result.state.residual[len(expected):].any()
            assert not aux[0][len(expected):].any()
            for child in children:
                plan = child.replay_selection
                assert plan["rows"] * cp_size < (child.batch.tbo_parent_token_range[1] - child.batch.tbo_parent_token_range[0] + cp_size * cp_size)


@pytest.mark.parametrize("compact", [False, True])
def test_model_tail_consumes_compact_once_and_keeps_full_source_publication(compact):
    import ast
    from pathlib import Path
    from sglang.srt.models import deepseek_v4

    tree = ast.parse(Path(deepseek_v4.__file__).read_text())
    branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "tail is not None and i == self.late_layer_start")
    calls = []
    tail = NS(cp_metadata=object(), positions=torch.tensor([100, 200]),
              rows=lambda value: value[torch.tensor([1, 3])])
    class State:
        def take_rows(self, rows):
            calls.append("select")
            return self
    state = State()
    backend = NS(write_tail_source_kv=lambda **kwargs: calls.append(("source", kwargs["x"].shape[0])),
                 enter_late_layer_tail=lambda batch: calls.append("enter"))
    scope = dict(tail=tail, self=NS(late_layer_start=20, tail_writes_source_kv=not compact,
                                  layers={20: NS(self_attn=object(), attn_hc=None)}),
                 i=20, tbo_compact_tail=tail if compact else None, tail_in_graph=False,
                 attn_backend=backend, state=state, mhc=NS(combine=lambda *args: torch.zeros(8, 4)),
                 positions=torch.arange(8), forward_batch=NS(), input_ids=torch.arange(8),
                 input_ids_global=torch.arange(8), hash_ids=torch.arange(8),
                 get_moe_a2a_backend=lambda: NS(is_none=lambda: True),
                 _gather_late_cp_ids=lambda ids: ids)
    exec(compile(ast.Module(body=[branch], type_ignores=[]), deepseek_v4.__file__, "exec"), scope)
    assert scope["forward_batch"].dsv41_cp_tail_output
    if compact:
        assert calls == ["enter"]
    else:
        assert calls == [("source", 8), "enter", "select"]
    torch.testing.assert_close(scope["input_ids"], torch.tensor([1, 3]))
    torch.testing.assert_close(scope["positions"], tail.positions)


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_backend_tail_enter_preserves_published_native_metadata_and_exit_resets(cp_size):
    from sglang.srt.layers.attention import deepseek_v4_backend as backend_module

    executor, backend, children, batch, tail, _ = _compact_handoff_fixture(cp_size, cp_size - 1, [513, 511, 3])
    executor._publish_compact_replay(backend, children, batch, tail)
    candidate = backend.tail_forward_metadata.candidate_metadata
    before = {name: getattr(backend.tail_forward_metadata.core_attn_metadata, name).clone()
              for ratio in (1, 2) for name in (f"c{ratio}_sparse_page_indices", f"c{ratio}_sparse_raw_indices",
                                               f"c{ratio}_sparse_topk_lengths")}
    parent_metadata = backend.forward_metadata
    parent_cp = object()
    batch.attn_cp_metadata = parent_cp
    batch.global_num_token_non_padded_cpu = sum(batch.extend_seq_lens_cpu)
    tail.real_rows_count = None
    tail.cp_metadata.per_rank_actual_token = [len(tail.token_indices) + tail.pad_rows] * cp_size
    backend.tail_source_kv_layer_id = None
    backend.cuda_cp_tbo_compact = True
    with patch.object(backend_module, "get_local_dp_buffer_len", return_value=321), \
         patch.object(backend_module, "set_local_dp_buffer_len") as set_length:
        saved = backend_module.DeepseekV4AttnBackend.enter_late_layer_tail(backend, batch)
        assert backend.forward_metadata is backend.tail_forward_metadata
        assert backend.forward_metadata.candidate_metadata is candidate
        for name, values in before.items():
            torch.testing.assert_close(getattr(backend.forward_metadata.core_attn_metadata, name), values)
        assert batch.attn_cp_metadata is tail.cp_metadata
        backend_module.DeepseekV4AttnBackend.exit_late_layer_tail(backend, saved, batch)
        assert backend.forward_metadata is parent_metadata
        assert batch.attn_cp_metadata is parent_cp
        assert not backend.cuda_cp_tbo_tail_metadata_ready
        assert not backend.cuda_cp_tbo_compact
        assert set_length.call_args.args == (321,)


@pytest.mark.parametrize("failure", ["states", "plan", "prepare"])
def test_tbo_failure_clears_stale_tail_metadata_ready(failure):
    events = []
    stream = NS(wait_stream=lambda comm: events.append("join"))
    backend = NS(cuda_cp_tbo_tail_metadata_ready=True,
                 token_to_kv_pool=NS(request_window=NS(activate=lambda layout: events.append(layout))),
                 forward_metadata=NS(core_attn_metadata=NS(request_window_layout="parent")))
    executor = object.__new__(tbo.V41CPTBO)
    executor.comm = stream
    executor._states = MagicMock(side_effect=RuntimeError("states failure")) if failure == "states" else lambda *args: [NS(context=NS()), NS(context=NS())]
    executor._plan_replay_handoff = MagicMock(side_effect=RuntimeError("plan failure")) if failure == "plan" else lambda *args: None
    executor._prefetch_engram = lambda *args: None
    executor._prepare_attention = MagicMock(side_effect=RuntimeError("prepare failure"))
    with patch.object(tbo, "get_attn_backend", return_value=backend), \
         patch.object(tbo, "forward_context", return_value=nullcontext()), \
         patch.object(torch.cuda, "current_stream", return_value=stream), \
         pytest.raises(RuntimeError, match=failure + " failure"):
        executor.run_layers(NS(start_layer=0, layers=[NS()]), None, None, None, 1, False, [], tail=NS())
    assert not backend.cuda_cp_tbo_tail_metadata_ready
    assert events == ([] if failure == "states" else ["join", "parent"])


@pytest.mark.parametrize("cp_size", [2, 4, 8])
def test_eager_compact_tail_without_dspark_uses_tail_logits_and_never_full_gathers(cp_size):
    from contextlib import ExitStack
    from sglang.srt.layers.attention import deepseek_v4_backend as backend_module
    from sglang.srt.layers.cp import base as cp_base, interleave as cp_interleave, utils as cp_utils
    from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, CaptureHiddenMode
    from sglang.srt.model_executor.runner import eager_runner
    from sglang.srt.model_executor.runner import dsv41_cp_prefill

    lengths, total = [1025, 3], 1028
    indices = torch.cat([torch.arange(897, 1025), torch.arange(1025, 1028)])
    for rank in range(cp_size):
        parallel = NS(attn_cp_rank=rank, attn_cp_size=cp_size, attn_cp_group=None)
        rows = (total + cp_size * cp_size - 1) // (cp_size * cp_size) * cp_size
        full_cp = cp_interleave.InterleaveContextParallelMetadata(
            total_seq_lens=total, bs=2, per_rank_actual_token=[rows] * cp_size,
            per_rank_logical_token=[len(range(r, total, cp_size)) for r in range(cp_size)])
        batch = ForwardBatch(forward_mode=ForwardMode.EXTEND, batch_size=2,
            input_ids=torch.arange(total) + 17, req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor(lengths), out_cache_loc=torch.arange(total), seq_lens_sum=total)
        batch.positions = torch.cat([torch.arange(1025), torch.arange(3)])
        batch.extend_seq_lens_cpu = lengths
        batch.extend_seq_lens = torch.tensor(lengths, dtype=torch.int32)
        batch.extend_logprob_start_lens_cpu = lengths
        batch.capture_hidden_mode = CaptureHiddenMode.NULL
        batch.attn_cp_metadata = full_cp
        batch.dsv41_cp_tail_output = False
        with patch.object(backend_module, "get_parallel", return_value=parallel):
            layout = backend_module.DeepseekV4AttnBackend._late_layer_tail_cp_layout(None, batch, indices, [128, 3])
        tail = NS(cp_metadata=layout["cp_metadata"], global_token_indices=indices,
                  extend_seq_lens_cpu=[128, 3], extend_seq_lens=torch.tensor([128, 3], dtype=torch.int32))
        hidden = torch.arange(total).float()[:, None] + torch.arange(4).float()[None, :] / 4
        local_rows = max(len(indices[indices % cp_size == r]) for r in range(cp_size))
        shards = []
        for r in range(cp_size):
            selected = indices[indices % cp_size == r]
            payload = torch.zeros(local_rows, 4)
            payload[:len(selected)] = hidden[selected]
            shards.append(payload)
        class Body:
            late_layer_start = 20
            def __call__(self, ids, positions, forward_batch, **kwargs):
                assert forward_batch.attn_cp_metadata is full_cp
                forward_batch.dsv41_cp_tail_output = True
                return shards[rank], shards[rank] + 10000
        seen = {}
        def logits(ids, states, head, metadata, aux, **kwargs):
            seen.update(ids=ids, metadata=metadata, hidden=states, aux=aux, pre=kwargs["hidden_states_before_norm"])
            pruned = LogitsProcessor._get_pruned_states(None, states, None, None, metadata)[0]
            return LogitsProcessorOutput(next_token_logits=pruned, hidden_states=None)
        model = NS(model=Body(), capture_aux_hidden_states=False,
                   pp_group=NS(is_last_rank=True), lm_head=None, logits_processor=logits,
                   prepare_cp_inputs=lambda fb, **kwargs: (None, fb.positions, {}))
        runner = NS(model_runner=NS(model=model, attn_backend=NS(tail_forward_metadata=NS(late_layer_tail=tail))))
        transport_calls = []
        def transport(out, local):
            pre = len(transport_calls) == 1
            expected = [shard + 10000 if pre else shard.clone() for shard in shards]
            for r, payload in enumerate(expected):
                payload[len(indices[indices % cp_size == r]):].zero_()
            torch.testing.assert_close(local, expected[rank])
            out.copy_(torch.cat(expected))
            transport_calls.append(tuple(out.shape))
        with ExitStack() as stack:
            stack.enter_context(patch.object(eager_runner, "cp_shard_model_inputs",
                side_effect=lambda *args: nullcontext((None, batch.positions, batch.input_ids))))
            stack.enter_context(patch.object(dsv41_cp_prefill, "gather_cp_logits_inputs",
                side_effect=AssertionError("Compact output must not enter full-history gather")))
            stack.enter_context(patch.object(cp_utils, "is_cp_active", return_value=True))
            stack.enter_context(patch.object(cp_utils, "get_cp_strategy", return_value=cp_interleave.InterleaveCPStrategy(cp_size)))
            for module in (cp_base, cp_interleave, cp_utils):
                stack.enter_context(patch.object(module, "get_parallel", return_value=parallel))
            stack.enter_context(patch.object(cp_interleave, "use_symmetric_memory", side_effect=lambda *args, **kwargs: nullcontext()))
            stack.enter_context(patch.object(cp_interleave, "is_allocation_symmetric", return_value=False))
            stack.enter_context(patch.object(cp_interleave, "attn_cp_all_gather_into_tensor", side_effect=transport))
            stack.enter_context(patch.object(torch.cuda, "current_stream", return_value=None))
            output = eager_runner.EagerRunner._execute_extend_cp(runner, batch, {})
        assert transport_calls == [(cp_size * local_rows, 4)] * 2
        assert cp_size * local_rows < total
        assert batch.attn_cp_metadata is full_cp
        assert seen["aux"] is None
        assert output.hidden_states is None
        torch.testing.assert_close(seen["hidden"], hidden[indices])
        torch.testing.assert_close(seen["pre"], hidden[indices] + 10000)
        torch.testing.assert_close(seen["ids"], batch.input_ids[indices])
        assert seen["metadata"].extend_seq_lens_cpu == [128, 3]
        torch.testing.assert_close(output.next_token_logits, hidden[torch.tensor([1024, 1027])])
        torch.testing.assert_close(output.hidden_states_token_indices, indices)


def test_encoder_only_backend_and_dspark_consumers_do_not_read_decoder_tail():
    import inspect
    from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
    from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM

    assert "and build_decoder_tail" in inspect.getsource(
        DeepseekV4AttnBackend.init_forward_metadata
    )
    assert "and not forward_batch.encoder_swa_replay_encoder_only" in inspect.getsource(
        DeepseekV4ForCausalLM.forward
    )
