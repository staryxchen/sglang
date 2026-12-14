import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.conn import CommonKVBootstrapServer, PrefillServerInfo
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import setup_state_kv_args
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.dsv41_request_window import RequestWindow
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType


@pytest.mark.parametrize("seq_len", [1, 127, 128, 129, 255, 256, 257, 384, 511, 512, 513, 1024, 1025])
@pytest.mark.parametrize("capacity", [256, 512])
@pytest.mark.parametrize("decode_prefix", [0, 256])
def test_ring_transfer_matches_every_live_decoder_token(seq_len, capacity, decode_prefix):
    window = object.__new__(RequestWindow)
    window.capacity = capacity
    window.page_size = 256
    slot = 3
    source = window.transfer_tail_pages(slot, seq_len, decode_prefix=decode_prefix, window=128)
    first = max(decode_prefix, seq_len - 128)
    if seq_len <= decode_prefix:
        assert source == []
        return
    for pos in range(first, seq_len):
        page = source[pos // 256 - first // 256]
        src_loc = page * 256 + pos % 256
        assert src_loc == slot * capacity + pos % capacity


def make_target():
    target = object.__new__(DeepSeekV4TokenToKVPool)
    target.swa_kv_pool = None
    target.request_window = NS(state=NS(page_size=256, kv_buffer=[torch.zeros(4, 256, dtype=torch.uint8)]))
    target.swa_page_size = target.page_size = 256
    target.compression_ratios = [2, 1]
    target.compress_state_pools = [None]
    target.indexer_compress_state_pools = [None]
    target._unified_kv = False
    target.get_request_state_buf_infos = lambda: ([], [], [])
    return target


def test_pd_registers_target_window_state_without_paged_swa_or_workspace():
    target = make_target()
    buf = target.request_window.state.kv_buffer[0]
    with (
        patch("sglang.srt.mem_cache.deepseek_v4_memory_pool.get_disagg", return_value=NS(disaggregation_mode="prefill")),
        patch("sglang.srt.disaggregation.utils.get_disagg", return_value=NS(disaggregation_transfer_backend="mooncake")),
    ):
        assert target.get_state_buf_infos() == ([buf.data_ptr()], [buf.nbytes], [buf[0].nbytes])
        kv_args = KVArgs()
        setup_state_kv_args(kv_args, target)
    assert kv_args.state_types == [StateType.SWA]
    assert kv_args.state_data_ptrs == [[buf.data_ptr()]]
    assert target.swa_kv_pool is None


@pytest.mark.parametrize("mode", ["null", "decode"])
def test_request_window_is_not_registered_as_paged_swa_outside_prefill(mode):
    target = make_target()
    with patch("sglang.srt.mem_cache.deepseek_v4_memory_pool.get_disagg", return_value=NS(disaggregation_mode=mode)):
        assert target.get_state_buf_infos() == ([], [], [])


@pytest.mark.parametrize("radix", [False, True])
@pytest.mark.parametrize("seq_len", [127, 128, 129, 256, 257, 384, 513])
def test_decode_tail_allocation_uses_only_received_window(radix, seq_len):
    queue = object.__new__(DecodePreallocQueue)
    queue.scheduler = NS(sliding_window_size=128)
    queue.token_to_kv_pool_allocator = NS(page_size=256)
    queue._uses_swa_tail_prealloc = lambda: True
    with patch("sglang.srt.disaggregation.decode.get_disagg", return_value=NS(disaggregation_decode_enable_radix_cache=radix)):
        assert queue._swa_tail_len(seq_len, tail_only=True) == seq_len - max(0, seq_len - 128) // 256 * 256


def test_decode_full_prefix_lock_does_not_require_old_swa():
    queue = object.__new__(DecodePreallocQueue)
    tree = NS(
        empty_match_result=NS(last_device_node=0),
        match_full_device_prefix=MagicMock(return_value=(256, 7, 256)),
        collect_full_device_indices=MagicMock(return_value=torch.arange(256)),
    )
    queue.tree_cache = NS(tree_core=tree, lock=MagicMock(return_value="full-lock"))
    req = NS(origin_input_ids=list(range(1024)), extra_key=None, cache_salt="tenant-a", _compute_max_prefix_len=lambda n: n - 1)
    with patch("sglang.srt.disaggregation.decode.envs.SGLANG_RADIX_FORCE_MISS.get", return_value=False):
        match = queue._match_full_prefix_and_lock(req, 512)
    assert match.l1_prefix_len == 256
    assert match.decode_prefix_len == 256
    queue.tree_cache.lock.assert_called_once_with(7, skip_lock_components=(ComponentType.SWA,))
    assert req.lock == "full-lock"
    assert req.last_node == 7


def test_prefill_sends_distinct_target_ring_and_draft_paged_sources():
    target = make_target()
    target.sliding_window = 128
    target.request_window.transfer_tail_pages = MagicMock(return_value=[3, 3])
    sender = MagicMock()
    sender.get_max_transfer_tokens.return_value = None
    req = NS(
        start_send_idx=0, origin_input_ids=list(range(513)), extend_end=513,
        kv=NS(req_pool_idx=3), disagg_decode_prefix_len=0, disagg_kv_sender=sender,
        rid="image-pd",
    )
    req_to_token = torch.arange(4096).reshape(8, 512)
    req_to_token = torch.cat([req_to_token, torch.arange(8)[:, None] + 4096], dim=1)
    scheduler = NS(
        token_to_kv_pool_allocator=NS(
            page_size=256, get_kvcache=lambda: target,
            translate_swa_indices_for_transfer=lambda ids: ids + 256,
            translate_kv_indices_for_transfer=lambda ids: ids,
        ),
        req_to_token_pool=NS(req_to_token=req_to_token),
        sliding_window_size=128, enable_staging=False,
        disagg_prefill_pending_chunk_rids=set(),
        disagg_metadata_buffers=NS(set_buf=MagicMock()),
        disagg_prefill_bootstrap_queue=NS(kv_manager=NS(kv_args=NS(state_types=[StateType.SWA, StateType.SWA]))),
    )
    SchedulerDisaggregationPrefillMixin._send_kv_chunk(scheduler, req, last_chunk=True)
    target.request_window.transfer_tail_pages.assert_called_once_with(3, 513, decode_prefix=0, window=128)
    states = sender.send.call_args.args[1]
    np.testing.assert_array_equal(states[0], [3, 3])
    assert not np.array_equal(states[0], states[1])


def bootstrap_server():
    server = object.__new__(CommonKVBootstrapServer)
    for field in (
        "attn_tp_size", "attn_cp_size", "dp_size", "pp_size", "page_size", "kv_cache_dtype",
        "dsv41_spec_layout", "follow_bootstrap_room", "enable_dsa_cache_layer_split", "prefill_http_port",
    ):
        setattr(server, field, None)
    server.dsv41_swa_tail_only = False
    server.decode_allocation_policy = "early"
    server._registered_count = 0
    server.prefill_port_table = {}
    server.lock = asyncio.Lock()
    return server


def registration(cp_rank=0, tail_only=True):
    return dict(
        attn_tp_size=1, attn_tp_rank=0, attn_cp_size=2, attn_cp_rank=cp_rank,
        attn_dp_size=1, attn_dp_rank=0, pp_size=1, pp_rank=0,
        system_dp_size=1, system_dp_rank=0, rank_ip="test-host", rank_port=1234,
        page_size=256, kv_cache_dtype="fp8_e4m3", dsv41_swa_tail_only=tail_only,
    )


def test_bootstrap_preserves_capability_and_rejects_inconsistent_ranks():
    async def run():
        server = bootstrap_server()
        response = await server._handle_route_put(NS(json=AsyncMock(return_value=registration())))
        assert response.status == 200
        response = await server._handle_route_put(NS(json=AsyncMock(return_value=registration(1, False))))
        assert response.status == 400
        assert server._registered_count == 1
        assert server.dsv41_swa_tail_only is True
        response = await server._handle_route_put(NS(json=AsyncMock(return_value=registration(1))))
        assert response.status == 200
        query = NS(query={k: "-1" for k in ("prefill_dp_rank", "prefill_cp_rank", "target_tp_rank", "target_pp_rank")})
        response = await server._handle_route_get(query)
        info = PrefillServerInfo(**json.loads(response.text))
        assert info.dsv41_swa_tail_only is True
        assert info.attn_cp_size == 2
    asyncio.run(run())


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_bootstrap_tail_only_capability_must_be_boolean(value):
    server = bootstrap_server()
    response = asyncio.run(server._handle_route_put(NS(json=AsyncMock(return_value=registration(tail_only=value)))))
    assert response.status == 400
    assert server._registered_count == 0


@pytest.mark.parametrize("rejection", [None, "checksum", "physical64", "flexkv", "hicache", "no_swa"])
def test_decode_rejects_incompatible_tail_only_receivers(rejection):
    import ast
    import inspect
    import textwrap
    from sglang.srt.disaggregation.common.conn import CommonKVManager

    tree = ast.parse(textwrap.dedent(inspect.getsource(CommonKVManager.try_ensure_parallel_info)))
    block = next(n for n in tree.body[0].body if isinstance(n, ast.If) and ast.unparse(n.test) == "info.dsv41_swa_tail_only")
    manager = NS(
        is_dsv4_backend=True,
        server_args=NS(enable_flexkv=rejection == "flexkv", radix_cache_backend="default"),
        kv_args=NS(page_size=256, state_types=[] if rejection == "no_swa" else [StateType.SWA]),
    )
    namespace = dict(
        self=manager, info=NS(dsv41_swa_tail_only=True), StateType=StateType,
        get_disagg=lambda: NS(disaggregation_enable_kv_checksum=rejection == "checksum", disaggregation_decode_enable_radix_cache=True),
        get_memory=lambda: NS(enable_hierarchical_cache=rejection == "hicache"),
        get_platform=lambda: NS(is_sm120=True),
        envs=NS(SGLANG_OPT_SM120_DIRECT_SWA_KV=NS(get=lambda: rejection == "physical64")),
    )
    code = compile(ast.Module(body=[block], type_ignores=[]), "receiver_guard", "exec")
    if rejection:
        with pytest.raises(RuntimeError):
            exec(code, namespace)
    else:
        exec(code, namespace)


def test_request_state_fence_precedes_prealloc_and_rdma_publication():
    import inspect

    source = inspect.getsource(DecodePreallocQueue.pop_preallocated)
    fence = source.index("self.scheduler.schedule_stream.wait_stream")
    allocate = source.index("dst_kv_indices = self._pre_alloc(")
    publish = source.index("self._send_kv_metadata(")
    assert fence < allocate < publish
