from types import SimpleNamespace
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.mem_cache.storage.flexkv.flexkv_hybrid_radix_cache import (
    FlexKVHybridRadixCache,
)


def test_match_prefix_pp_full_l1_hit_still_calls_lookup_kv():
    """Under PP, PP0 with a full L1 hit must still call lookup_kv (all-False mask) so PP1 never hangs."""
    cache = FlexKVHybridRadixCache.__new__(FlexKVHybridRadixCache)
    cache.disable = False
    cache.page_size = 256
    cache._mamba = None
    cache._load_markers = {}
    cache._restore_leases = {}

    lookup_calls = []

    class _FakeConnector:
        _sync_ctx = SimpleNamespace(is_pp_active=True, needs_sync_without_pp=False)

        def agree_device_prefix_match(self, local_len, swa_branch, full_len, *, rid):
            return local_len, swa_branch, full_len

        def lookup_kv(self, token_ids, token_mask, **kwargs):
            lookup_calls.append((list(token_ids), token_mask.clone()))
            return -1, 0

    class _FakeInner:
        def supports_swa(self):
            return False

        def match_prefix(self, params):
            return SimpleNamespace(
                device_prefix_len=512,
                swa_branching_seqlen=None,
                full_kv_hit_length=512,
                last_device_node="node",
                mamba_branching_seqlen=None,
                _replace=lambda **kw: SimpleNamespace(
                    device_prefix_len=kw.get("device_prefix_len", 512),
                    swa_branching_seqlen=kw.get("swa_branching_seqlen", None),
                    full_kv_hit_length=kw.get("full_kv_hit_length", 512),
                    last_device_node="node",
                    mamba_branching_seqlen=kw.get("mamba_branching_seqlen", None),
                ),
            )

    cache.flexkv_connector = _FakeConnector()
    cache._inner_cache = _FakeInner()
    cache._match_token_snapshot = lambda req, key: [7] * 512

    key = SimpleNamespace(
        extra_key=None,
        cache_salt=None,
        page_aligned_view=lambda ps: SimpleNamespace(extra_key=None, cache_salt=None),
    )
    req = SimpleNamespace(
        rid="req-1",
        cache_request_handle=SimpleNamespace(rid="req-1", attempt_id=0),
        kv=SimpleNamespace(),
    )
    params = SimpleNamespace(key=key, req=req)

    res = cache.match_prefix(params)
    assert res.device_prefix_len == 512
    assert len(lookup_calls) == 1
    assert not lookup_calls[0][1].any().item()


def test_pp_sticky_consensus_release_finalizes_on_later_tick():
    """A req left in inflight_queue due to transient poll after PP release consensus must finalize later."""
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin

    finished_rids = []

    class _FakeScheduler(SchedulerDisaggregationPrefillMixin):
        def __init__(self):
            self.scheduler_stage_metrics = None
            self.attn_cp_cpu_group = None
            self.attn_tp_cpu_group = None
            self.disagg_prefill_inflight_queue = []
            self.tree_cache = SimpleNamespace(
                finish=lambda handle, outcome: finished_rids.append(handle)
            )
            self.req_to_metadata_buffer_idx_allocator = None
            self.waiting_queue = []
            self.disagg_prefill_bootstrap_queue = SimpleNamespace(queue=[])
            self.req_to_token_pool = SimpleNamespace(
                available_size=lambda: 10, free=lambda idx: None
            )
            self.enable_metrics = False
            self.output_streamer = SimpleNamespace(stream_output=lambda *a, **kw: None)
            self.batch_result_processor = SimpleNamespace(
                _maybe_collect_routed_experts=lambda req: None
            )

        def poll_and_all_reduce(self, reqs):
            return list(self._polls)

        def _record_prefill_transfer_done(self, req):
            pass

    sched = _FakeScheduler()
    req = SimpleNamespace(
        rid="req-sticky",
        pending_bootstrap=False,
        return_routed_experts=False,
        finished_reason=None,
        cache_request_handle="handle-sticky",
        metadata_buffer_index=-1,
        req_pool_idx=0,
        kv_committed_len=0,
        prefix_indices=torch.empty(0, dtype=torch.int64),
        last_node=None,
        disagg_kv_sender=SimpleNamespace(
            clear=lambda: None,
            get_transfer_metric=lambda: None,
        ),
        bootstrap_host="localhost",
        return_logprob=False,
        time_stats=SimpleNamespace(
            prefill_transfer_end_time=0.0,
            set_prefill_kv_transfer_finish_time=lambda: None,
            set_completion_time=lambda: None,
            compute_and_observe_kv_transfer_metrics=lambda m: None,
        ),
    )
    sched.disagg_prefill_inflight_queue = [req]

    # Patch release_kv_cache & maybe_release_metadata_buffer locally for isolated unit check
    import sglang.srt.disaggregation.prefill as prefill_mod

    orig_release = prefill_mod.release_kv_cache
    orig_meta = prefill_mod.maybe_release_metadata_buffer
    orig_parallel = prefill_mod.get_parallel
    orig_poll = prefill_mod.poll_and_all_reduce_attn_cp_tp_group
    try:
        prefill_mod.release_kv_cache = lambda *a, **kw: None
        prefill_mod.maybe_release_metadata_buffer = lambda *a, **kw: None
        prefill_mod.get_parallel = lambda: SimpleNamespace(pp_rank=1)
        prefill_mod.poll_and_all_reduce_attn_cp_tp_group = (
            lambda *a, **kw: list(sched._polls) + [1] * len(sched._polls)
        )

        # Tick 1: PP0 sent req-sticky in rids_to_check, but PP1 local poll is still Transferring.
        sched._polls = [KVPoll.Transferring]
        done1 = sched.process_disagg_prefill_inflight_queue(rids_to_check={"req-sticky"})
        assert done1 == []
        assert len(sched.disagg_prefill_inflight_queue) == 1
        assert "req-sticky" in sched._pp_consensus_released_rids

        # Tick 2: PP0 already dropped req-sticky (rids_to_check=set()), PP1 poll turns Success.
        sched._polls = [KVPoll.Success]
        done2 = sched.process_disagg_prefill_inflight_queue(rids_to_check=set())
        assert len(done2) == 1 and done2[0].rid == "req-sticky"
        assert sched.disagg_prefill_inflight_queue == []
        assert "req-sticky" not in sched._pp_consensus_released_rids
        assert finished_rids == ["handle-sticky"]
    finally:
        prefill_mod.release_kv_cache = orig_release
        prefill_mod.maybe_release_metadata_buffer = orig_meta
        prefill_mod.get_parallel = orig_parallel
        prefill_mod.poll_and_all_reduce_attn_cp_tp_group = orig_poll


def test_split_tensor_dict_moves_nested_tensors_to_cpu():
    """Nested tensors (e.g. list[Tensor] for PP logprobs) must be moved to CPU before pickling."""
    from sglang.srt.distributed.parallel_state import _split_tensor_dict

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cpu(self):
            return False

        def detach(self):
            return self

        def cpu(self):
            return torch.tensor([1.0, 2.0])

    nested = _FakeCudaTensor._make_subclass(torch.Tensor, torch.tensor([1.0, 2.0]))
    top = torch.tensor([3.0])
    metadata_list, tensor_list = _split_tensor_dict(
        {
            "top": top,
            "next_token_top_logprobs_val": [nested],
            "plain": ["ok", 42],
        }
    )
    assert len(tensor_list) == 1
    meta_map = dict(metadata_list)
    assert isinstance(meta_map["next_token_top_logprobs_val"], list)
    assert meta_map["next_token_top_logprobs_val"][0].is_cpu
    assert meta_map["plain"] == ["ok", 42]
