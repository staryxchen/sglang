"""FlexKV adapter for SGLang's component-based hybrid radix cache."""

from __future__ import annotations

import logging
import os
import threading
import time
from array import array
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np
import torch
from flexkv.integration.sglang.connector import (
    FlexKVConnector,
    FlexKVHostReleaseShim,
)

from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocator.base import device_scalars_int64
from sglang.srt.mem_cache.allocator.cpu_owned_pages import (
    clone_kv_slots,
    concat_kv_slots,
)
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.hisparse import (
    DeepSeekV4HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    CacheRequestHandle,
    DecLockRefParams,
    EvictParams,
    EvictResult,
    IncLockRefResult,
    InitLoadBackParams,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.flexkv.flexkv_cache_lifecycle import (
    PROF,
    SKIP_STORE,
    SKIP_STORE_VALIDATE,
    FlexKVCacheLifecycleMixin,
    _namespace_kwargs,
    _request_key,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


@contextmanager
def _null_stage(name: str):
    """Stand-in for the restore stage timer when no caller is collecting."""
    yield


@dataclass
class _LoadMarker:
    device_length: int
    mamba_branching_seqlen: Optional[int] = None


@dataclass
class _MambaRestore:
    # Separate from the KV lease: only the Mamba allocator may free this slot.
    req: Any
    slot: torch.Tensor
    marker: _LoadMarker
    cancelled: bool = False
    failed: bool = False
    adopted: bool = False
    layerwise_sealed: bool = False
    previous_slot: Optional[torch.Tensor] = None


@dataclass
class _StoreRequest:
    store_key: str
    sglang_req_id: str
    token_ids: np.ndarray
    kv_indices: torch.Tensor
    namespace: Optional[list[str]] = None
    swa_indices: Optional[torch.Tensor] = None
    producer_event: Optional[torch.cuda.Event] = None
    cpu_indices: Optional[torch.Tensor] = None
    cpu_swa_indices: Optional[torch.Tensor] = None
    ready_event: Optional[torch.cuda.Event] = None
    state_slot: Optional[int] = None
    mamba_request_finished: Optional[bool] = None
    mamba_request_finished: Optional[bool] = None


def _mamba_state_groups(mamba_pool) -> list[dict[str, Any]]:
    """Keep every temporal/conv tensor's actual dtype and physical slot axis."""
    groups = {}
    for field, view, _, layer_id in mamba_pool._iter_transfer_state_entries():
        if field not in ("temporal", "conv"):
            raise NotImplementedError(f"FlexKV does not support Mamba state {field!r}")
        key = (field, view.untyped_storage().data_ptr())
        group = groups.setdefault(
            key, {"name": f"{field}{len(groups)}", "buffers": [], "layer_ids": []}
        )
        group["buffers"].append(view)
        group["layer_ids"].append(int(layer_id))
    if not groups:
        raise ValueError("FlexKV Mamba requires nonempty state buffers")
    return list(groups.values())


@dataclass
class _StoreAdmission:
    handle: Any
    requests: list[_StoreRequest]


class _FlexKVHybridLayerConsumerHook:
    """Delivers a batch's layerwise slot to the forward that will read it.

    Duck-typed to what sglang calls on it: ``set_consumer(index)``, from
    ``TpModelWorker.forward_batch_generation``.
    """

    __slots__ = ("_cache",)

    def __init__(self, cache: "FlexKVHybridRadixCache") -> None:
        self._cache = cache

    def set_consumer(self, index: int) -> None:
        self._cache.set_layerwise_consumer(index)


class FlexKVHybridRadixCache(FlexKVCacheLifecycleMixin, BasePrefixCache):
    """Compose FlexKV I/O with an existing hybrid radix implementation.

    The inner cache remains the sole owner of radix/SWA bookkeeping. FlexKV
    only restores request-owned slots; the normal checkpoint path then
    inserts those slots with the same component semantics as fresh prefill.
    Stores retain their source receipts and mapping snapshots through queued
    D2H, asynchronous CPU reservation, and actual transfer completion.
    """

    # FlexKV mounts one SWA slot per radix node, so a turn contributes a single
    # snapshot at its end. A later request whose prefix stops mid-turn finds no
    # SWA there, and a full-KV hit without one is dropped whole. Storing every N
    # pages of prefill puts snapshots on a grid instead; 0 keeps turn-end only.
    # Declared here so __getattr__ never forwards it to the inner cache.
    _swa_grid_tokens: int = 0
    _target_uses_request_window: bool = False
    _rebuild_draft_swa: bool = False
    final_only_prefill_publish: bool = False
    _cpu_restore_allocator = None
    _cpu_owned_pages = None
    _restore_forward_stream = None
    _restore_reuse_events: tuple = ()
    _batch_restore_mappings: bool = False
    _mamba: Any = None

    @staticmethod
    def _final_only_prefill_publish_enabled(inner_cache, kvcache, server_args, params):
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        return bool(
            envs.SGLANG_DSV41_ENCODER_REPLAY_PREFILL_OPT.get()
            and isinstance(inner_cache, UnifiedRadixCache)
            and not inner_cache.disable
            and set(inner_cache.components) == {ComponentType.FULL}
            and not inner_cache.enable_session_radix_cache
            and getattr(kvcache, "request_window", None) is not None
            and getattr(kvcache, "swa_kv_pool", None) is None
            and getattr(server_args, "enable_encoder_swa_bounded_replay", False)
            and getattr(server_args, "disaggregation_mode", None) == "prefill"
            and getattr(server_args, "disaggregation_transfer_backend", None)
            in ("fake", "mooncake")
            and getattr(server_args, "pp_size", None) == 1
            and getattr(server_args, "speculative_algorithm", None) is None
            and not params.is_eagle
        )

    def __init__(
        self,
        *,
        params: CacheInitParams,
        inner_cache: BasePrefixCache,
        model_config: Optional[ModelConfig],
        server_args: ServerArgs,
        tp_rank: int,
        dp_rank: Optional[int],
        pp_rank: int,
        attn_cp_rank: int,
        tp_group: Any = None,
        pp_group: Any = None,
        attn_tp_group: Any = None,
        attn_cp_group: Any = None,
    ) -> None:
        self._inner_cache = inner_cache
        self.req_to_token_pool = inner_cache.req_to_token_pool
        self.token_to_kv_pool_allocator = inner_cache.token_to_kv_pool_allocator
        self.page_size = inner_cache.page_size
        self.is_eagle = bool(params.is_eagle)
        self.disable = inner_cache.disable
        self.device = inner_cache.device

        kvcache = self.token_to_kv_pool_allocator.get_kvcache()
        self._target_uses_request_window = (
            getattr(kvcache, "request_window", None) is not None
            and getattr(kvcache, "swa_kv_pool", None) is None
        )
        self._rebuild_draft_swa = (
            self._target_uses_request_window
            and getattr(server_args, "speculative_algorithm", None) == "DSPARK"
        )
        self.final_only_prefill_publish = self._final_only_prefill_publish_enabled(
            inner_cache, kvcache, server_args, params
        )
        if isinstance(
            self.token_to_kv_pool_allocator,
            DeepSeekV4HiSparseTokenToKVPoolAllocator,
        ):
            raise NotImplementedError(
                "FlexKV does not support the independent DSv4 HiSparse "
                "device-page mapping yet"
            )
        self._mamba = None
        self._mamba_restores: dict[int, _MambaRestore] = {}
        state_kwargs = {}
        if ComponentType.MAMBA in getattr(inner_cache, "components", {}):
            self._mamba = self._init_mamba_state(inner_cache, kvcache, server_args)
            state_kwargs = dict(
                state_groups=_mamba_state_groups(kvcache.mamba_pool),
                attention_layer_ids=list(kvcache.full_attention_layer_id_mapping),
            )
        self.flexkv_connector = FlexKVConnector(
            sgl_model_config=model_config,
            server_args=server_args,
            page_size=self.page_size,
            kvcache=kvcache,
            tp_rank=tp_rank,
            dp_rank=dp_rank,
            pp_rank=pp_rank,
            attn_cp_rank=attn_cp_rank,
            pp_group=pp_group,
            attn_tp_group=attn_tp_group if attn_tp_group is not None else tp_group,
            attn_cp_group=attn_cp_group,
            **state_kwargs,
        )
        if self._mamba is not None:
            if not self.flexkv_connector.has_mamba:
                raise NotImplementedError(
                    "FlexKV Mamba needs registered state transfer"
                )
            block_size = self.flexkv_connector.cache_config.tokens_per_block
            if self._mamba.mamba_checkpoint_grid % block_size:
                raise ValueError(
                    "Mamba checkpoint grid must be a multiple of FlexKV block size"
                )
        if self.flexkv_connector.enable_layerwise:
            self.flexkv_connector.register_layer_transfer_counter(kvcache)

        # Same hook HiCache uses: scheduler.release_host_resources → destroy().
        self.token_to_kv_pool_host = FlexKVHostReleaseShim(self.flexkv_connector)

        self._load_markers: dict[str, _LoadMarker] = {}
        self._absent_last_loc: Optional[torch.Tensor] = None
        self._init_restore_state()
        connector = self.flexkv_connector
        self._batch_restore_mappings = bool(
            connector.enable_layerwise
            and getattr(connector, "validates_batched_restore_destinations", False)
            and getattr(connector, "_batch_mapping_snapshots", False)
            and not connector._sync_ctx.should_send_slot_mapping_to_remote
            and os.getenv("FLEXKV_BATCH_LAYERWISE_RESTORE", "1") == "1"
        )
        sync_ctx = connector._sync_ctx
        if self._mamba is not None:
            if sync_ctx.needs_sync_without_pp:
                self._batch_restore_mappings = bool(
                    sync_ctx.all_reduce_min(int(self._batch_restore_mappings), skip_pp=True)
                )
        elif sync_ctx.needs_sync:
            self._batch_restore_mappings = bool(
                sync_ctx.all_reduce_min(int(self._batch_restore_mappings))
            )
        self._pending_layerwise_restore_rids: list[str] = []
        self._inflight_store_nodes: dict[str, tuple[Any, DecLockRefParams]] = {}
        self._init_store_state()
        self._install_store_move_gate()
        self._store_generation = 0
        # Mapping preparation is asynchronous on every rank; the scheduler
        # submits only the common ready prefix, never from a worker thread.
        self._node_lock = threading.Lock()

        self._swa_grid_tokens = (
            envs.SGLANG_FLEXKV_SWA_GRID_PAGES.get() * self.page_size
            if self._flexkv_stores_swa
            else 0
        )
        self._swa_branch_snapshot = (
            envs.SGLANG_FLEXKV_SWA_BRANCH_SNAPSHOT.get() and self._flexkv_stores_swa
        )
        self._configure_prefetch_window()

    @staticmethod
    def _init_mamba_state(inner_cache, kvcache, server_args):
        from sglang.srt.arg_groups.overrides import resolving_view
        from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent

        server_args = resolving_view(server_args)
        if getattr(server_args, "dllm_algorithm", None) is not None:
            # Unlike the normal scheduler, DLLM does not seal deferred restores
            # before collecting request state indices and pending COW metadata.
            raise NotImplementedError("FlexKV Mamba does not support DLLM scheduling")
        mamba = inner_cache.components.get(ComponentType.MAMBA)
        if not isinstance(mamba, MambaComponent) or set(inner_cache.components) != {
            ComponentType.FULL, ComponentType.MAMBA
        }:
            raise NotImplementedError("FlexKV supports only FULL + MambaComponent")
        if inner_cache.disable or not inner_cache.enable_mamba_extra_buffer:
            raise NotImplementedError("FlexKV Mamba requires radix cache and extra_buffer")
        if mamba.int8_ckpt_pool is not None:
            raise NotImplementedError("FlexKV does not support int8 Mamba checkpoints")
        if getattr(mamba, "_mamba_pool_host", None) is not None:
            raise NotImplementedError("FlexKV does not support host-only Mamba checkpoints")
        if not hasattr(kvcache, "mamba_pool") or not getattr(
            kvcache, "full_attention_layer_id_mapping", None
        ):
            raise NotImplementedError("FlexKV Mamba requires a HybridLinearKVPool with FULL layers")
        pool = kvcache.mamba_pool
        if getattr(pool, "replayssm_write_pos", None) is not None:
            raise NotImplementedError("FlexKV does not support ReplaySSM")
        if getattr(pool, "_slot_siblings", ()):
            raise NotImplementedError("FlexKV does not support additional Mamba slot states")
        if getattr(inner_cache, "enable_session_radix_cache", False):
            raise NotImplementedError("FlexKV Mamba does not support session radix cache")
        if getattr(server_args, "speculative_algorithm", None) is not None or getattr(
            server_args, "disaggregation_mode", "null"
        ) not in (None, "null", "prefill"):
            raise NotImplementedError("FlexKV Mamba does not support speculative decoding or PD decode")
        if getattr(server_args, "attn_cp_size", 1) != 1 or (
            getattr(server_args, "pp_size", 1) != 1
            and getattr(server_args, "nnodes", 1) != 1
        ):
            raise NotImplementedError("FlexKV Mamba currently supports single-node TP/PP only, not CP or multi-node PP")
        return mamba

    def _physical_state_slot(self, slot: torch.Tensor) -> int:
        physical = self.req_to_token_pool.translate_mamba_indices(slot.reshape(-1))
        if physical.numel() != 1:
            raise ValueError("FlexKV requires exactly one Mamba checkpoint slot")
        return int(physical[0].item())

    def _alloc_mamba_restore(self) -> Optional[torch.Tensor]:
        allocator = self.req_to_token_pool.mamba_allocator
        slot = allocator.alloc(1)
        if slot is None:
            self._inner_cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
            slot = allocator.alloc(1)
        return slot

    def _adopt_mamba_restore(self, restore: _MambaRestore) -> None:
        if restore.adopted or restore.cancelled:
            return
        req = restore.req
        previous = req.kv.mamba_pool_idx
        row = req.kv.req_pool_idx
        if row is not None:
            self.req_to_token_pool.req_index_to_mamba_index_mapping[row] = restore.slot[0]
        # Keep the replaced binding alive until the same DMA lease is settled.
        restore.previous_slot = previous
        req.kv.mamba_pool_idx = restore.slot[0]
        req.kv.mamba_cow_src_index = None
        req.kv.mamba_needs_clear = False
        restore.adopted = True

    def _finish_mamba_restore(self, generation: int, *, success: bool) -> None:
        # Only a completion fence (or no DMA submission) permits ledger release.
        restores = self.__dict__.get("_mamba_restores", {})
        restore = restores.get(generation)
        if restore is None:
            return
        if not restore.adopted:
            if success and not restore.cancelled:
                self._adopt_mamba_restore(restore)
            else:
                self.req_to_token_pool.mamba_allocator.free(restore.slot)
                restore.req.mamba_branching_seqlen = restore.marker.mamba_branching_seqlen
        if restore.previous_slot is not None:
            self.req_to_token_pool.mamba_allocator.free(restore.previous_slot.reshape(-1))
        # An adopted destination is request-owned, including on abort/reset.
        del restores[generation]

    def _free_mamba_restores(self) -> None:
        # The caller has fenced connector.reset; do not use request fields as
        # an ownership ledger, since an aborted request may already be released.
        for generation in list(self.__dict__.get("_mamba_restores", {})):
            self._finish_mamba_restore(generation, success=False)

    def _require_mamba_restore_complete(self, req: Req) -> None:
        for generation, restore in list(self.__dict__.get("_mamba_restores", {}).items()):
            if restore.req is not req:
                continue
            ready = not restore.failed and restore.layerwise_sealed
            if self.flexkv_connector.enable_layerwise:
                ready = self.flexkv_connector.sync_load_ready(ready)
            if not ready:
                raise RuntimeError(
                    "FlexKV Mamba restore must complete before checkpoint or row release; "
                    "seal deferred restores or reset first"
                )
            self.flexkv_connector.wait_layerwise_load(_request_key(req.cache_request_handle))
            self._finish_mamba_restore(generation, success=True)

    def _init_store_state(self) -> None:
        # Own preparations here until copy enqueue succeeds, including failures
        # before store_stream has acquired the producer-event dependency.
        self._pending_store_launches: dict[str, _StoreRequest] = {}
        self._pending_store_copies: dict[str, _StoreRequest] = {}
        self._pending_store_admission: Optional[_StoreAdmission] = None
        self._inflight_store_requests: dict[str, _StoreRequest] = {}
        self._store_submission_failed = False
        self.store_stream = (
            torch.cuda.Stream() if torch.device(self.device).type == "cuda" else None
        )

    def _install_store_move_gate(self) -> None:
        allocator = self.token_to_kv_pool_allocator
        install = getattr(allocator, "set_host_transfer_move_gate", None)
        if install is None:
            return
        # Unified pools can move physical SWA pages without evicting radix
        # nodes. Compose with every existing member gate instead of replacing
        # another transfer owner's protection.
        previous = tuple(
            member.host_transfer_move_gate
            for member in allocator._move_gate_targets()
            if member.host_transfer_move_gate is not None
        )

        def moves_allowed():
            return self._host_transfer_moves_allowed() and all(
                gate() for gate in previous
            )

        install(moves_allowed)

    def _host_transfer_moves_allowed(self) -> bool:
        # This receipt ledger covers queued, staged, awaiting-admission, and
        # launched stores, including uncertain failures retained until reset.
        return not (
            self._inflight_store_nodes
            or self._restore_leases
            or self._aborted_restore_leases
            or self.__dict__.get("_mamba_restores")
        )

    def reset(self) -> None:
        # Fence local snapshots before connector.reset quiesces pending CPU
        # reservations and native DMA. Only then may source receipts, mapping
        # buffers, and the inner cache's source/destination slots be released.
        self._fence_store_preparation()
        self.flexkv_connector.reset()
        self._release_all_store_locks()
        self._free_mamba_restores()
        self._free_uncommitted_restores()
        self._pending_layerwise_restore_rids = []
        self._restore_reuse_events = ()
        self._inner_cache.reset()
        self._load_markers.clear()
        if self.flexkv_prefetch_window is not None:
            self.flexkv_prefetch_window.reset()
        if self.cpu_prefix_probe is not None:
            self.cpu_prefix_probe.reset()

    def release_host_resources(self) -> None:
        self._fence_store_preparation()
        self.flexkv_connector.reset()
        self._release_all_store_locks()
        self._free_mamba_restores()
        self._free_uncommitted_restores()
        self._load_markers.clear()
        self.token_to_kv_pool_host.destroy()
        # BasePrefixCache defines this hook, so __getattr__ never forwards it.
        self._inner_cache.release_host_resources()

    def shutdown(self) -> None:
        # Legacy alias; graceful exit goes through release_host_resources().
        self.release_host_resources()

    def _fence_store_preparation(self) -> None:
        # Failed preparation can precede store_stream's producer wait. Fence
        # its producer explicitly; successful copies carry that dependency on
        # store_stream. Neither stream is necessarily owned by the connector.
        for pending in self._pending_store_launches.values():
            if pending.producer_event is not None:
                pending.producer_event.synchronize()
        if self.store_stream is not None:
            self.store_stream.synchronize()

    def _release_store_lock(self, store_key: str) -> None:
        tracked = self._inflight_store_nodes.pop(store_key, None)
        if tracked is not None:
            node, dec_params = tracked
            self._inner_cache.dec_lock_ref(node, dec_params)

    def _release_all_store_locks(self) -> None:
        # Call only after both preparation and actual connector DMA are fenced.
        for store_key in list(self._inflight_store_nodes):
            self._release_store_lock(store_key)
        self._pending_store_launches.clear()
        self._pending_store_copies.clear()
        self._pending_store_admission = None
        self._inflight_store_requests.clear()
        self._store_submission_failed = False

    def _req_prefix_length(self, req: Req) -> int:
        return int(req.prefix_len)

    def path_device_indices(self, node: Any) -> torch.Tensor:
        # BasePrefixCache defines this, so __getattr__ cannot forward it.
        return self._inner_cache.path_device_indices(node)

    def prefix_device_indices(self, req: Req) -> torch.Tensor:
        """Tree path plus request-owned FlexKV restore slots not yet checkpointed.

        Hybrid restore keeps host/storage hits on ``pending_restore_slots`` until
        the normal checkpoint inserts them. ``alloc_for_extend`` reads this
        method before that insert, so the path alone is shorter than
        ``req.prefix_len`` on a pure L3 hit (same pattern as LMCache).
        """
        if self.final_only_prefill_publish and req.kv.holds_kv:
            self._validate_restore_lease(req)
            row = self.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
            return clone_kv_slots(
                row[: req.prefix_len], self.req_to_token_pool, dtype=torch.int64
            )
        path = self._inner_cache.path_device_indices(req.last_node)
        pending = getattr(req, "pending_restore_slots", None)
        if pending is None or pending.numel() == 0:
            assert len(path) >= req.prefix_len, (req.rid, len(path), req.prefix_len)
            return path[: req.prefix_len]

        # After load-back, cache_protected_len is the pre-restore device match.
        # Truncate so we never double-count tree slots against pending.
        if getattr(req, "_flexkv_uncached_restore", False):
            tree_len = int(getattr(req.kv, "cache_protected_len", 0) or 0)
            path = path[:tree_len]

        metadata = getattr(self.req_to_token_pool, "_cpu_kv_slots", None)
        if metadata is not None:
            pending = clone_kv_slots(pending, self.req_to_token_pool, dtype=torch.int64)
        else:
            pending = pending.to(dtype=torch.int64)
        if path.numel() == 0:
            indices = pending
        else:
            if pending.device != path.device:
                if metadata is not None:
                    pending = metadata.upload(metadata.host(pending), path.device)
                else:
                    pending = pending.to(device=path.device)
            indices = concat_kv_slots([path, pending], self.req_to_token_pool)
        assert len(indices) >= req.prefix_len, (
            req.rid,
            len(indices),
            req.prefix_len,
            int(path.numel()),
            int(pending.numel()),
        )
        return indices[: req.prefix_len]

    def _req_last_location(self, req: Req) -> torch.Tensor:
        prefix_length = self._req_prefix_length(req)
        if prefix_length <= 0:
            return self._absent_last_location()
        prefix_indices = self.prefix_device_indices(req)
        metadata = getattr(self.req_to_token_pool, "_cpu_kv_slots", None)
        if metadata is not None:
            return metadata.upload(
                metadata.host(prefix_indices[-1:]).to(torch.int64), self.device
            )
        return prefix_indices[-1:].to(device=self.device, dtype=torch.int64)

    def _absent_last_location(self) -> torch.Tensor:
        """The ``last_loc`` sentinel for an empty prefix, built once.

        Allocators only ever read ``last_loc``, so one constant tensor can
        serve every caller. Rebuilding it per request would mean a pageable
        host copy, i.e. a stream drain on the scheduler thread.
        """
        sentinel = self._absent_last_loc
        if sentinel is None:
            sentinel = torch.full((1,), -1, dtype=torch.int64, device=self.device)
            self._absent_last_loc = sentinel
        metadata = getattr(self.req_to_token_pool, "_cpu_kv_slots", None)
        if metadata is not None:
            metadata.bind(sentinel, torch.full((1,), -1, dtype=torch.int64))
        return sentinel

    def match_prefix(self, params: MatchPrefixParams) -> MatchResult:
        mamba = self.__dict__.get("_mamba")
        if params.req is not None and self.has_uncommitted_restore(params.req):
            raise RuntimeError(
                f"FlexKV prefix rematch before restore commit: rid={_request_key(params.req.cache_request_handle)}"
            )
        if params.req is not None:
            # A rematch supersedes the previous lookup even if it misses.
            self._release_load_marker(params.req.cache_request_handle)
        result = self._inner_cache.match_prefix(params)
        if self.disable or params.req is None:
            return result

        sync_ctx = getattr(self.flexkv_connector, "_sync_ctx", None)
        if (
            (self.supports_swa() or self._target_uses_request_window or mamba is not None)
            and getattr(sync_ctx, "needs_sync", False) is True
        ):
            from sglang.srt.mem_cache.base_prefix_cache import zero_match_result

            agreed_length, branch, full_length = (
                self.flexkv_connector.agree_device_prefix_match(
                    int(result.device_prefix_len),
                    result.swa_branching_seqlen,
                    result.full_kv_hit_length,
                    rid=params.req.rid,
                )
            )
            if agreed_length != result.device_prefix_len:
                if mamba is not None:
                    params.req.kv.mamba_cow_src_index = None
                    params.req.kv.mamba_needs_clear = True
                result = zero_match_result(
                    self._inner_cache, result, extra_key=params.key.extra_key
                )._replace(cache_protected_len=0)
            result = result._replace(
                swa_branching_seqlen=branch, full_kv_hit_length=full_length
            )
            if mamba is not None:
                aligned = (
                    full_length // mamba.mamba_checkpoint_grid
                ) * mamba.mamba_checkpoint_grid
                result = result._replace(
                    mamba_branching_seqlen=(
                        aligned if aligned > result.device_prefix_len else None
                    )
                )

        key = params.key.page_aligned_view(self.page_size)
        namespace_kwargs = _namespace_kwargs(
            self.flexkv_connector, key.extra_key, key.cache_salt
        )
        if namespace_kwargs is None:
            return result
        token_ids = self._match_token_snapshot(params.req, key)
        device_length = int(result.device_prefix_len)
        is_pp_active = bool(
            getattr(getattr(self.flexkv_connector, "_sync_ctx", None), "is_pp_active", False)
        )
        if len(token_ids) == 0 or (device_length >= len(token_ids) and not is_pp_active):
            return result

        token_mask = torch.zeros(len(token_ids), dtype=torch.bool)
        if device_length < len(token_ids):
            token_mask[device_length:] = True
        # One compute GET (Mooncake forces ignore_remote → local L2/SSD).
        # Under PP, keep all stages in lockstep on the LOOKUP channel even if
        # the leader has a full L1 hit (all-False mask skips FlexKV lookup and
        # broadcasts hit_length=0 so downstream stages never hang waiting).
        _, hit_length = self.flexkv_connector.lookup_kv(
            token_ids,
            token_mask,
            rid=_request_key(params.req.cache_request_handle),
            sglang_req_id=params.req.rid,
            **namespace_kwargs,
        )
        if hit_length <= 0 or device_length >= len(token_ids):
            return result

        self._load_markers[_request_key(params.req.cache_request_handle)] = _LoadMarker(
            device_length=device_length,
            mamba_branching_seqlen=result.mamba_branching_seqlen,
        )
        result = result._replace(
            last_host_node=result.last_device_node,
            best_match_node=result.last_device_node,
            host_hit_length=hit_length,
            cache_protected_len=device_length,
        )
        if mamba is not None:
            aligned = (
                result.full_kv_hit_length // mamba.mamba_checkpoint_grid
            ) * mamba.mamba_checkpoint_grid
            result = result._replace(
                mamba_branching_seqlen=(
                    aligned if aligned > device_length + hit_length else None
                )
            )
        return result

    def init_load_back(self, params: InitLoadBackParams) -> tuple[int, Any]:
        req = params.req
        if _request_key(req.cache_request_handle) in self._restore_leases:
            raise RuntimeError(
                f"FlexKV load-back before restore commit: rid={_request_key(req.cache_request_handle)}"
            )

        marker = self._load_markers.pop(_request_key(req.cache_request_handle), None)
        if marker is None or params.host_hit_length <= 0:
            self.flexkv_connector.release_pending(
                _request_key(req.cache_request_handle)
            )
            return 0, req.last_node

        # Time the restore handoff by stage. Under overlap this runs on the
        # scheduler thread while a forward is in flight, so whatever blocks
        # here is throughput the device cannot get back. ``alloc_*`` keys are
        # nested inside ``alloc``; ``blocked_ms`` is measured directly rather
        # than summed so the breakdown can nest without double counting.
        stage_ms: "OrderedDict[str, float]" = OrderedDict()
        blocked_begin = time.perf_counter_ns()

        @contextmanager
        def stage(name: str):
            begin = time.perf_counter_ns()
            try:
                yield
            finally:
                stage_ms[name] = (time.perf_counter_ns() - begin) / 1e6

        mamba = self.__dict__.get("_mamba")
        state_error = None
        with stage("alloc"):
            try:
                device_indices = self._alloc_restore_slots(
                    req, params.host_hit_length, stage=stage
                )
            except Exception as exc:
                if mamba is None:
                    raise
                # A local allocator exception must not strand peers in the
                # readiness collective. No connector DMA has been submitted.
                device_indices = None
                state_error = exc
        state = None
        state_kwargs = {}
        if mamba is not None and device_indices is not None:
            try:
                # Keep the old fallback untouched; layerwise seal only adopts
                # this private destination's pointer, not its DMA lifetime.
                state = self._alloc_mamba_restore()
                if state is not None:
                    state_kwargs["state_slot"] = self._physical_state_slot(state)
            except Exception as exc:
                state_error = exc
        # Eviction and allocation pressure are rank-local. Every rank must
        # agree before any of them enters the collective restore launch;
        # otherwise a failed rank skips the launch while its peers block in it.
        with stage("sync_ready"):
            state_ready = state is not None and state_error is None
            sync_ctx = self.flexkv_connector._sync_ctx
            if mamba is not None and sync_ctx.needs_sync_without_pp:
                low, high = sync_ctx.all_reduce_minmax_values(
                    [state_kwargs.get("state_slot", -1)], skip_pp=True
                )
                state_ready = state_ready and low == high and low[0] >= 0
            load_ready = self.flexkv_connector.sync_load_ready(
                device_indices is not None and (mamba is None or state_ready)
            )
        if not load_ready:
            if device_indices is not None:
                self.token_to_kv_pool_allocator.free(device_indices)
            device_indices = None
        if device_indices is None:
            if state is not None:
                self.req_to_token_pool.mamba_allocator.free(state)
            if mamba is not None:
                req.mamba_branching_seqlen = marker.mamba_branching_seqlen
            self.flexkv_connector.release_pending(
                _request_key(req.cache_request_handle)
            )
            if state_error is not None:
                logger.warning("FlexKV Mamba allocation failed: %s", state_error)
            uses_pp_stage = bool(
                getattr(self.flexkv_connector, "_uses_pp_stage_mapping", lambda: False)()
            )
            if uses_pp_stage:
                pp_rank = getattr(getattr(self.flexkv_connector, "rank_info", None), "pp_rank", -1)
                raise RuntimeError(
                    f"[FlexKV-PP] stage pp_rank={pp_rank} failed local restore allocation "
                    f"for req={req.rid} ({state_error or 'insufficient KV/Mamba slots'}); "
                    f"aborting instead of falling back to prefix_len=0 to prevent cross-PP divergence"
                )
            return 0, req.last_node

        # Register ownership before launching the connector. If launch raises,
        # its write status may be unknown; reset must drain the connector before
        # these slots can be freed safely.
        with stage("lease"):
            lease = self._register_restore_lease(req, device_indices)
            if state is not None:
                self._mamba_restores[lease.generation] = _MambaRestore(req, state, marker)

        if self._batch_restore_mappings:
            self._record_restore_reuse(device_indices.device)
        try:
            with stage("connector"):
                if self.flexkv_connector.enable_layerwise:
                    load_kwargs = (
                        {"defer_launch": True} if self._batch_restore_mappings else {}
                    )
                    loaded, _ = self.flexkv_connector.start_load_kv_layerwise(
                        _request_key(req.cache_request_handle), device_indices,
                        **state_kwargs, **load_kwargs,
                    )
                    if self._batch_restore_mappings and loaded:
                        self._pending_layerwise_restore_rids.append(
                            _request_key(req.cache_request_handle)
                        )
                elif self.flexkv_connector.defer_retrieve_wait:
                    # Completion is awaited once per batch, including the state
                    # peer op. Do not clear the old COW/clear flags at submission.
                    loaded = (
                        device_indices.numel()
                        if self.flexkv_connector.retrieve_kv_launch(
                            _request_key(req.cache_request_handle), device_indices,
                            **state_kwargs,
                        )
                        else 0
                    )
                else:
                    loaded = self.flexkv_connector.retrieve_kv(
                        _request_key(req.cache_request_handle), device_indices,
                        **state_kwargs,
                    )
        except Exception:
            if mamba is not None:
                req.mamba_branching_seqlen = marker.mamba_branching_seqlen
                self._mamba_restores[lease.generation].failed = True
            # Either DMA may still be in flight. Both ledgers survive until reset.
            raise

        if logger.isEnabledFor(logging.INFO):
            logger.info(
                "[FlexKV-Restore] rid=%s tokens=%d loaded=%d blocked_ms=%.3f %s",
                _request_key(req.cache_request_handle),
                params.host_hit_length,
                loaded,
                (time.perf_counter_ns() - blocked_begin) / 1e6,
                " ".join(f"{k}_ms={v:.3f}" for k, v in stage_ms.items()),
            )

        # Admission planning uses the lookup hit length. Keep load-back
        # all-or-nothing so a successful restore cannot invalidate the checks
        # that deliberately ran before this allocation. Both connector paths
        # normally return either the entire mapping or zero.
        if loaded != device_indices.numel():
            if self.flexkv_connector.enable_layerwise and loaded > 0:
                if state is not None:
                    self._mamba_restores[lease.generation].failed = True
                # The count is not a DMA completion fence. A partial result
                # cannot be freed or used safely. This violates the connector
                # contract and is engine-fatal in the scheduler; the retained
                # lease is diagnostic ownership, not a promise of RPC recovery.
                raise RuntimeError(
                    "Unexpected layerwise restore length: "
                    f"rid={_request_key(req.cache_request_handle)}, retrieved={loaded}, "
                    f"requested={device_indices.numel()}; slots cannot be proven idle"
                )
            self.token_to_kv_pool_allocator.free(lease.device_indices)
            self._finish_mamba_restore(lease.generation, success=False)
            self._commit_restore(req)
            uses_pp_stage = bool(
                getattr(self.flexkv_connector, "_uses_pp_stage_mapping", lambda: False)()
            )
            if uses_pp_stage:
                pp_rank = getattr(getattr(self.flexkv_connector, "rank_info", None), "pp_rank", -1)
                if loaded == 0:
                    # The connector agrees the usable restore length across TP/CP/PP,
                    # so a zero here means every stage found nothing to restore (a
                    # prefetch that retreated with no CPU checkpoint, for example).
                    # Recompute instead of killing the scheduler; a partial restore
                    # still aborts below because its slots cannot be proven idle.
                    logger.warning(
                        "[FlexKV-PP] stage pp_rank=%s restored nothing for req=%s "
                        "(expected=%d); falling back to a full recompute",
                        pp_rank, req.rid, device_indices.numel(),
                    )
                    return 0, req.last_node
                raise RuntimeError(
                    f"[FlexKV-PP] stage pp_rank={pp_rank} synchronous restore failed "
                    f"for req={req.rid} (loaded={loaded}, expected={device_indices.numel()}); "
                    f"aborting instead of falling back to prefix_len=0 to prevent cross-PP divergence"
                )
            return 0, req.last_node

        if (
            not self.flexkv_connector.enable_layerwise
            and not self.flexkv_connector.defer_retrieve_wait
        ):
            self._finish_mamba_restore(lease.generation, success=True)

        if self.supports_swa():
            restored_end = int(marker.device_length + device_indices.numel())
            # A successful restore supplies the SWA window at its endpoint.
            # Retire a covered repair boundary from the earlier GPU lookup;
            # otherwise checkpoint may truncate before the restored SWA tail.
            if (
                req.swa_branching_seqlen is not None
                and req.swa_branching_seqlen <= restored_end
            ):
                req.swa_branching_seqlen = None
            if (
                self.page_size > 1
                and hasattr(self.token_to_kv_pool_allocator, "alloc_extend_swa_tail")
                and device_indices.numel() > 0
            ):
                swa_tail_length = min(self.page_size, int(device_indices.numel()))
                req._flexkv_swa_evicted_seqlen = restored_end - swa_tail_length
                if self._rebuild_draft_swa:
                    req._flexkv_draft_swa_restore_start = marker.device_length
                    current = req.kv.get_evicted_seqlen(ComponentType.SWA)
                    req.kv.set_evicted_seqlen(
                        ComponentType.SWA, max(current, restored_end - swa_tail_length)
                    )
                    req._flexkv_swa_evicted_seqlen = restored_end
                # Apply the boundary now, not only at checkpoint: a release
                # that never checkpoints (abort of a chunked prefill, a
                # queue-limit or timeout abort) would otherwise let
                # free_kv_row hand the SWA peers of the restored prefix back,
                # and alloc_extend_swa_tail left those entries unmapped -- the
                # padding slot would be pushed into the SWA free list once per
                # restored page. checkpoint keeps calling this as a no-op.
                self._apply_restore_swa_boundary(req, pending=self._rebuild_draft_swa)

        # The restored tail is request-owned until the normal cache completion
        # path inserts it. Preserve the pre-restore protection boundary so the
        # inner cache can deduplicate or free every restored slot correctly.
        req.kv.cache_protected_len = marker.device_length
        req._flexkv_uncached_restore = True
        return int(device_indices.numel()), req.last_node

    def set_restore_forward_stream(self, stream) -> None:
        self._restore_forward_stream = stream

    def enable_cpu_restore_pages(self, *, owned=False, nonblocking=False):
        if not self._batch_restore_mappings or self._restore_forward_stream is None:
            return None
        allocator = self.token_to_kv_pool_allocator
        if owned:
            from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
                UnifiedTreeCore,
            )

            tree = getattr(self._inner_cache, "tree_core", None)
            enable = getattr(allocator, "enable_cpu_owned_pages", None)
            if (
                type(tree) is not UnifiedTreeCore
                or not (self.supports_swa() or self.final_only_prefill_publish)
                or enable is None
                or not enable(self._restore_forward_stream, self.req_to_token_pool)
            ):
                return None
            self._cpu_owned_pages = allocator._cpu_owned_pages
            tree._cpu_kv_slots = self._cpu_owned_pages.metadata
        else:
            enable = getattr(allocator, "enable_cpu_restore_pages", None)
            if enable is None:
                return None
            enabled = (
                enable(self._restore_forward_stream, nonblocking=True)
                if nonblocking
                else enable(self._restore_forward_stream)
            )
            if not enabled:
                return None
        self._cpu_restore_allocator = allocator
        return allocator

    def reserve_restore_pages(self, full_tokens: int, swa_tokens: int) -> None:
        from sglang.srt.mem_cache.common import evict_from_tree_cache

        evict_from_tree_cache(
            self,
            full_tokens,
            swa_num_tokens=swa_tokens if self.supports_swa() else None,
        )

    def _record_restore_reuse(self, device) -> None:
        if torch.device(device).type != "cuda":
            return
        forward = self._restore_forward_stream
        if forward is None:
            torch.cuda.synchronize(device)
            return
        schedule = torch.cuda.current_stream(device)
        streams = (schedule,) if schedule == forward else (schedule, forward)
        self._restore_reuse_events = tuple(stream.record_event() for stream in streams)

    def _wait_for_restore_reuse(self) -> None:
        for event in self._restore_reuse_events:
            event.synchronize()
        self._restore_reuse_events = ()

    def _fence_restore_destinations(self, slots: torch.Tensor) -> None:
        if self._cpu_owned_pages is not None:
            generation = slots._flexkv_restore_reuse_generation
            self._cpu_owned_pages.wait_for_restore_write(generation)
        elif not getattr(slots, "_flexkv_writable_restore_pages", False):
            self._wait_for_restore_reuse()

    def _alloc_restore_slots(
        self, req: Req, host_hit_length: int, stage=None
    ) -> Optional[torch.Tensor]:
        allocator = self.token_to_kv_pool_allocator
        if self._cpu_owned_pages is not None and (
            self._req_prefix_length(req) % self.page_size
            or host_hit_length % self.page_size
        ):
            return None
        if stage is None:
            stage = _null_stage
        with stage("alloc_try"):
            if self.page_size == 1:
                slots = allocator.alloc(host_hit_length)
            else:
                slots = self._alloc_restore_slots_once(req, host_hit_length)

        if slots is not None:
            return slots

        from sglang.srt.mem_cache.common import evict_from_tree_cache

        swa_need = None
        if self.supports_swa():
            swa_need = (
                host_hit_length
                if self.page_size == 1
                else min(self.page_size, host_hit_length)
            )
        with stage("alloc_evict"):
            evict_from_tree_cache(self, host_hit_length, swa_num_tokens=swa_need)
        with stage("alloc_retry"):
            if self.page_size == 1:
                return allocator.alloc(host_hit_length)
            return self._alloc_restore_slots_once(req, host_hit_length)

    def _alloc_restore_slots_once(
        self, req: Req, host_hit_length: int
    ) -> Optional[torch.Tensor]:
        """One attempt at the paged allocation for a restore tail.

        Every device tensor here is built without a host wait. The pageable
        ``torch.tensor([v], device=...)`` this used to do is a stream drain
        (see ``device_scalars_int64``), and four of them per restore -- two
        here, two more inside ``alloc_extend_swa_tail`` -- were what kept the
        restore handoff from overlapping the forward it runs underneath.
        """
        allocator = self.token_to_kv_pool_allocator
        prefix_length = self._req_prefix_length(req)
        if self._cpu_restore_allocator is not None:
            if (
                self.final_only_prefill_publish
                and type(allocator) is PagedTokenToKVPoolAllocator
                and prefix_length % self.page_size == 0
                and host_hit_length > 0
                and host_hit_length % self.page_size == 0
            ):
                return allocator.alloc_aligned_restore(host_hit_length)
            aligned_alloc = getattr(type(allocator), "alloc_aligned_swa_tail", None)
            if (
                self.supports_swa()
                and prefix_length % self.page_size == 0
                and callable(aligned_alloc)
            ):
                slots = aligned_alloc(
                    allocator, host_hit_length, min(self.page_size, host_hit_length)
                )
                if slots is not NotImplemented:
                    return slots
        sequence_length = prefix_length + host_hit_length
        lengths = device_scalars_int64((prefix_length, sequence_length), self.device)
        prefix_lengths, sequence_lengths = lengths
        prefix_lengths_cpu = torch.tensor([prefix_length], dtype=torch.int64)
        sequence_lengths_cpu = torch.tensor([sequence_length], dtype=torch.int64)
        last_location = self._req_last_location(req)
        if hasattr(allocator, "alloc_extend_swa_tail") and self.supports_swa():
            # FlexKV stores one page of SWA/state sidecars for a full-prefix hit.
            return allocator.alloc_extend_swa_tail(
                prefix_lengths,
                prefix_lengths_cpu,
                sequence_lengths,
                sequence_lengths_cpu,
                last_location,
                host_hit_length,
                min(self.page_size, host_hit_length),
            )
        return allocator.alloc_extend(
            prefix_lengths,
            prefix_lengths_cpu,
            sequence_lengths,
            sequence_lengths_cpu,
            last_location,
            host_hit_length,
        )

    def load_back_is_cache_owned(self) -> bool:
        # Hybrid restores always stay request-owned until checkpoint.
        return False

    def advance_unpublished_req(self, req: Req) -> None:
        self._require_mamba_restore_complete(req)
        self._validate_restore_lease(req)
        self._apply_restore_swa_boundary(req)
        self._inner_cache.advance_unpublished_req(req)
        self._commit_restore(req)
        self._release_load_marker(req.cache_request_handle)

    def _can_publish_unfinished_draft_window(self, req: Req, up_to: int) -> bool:
        if not self._rebuild_draft_swa:
            return True
        key_length = min(up_to, len(req.full_untruncated_fill_ids))
        branch = req.swa_branching_seqlen
        if branch is not None and branch > req.kv.cache_protected_len:
            key_length = min(
                key_length, branch + int(self._inner_cache.tree_core.is_eagle)
            )
        key_length = max(0, key_length - int(self._inner_cache.tree_core.is_eagle))
        aligned_end = key_length // self.page_size * self.page_size
        return aligned_end > req.kv.get_evicted_seqlen(ComponentType.SWA)

    def _retire_expired_draft_swa_branch(self, req: Req, up_to: int) -> None:
        branch = getattr(req, "swa_branching_seqlen", None)
        if not getattr(self, "_rebuild_draft_swa", False) or branch is None:
            return
        if branch <= req.kv.cache_protected_len:
            return
        inner = self._inner_cache
        window = inner._sliding_window_size
        if window is None:
            return
        retained = (
            (max(window, self.page_size) + self.page_size - 1)
            // self.page_size
            * self.page_size
        )
        frontier = req.kv.get_evicted_seqlen(ComponentType.SWA)
        if frontier <= max(0, branch - retained):
            return
        token_end = min(up_to, len(req.full_untruncated_fill_ids))
        end = (
            (token_end - int(inner.tree_core.is_eagle))
            // self.page_size
            * self.page_size
        )
        if branch > end:
            return
        if frontier > max(0, end - retained):
            return
        req.swa_branching_seqlen = None

    def checkpoint(self, req: Req, *, up_to: int, **kwargs) -> None:
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        self._require_mamba_restore_complete(req)
        mamba_branch = (
            req.mamba_branching_seqlen if self.__dict__.get("_mamba") is not None else None
        )
        if self.final_only_prefill_publish and not req.finished():
            self.advance_unpublished_req(req)
            return
        self._validate_restore_lease(req)
        self._apply_restore_swa_boundary(req)
        self._retire_expired_draft_swa_branch(req, up_to)
        if not req.finished() and not self._can_publish_unfinished_draft_window(
            req, up_to
        ):
            self.advance_unpublished_req(req)
            return
        grid_tokens = self._swa_grid_tokens
        # Prefix length as of the previous chunk boundary; the inner insert
        # below advances it to this chunk's end.
        prev_protected_len = (
            req.kv.cache_protected_len
            if (not req.finished() and grid_tokens > 0)
            else 0
        )
        branch_len = (
            getattr(req, "swa_branching_seqlen", None)
            if getattr(self, "_swa_branch_snapshot", False)
            else None
        )
        capture_finished_match = (
            req.finished()
            and not self.disable
            and isinstance(self._inner_cache, UnifiedRadixCache)
            and envs.SGLANG_FLEXKV_REUSE_FINISHED_INSERT_MATCH.get()
            and not envs.SGLANG_ENABLE_RANK_CONSENSUS_CHECKER.get()
        )
        full_device_only = self._rebuild_draft_swa and req.finished()
        if capture_finished_match:
            kwargs["capture_finished_match"] = True
        if full_device_only:
            kwargs["full_device_only"] = True
        prepared = self._inner_cache.checkpoint(req, up_to=up_to, **kwargs)
        self._commit_restore(req)
        self._release_load_marker(req.cache_request_handle)
        self._store_swa_branch_point(req, branch_len)
        if mamba_branch is not None and 0 < mamba_branch <= up_to:
            self._store_prefix(
                req, req.full_untruncated_fill_ids, up_to=mamba_branch, checkpointed=True,
                mamba_request_finished=False,
            )

        if not req.finished():
            if self.__dict__.get("_mamba") is not None:
                aligned = (
                    min(up_to, len(req.full_untruncated_fill_ids))
                    // self.page_size
                    * self.page_size
                )
                if aligned > 0:
                    self._store_prefix(
                        req,
                        req.full_untruncated_fill_ids,
                        up_to=aligned,
                        checkpointed=True,
                        mamba_request_finished=False,
                    )
            elif grid_tokens > 0:
                self._store_grid_point(req, prev_protected_len, grid_tokens, up_to)
            return

        if (capture_finished_match or full_device_only) and prepared is not None:
            key, match = prepared
            self._store_prefix(
                req, prepared_key=key, prepared_match=match, mamba_request_finished=True,
            )
        else:
            store_up_to = up_to
            if (
                self.__dict__.get("_mamba") is not None
                and os.getenv("FLEXKV_SPARSE_PUBLISH_REACHABLE", "1") != "0"
            ):
                # A later lookup can only query floor((len-1)/page)*page, so a
                # snapshot published at the request end is unreachable. Publish
                # at the deepest grid boundary a lookup can still reach.
                grid = int(self._mamba.mamba_checkpoint_grid)
                # The shortest replay of this path is its original prompt, so
                # reachability is bounded by that length, not by fill ids that
                # also carry generated tokens.
                origin = getattr(req, "origin_input_ids", None)
                base_len = (
                    len(origin) if origin is not None
                    else len(req.full_untruncated_fill_ids)
                )
                reachable = ((min(up_to, base_len) - 1) // grid) * grid
                if 0 < reachable < up_to:
                    store_up_to = reachable
                    logger.info(
                        "[FlexKV] request-end publish depth %d -> %d (grid=%d)",
                        up_to, reachable, grid,
                    )
            self._store_prefix(
                req, req.full_untruncated_fill_ids, up_to=store_up_to,
                checkpointed=True, mamba_request_finished=True,
            )

    def _store_swa_branch_point(self, req: Req, branch_len: Optional[int]) -> None:
        """Store the SWA snapshot the inner insert just repaired at a branch.

        The device tree learns a branch point only when a request diverges
        inside a cached prefix whose window was already freed; that request's
        own prefill recomputes the window and the inner checkpoint stops its
        insert exactly there (``cache_protected_len == branch_len``) and clears
        ``swa_branching_seqlen``. Full KV up to the branch is usually already in
        FlexKV (the earlier turn ended deeper), so this PUT carries only the
        trailing SWA page and FlexKV mounts it mid-node. The page sits under
        ``cache_protected_len`` and is locked by ``_store_prefix`` until D2H.
        """
        if not branch_len or branch_len % self.page_size != 0:
            return
        if getattr(req, "swa_branching_seqlen", None) is not None:
            return
        if req.kv.cache_protected_len != branch_len:
            return
        self._store_prefix(
            req, req.full_untruncated_fill_ids, up_to=branch_len, checkpointed=True
        )

    def _store_grid_point(
        self, req: Req, prev_protected_len: int, grid_tokens: int, up_to: int
    ) -> None:
        """Store at a chunk boundary when the prefix crosses a grid multiple.

        The store must follow the inner insert: only then is this chunk's SWA
        page under ``cache_protected_len``, which ``Req.kv.swa_dead_lo`` makes a
        floor for window eviction, so the page the D2H reads cannot be freed
        beneath it.
        """
        fill_ids = req.full_untruncated_fill_ids
        aligned_length = min(up_to, len(fill_ids)) // self.page_size * self.page_size
        if (
            aligned_length > req.kv.cache_protected_len
            or aligned_length // grid_tokens == prev_protected_len // grid_tokens
        ):
            return
        self._store_prefix(req, fill_ids, up_to=aligned_length, checkpointed=True)

    def _store_prefix(
        self,
        req: Req,
        token_ids: Sequence[int] = (),
        *,
        up_to: Optional[int] = None,
        checkpointed: bool = False,
        prepared_key: Optional[RadixKey] = None,
        prepared_match: Optional[MatchResult] = None,
        mamba_request_finished: Optional[bool] = None,
    ) -> None:
        """Store a page-aligned prefix and its exact SWA/state snapshot."""
        namespace_kwargs = _namespace_kwargs(
            self.flexkv_connector, req.extra_key, req.cache_salt
        )
        if namespace_kwargs is None:
            return
        is_bigram = bool(getattr(self._inner_cache, "is_eagle", False))
        key = prepared_key
        if key is None:
            key = RadixKey(
                token_ids,
                req.extra_key,
                is_bigram=is_bigram,
                limit=up_to,
                cache_salt=req.cache_salt,
            ).page_aligned_view(self.page_size)
        aligned_length = len(key)
        if aligned_length <= 0 or self.disable:
            return
        if SKIP_STORE:
            PROF.count("S.store_skipped_by_env")
            return
        PROF.count("S.store_issued")
        token_ids = self._match_token_snapshot(req, key)
        if prepared_match is not None:
            node = prepared_match.last_device_node
            indices = self._inner_cache.path_device_indices(node)[
                : prepared_match.device_prefix_len
            ]
        elif (
            checkpointed
            and not is_bigram
            and getattr(req, "session", None) is None
            and req.kv.cache_protected_len == aligned_length
            and not self._inner_cache.is_root(req.last_node)
        ):
            # checkpoint_into_tree has already matched this exact namespaced
            # prefix, rebound the request row to canonical slots, and set
            # last_node/cache_protected_len. Equality (not >=) matters for
            # partial checkpoints and SWA/Mamba-shortened insertion boundaries.
            node = req.last_node
            with PROF.stage("S1.req_to_token_gather"):
                indices = clone_kv_slots(
                    self.req_to_token_pool.req_to_token[
                        req.kv.req_pool_idx, :aligned_length
                    ],
                    self.req_to_token_pool,
                    dtype=torch.int64,
                )
        else:
            with PROF.stage("S1.store_match_prefix"):
                match = self._inner_cache.match_prefix(
                    MatchPrefixParams(key=key, cow_mamba=False)
                )
                node = match.last_device_node
                indices = self._inner_cache.path_device_indices(node)[
                    : match.device_prefix_len
                ]
        if self._inner_cache.is_root(node) or indices.numel() == 0:
            return
        if indices.numel() < len(token_ids):
            token_ids = token_ids[: indices.numel()]
        if len(token_ids) == 0 or len(token_ids) != indices.numel():
            return

        state_slot = None
        if self.__dict__.get("_mamba") is not None:
            # Read only the canonical frozen node, never the active or the
            # donated ping-pong slot: insertion may have deduplicated it.
            value = self._inner_cache.tree_core.get_component_device_value(
                node, ComponentType.MAMBA
            )
            if value is None and mamba_request_finished is False:
                # An in-progress chunk has not frozen a node slot yet. The live
                # slot keeps the PUT mamba-aware; finished=False tells FlexKV
                # to write Full KV and skip the snapshot unless this PUT splits.
                value = getattr(getattr(req, "kv", None), "mamba_pool_idx", None)
            if value is None:
                return
            state_slot = self._physical_state_slot(value)
        lock_result = self._inner_cache.inc_lock_ref(node)
        with self._node_lock:
            store_key = f"{_request_key(req.cache_request_handle)}:flexkv-store:{self._store_generation}"
            self._store_generation += 1
        pending = _StoreRequest(
            store_key=store_key,
            sglang_req_id=req.rid,
            token_ids=token_ids,
            kv_indices=indices,
            namespace=namespace_kwargs.get("namespace"),
            state_slot=state_slot,
            mamba_request_finished=mamba_request_finished,
        )
        self._inflight_store_nodes[store_key] = (node, lock_result.to_dec_params())
        self._pending_store_launches[store_key] = pending
        # Snapshot translation NOW, while the scheduler still owns this
        # checkpoint. Looking up Full->SWA later can observe a retired mapping.
        # The independent lock receipt retains Full and the trailing SWA window
        # through real D2H completion, including subsequent chunk retirement.
        # PUT matches only a suffix ending at this prefix. FlexKV binds its SWA
        # op to that suffix's trailing window, not to every older mapped entry
        # in this complete-prefix snapshot.
        producer_cuda = indices.is_cuda or (
            state_slot is not None and torch.device(self.device).type == "cuda"
        )
        try:
            if self._flexkv_stores_swa:
                with PROF.stage("S2.swa_translate"):
                    pending.swa_indices = (
                        self.token_to_kv_pool_allocator.translate_loc_from_full_to_swa(
                            indices
                        ).to(dtype=torch.int64)
                    )
            if producer_cuda:
                pending.producer_event = torch.cuda.Event()
                pending.producer_event.record(torch.cuda.current_stream())
        except Exception:
            # An exception after GPU enqueue must not make source slots reusable.
            if producer_cuda:
                torch.cuda.current_stream().synchronize()
            self._pending_store_launches.pop(store_key)
            self._release_store_lock(store_key)
            raise
        try:
            # Enqueue mapping D2H during result processing, leaving it time to
            # finish before the next rank-symmetric admission hook. No native
            # PUT or collective may run from this request-local path.
            with PROF.stage("S3.stage_store_copy"):
                self._stage_store_copy(pending)
        except Exception:
            # A copy may already be in flight. Keep both snapshots and the
            # source receipt in the preparation queue until reset fences them.
            self._store_submission_failed = True
            raise
        self._pending_store_copies[store_key] = pending
        del self._pending_store_launches[store_key]

    def _stage_store_copy(self, pending: _StoreRequest) -> None:
        if self.store_stream is None:
            pending.cpu_indices = pending.kv_indices.clone()
            if pending.swa_indices is not None:
                pending.cpu_swa_indices = pending.swa_indices.clone()
            return
        self.store_stream.wait_event(pending.producer_event)
        with torch.cuda.stream(self.store_stream):
            pending.cpu_indices = torch.empty(
                pending.kv_indices.shape, dtype=torch.int64, pin_memory=True
            )
            pending.cpu_indices.copy_(pending.kv_indices, non_blocking=True)
            if pending.swa_indices is not None:
                pending.cpu_swa_indices = torch.empty(
                    pending.swa_indices.shape, dtype=torch.int64, pin_memory=True
                )
                pending.cpu_swa_indices.copy_(pending.swa_indices, non_blocking=True)
            pending.ready_event = torch.cuda.Event()
            pending.ready_event.record(self.store_stream)

    def _validate_store_mapping(self, pending: _StoreRequest) -> None:
        if SKIP_STORE_VALIDATE:
            return
        indices = pending.cpu_indices.numpy()
        if len(indices) != len(pending.token_ids) or len(indices) % self.page_size:
            raise RuntimeError(
                f"FlexKV unaligned store length: rid={pending.store_key}"
            )
        offsets = np.arange(self.page_size, dtype=indices.dtype)
        if self.page_size > 1:
            pages = indices.reshape(-1, self.page_size)
            page_reps = pages[:, 0]
            page_ids = page_reps // self.page_size
            unique_pages = np.unique(page_ids)
            aligned = bool(np.all(page_reps % self.page_size == 0))
            contiguous = bool(np.all(pages == page_reps[:, None] + offsets))
            if not aligned or not contiguous or unique_pages.size != len(page_ids):
                raise RuntimeError(
                    "FlexKV D2H received an invalid GPU slot mapping: "
                    f"rid={pending.store_key}, pages={len(page_ids)}, "
                    f"unique_pages={unique_pages.size}, aligned={aligned}, "
                    f"contiguous={contiguous}"
                )
        swa = pending.cpu_swa_indices
        if swa is not None:
            swa = swa.numpy()
            if swa.shape != indices.shape or np.any(swa < 0):
                raise RuntimeError(
                    f"FlexKV invalid SWA snapshot: rid={pending.store_key}"
                )
            pages = swa.reshape(-1, self.page_size)
            live = pages > 0
            live_all = live.all(axis=1)
            if not np.array_equal(live_all, live.any(axis=1)):
                raise RuntimeError(f"FlexKV partial SWA page: rid={pending.store_key}")
            live_pages = pages[live_all]
            reps = live_pages[:, 0]
            contiguous = bool(np.all(live_pages == reps[:, None] + offsets))
            if (
                np.any(reps % self.page_size != 0)
                or len(np.unique(reps)) != len(reps)
                or not contiguous
            ):
                raise RuntimeError(f"FlexKV invalid SWA pages: rid={pending.store_key}")

    def _launch_pending_stores(self) -> None:
        # This hook is called symmetrically by the scheduler, unlike evict().
        if self._store_submission_failed:
            raise RuntimeError("FlexKV store submission failed; reset is required")
        self._store_submission_failed = True
        admission = self._pending_store_admission
        if admission is not None:
            # Poll once per scheduler tick, never immediately after submission:
            # put_match can run while the next model step uses the GPU.
            with PROF.stage("S4.poll_store_kv_batch"):
                task_ids = self.flexkv_connector.poll_store_kv_batch(admission.handle)
            if task_ids is None:
                self._store_submission_failed = False
                return
            if len(task_ids) != len(admission.requests):
                raise RuntimeError(
                    "FlexKV batch store returned an invalid result count"
                )
            for pending, task_id in zip(admission.requests, task_ids):
                if task_id < 0:
                    self._release_store_lock(pending.store_key)
                else:
                    self._inflight_store_requests[pending.store_key] = pending
            self._pending_store_admission = None
        if not self._pending_store_copies:
            # Nothing staged, so the collective below could only agree on an
            # empty queue. Skipping it keeps the collective sequence aligned
            # because this queue is rank-symmetric: it is filled by the
            # rank-symmetric store path and drained only by `ready`, which is
            # itself a collective result. sync_ready_store_rids already relies
            # on that same invariant when it zips the local rids against the
            # leader's by position.
            #
            # This hook runs on every scheduler pass -- about 3k times a
            # second -- so an unconditional collective here costs far more
            # than the stores it serves.
            PROF.count("S.launch_hook_idle")
            self._store_submission_failed = False
            return
        local_ready = []
        for rid, pending in self._pending_store_copies.items():
            if pending.ready_event is not None and not pending.ready_event.query():
                break
            local_ready.append(rid)
        with PROF.stage("S5.sync_ready_store_rids"):
            ready = self.flexkv_connector.sync_ready_store_rids(
                local_ready, require_all_ranks=True
            )
        if not ready:
            self._store_submission_failed = False
            return
        stores = []
        for rid in ready:
            pending = self._pending_store_copies[rid]
            if pending.ready_event is not None and not pending.ready_event.query():
                pending.ready_event.synchronize()
            validation_error = ""
            try:
                with PROF.stage("C.validate_store_mapping"):
                    self._validate_store_mapping(pending)
            except Exception as exc:
                # Let the connector's collective preflight reject every rank
                # before any launch; a local raise here could strand peers.
                validation_error = f"{type(exc).__name__}: {exc}"
            stores.append(
                dict(
                    rid=rid,
                    token_ids=pending.token_ids,
                    kv_indices=pending.cpu_indices,
                    swa_indices=pending.cpu_swa_indices,
                    sglang_req_id=pending.sglang_req_id,
                    namespace=pending.namespace,
                    validation_error=validation_error,
                    owned_cpu_snapshot=True,
                    **(
                        {"state_slot": pending.state_slot}
                        if pending.state_slot is not None
                        else {}
                    ),
                    **(
                        {}
                        if pending.mamba_request_finished is None
                        else {
                            "mamba_request_finished": bool(
                                pending.mamba_request_finished
                            )
                        }
                    ),
                )
            )
        PROF.gauge("S.store_batch_size", float(len(stores)))
        try:
            with PROF.stage("S6.submit_store_kv_batch"):
                handle = self.flexkv_connector.submit_store_kv_batch(stores)
        except ValueError as exc:
            # ValueError is the collective preflight rejection: every rank
            # raises it together before any reservation exists, and these
            # D2H copies are already complete. Drop the batch and keep serving.
            logger.warning("FlexKV store batch rejected, skipping: %s", exc)
            for rid in ready:
                self._pending_store_copies.pop(rid)
                self._release_store_lock(rid)
            self._store_submission_failed = False
            return
        # Any other exception may follow a reservation. Keep every owner
        # until reset fences it; never unlock speculatively.
        self._pending_store_admission = _StoreAdmission(
            handle, [self._pending_store_copies.pop(rid) for rid in ready]
        )
        self._store_submission_failed = False

    def _apply_restore_swa_boundary(self, req: Req, *, pending: bool = False) -> None:
        """Mark the restored prefix that carries no SWA peer as window-evicted.

        ``init_load_back`` applies this as soon as the restore succeeds, so
        every release path (checkpoint or abort) sees it; the checkpoint call
        only covers a boundary stashed on a request this cache never restored.
        """
        boundary = getattr(req, "_flexkv_swa_evicted_seqlen", None)
        if boundary is None or req.kv is None or pending:
            return
        restore_start = getattr(req, "_flexkv_draft_swa_restore_start", None)
        if restore_start is not None:
            lease = self._validate_restore_lease(req)
            if lease is None:
                raise RuntimeError("Missing FULL restore lease for DSpark SWA replay")
            restored_end = restore_start + lease.device_indices.numel()
            if boundary == restored_end:
                self.token_to_kv_pool_allocator.free_swa_segment(
                    lease.device_indices[-self.page_size :],
                    start_pos=restored_end - self.page_size,
                )
            del req._flexkv_draft_swa_restore_start
        current = req.kv.get_evicted_seqlen(ComponentType.SWA)
        req.kv.set_evicted_seqlen(ComponentType.SWA, max(current, boundary))
        del req._flexkv_swa_evicted_seqlen

    def evict(self, params: EvictParams) -> EvictResult:
        # Local memory pressure can make eviction asymmetric across TP/CP
        # ranks. Do not poll FlexKV here: completion uses a cross-rank scatter
        # and belongs to the synchronized scheduler hook below. The inner
        # cache cannot evict active store nodes because their lock refs remain.
        return self._inner_cache.evict(params)

    def check_hicache_events(self) -> None:
        if self._store_submission_failed:
            # A partial launch must retain its receipts even if completion
            # notifications arrive before the required reset.
            raise RuntimeError("FlexKV store submission failed; reset is required")
        with PROF.stage("E0.check_hicache_events_total"):
            with PROF.stage("E1.drain_completed_stores"):
                self._drain_completed_stores()
            with PROF.stage("E2.drain_launched_loads"):
                self.flexkv_connector.drain_launched_loads()
            with PROF.stage("E3.launch_pending_stores"):
                self._launch_pending_stores()
        PROF.maybe_dump()

    def _drain_completed_stores(self) -> None:
        completed = self.flexkv_connector.check_completed_stores()
        if not completed:
            return
        with self._node_lock:
            for rid in completed:
                self._inflight_store_requests.pop(rid, None)
                self._release_store_lock(rid)

    def release_aborted_request(self, handle: CacheRequestHandle) -> None:
        rid = _request_key(handle)
        state_pending = False
        for restore in self.__dict__.get("_mamba_restores", {}).values():
            if _request_key(restore.req.cache_request_handle) == rid:
                state_pending = True
                restore.cancelled = True
                if not restore.adopted:
                    restore.req.mamba_branching_seqlen = restore.marker.mamba_branching_seqlen
        self._load_markers.pop(rid, None)
        if not state_pending:
            self.flexkv_connector.release_pending(rid)
            self.flexkv_connector.cancel_prefetch(rid)
        # A submitted Mamba GET has consumed its lookup. Cancellation must not
        # call release_pending's in-flight guard; seal/reset will drain the GET.
        if self._batch_restore_mappings and not state_pending:
            self._pending_layerwise_restore_rids = [
                pending
                for pending in self._pending_layerwise_restore_rids
                if pending != rid
            ]
        # Queued requests already own a GPU snapshot. Do not cancel locally:
        # that could desynchronize the CP queue, or free SWA before its read.
        # The scheduler drains queued/staged/awaiting-admission/launched stores
        # independently of request lifetime; reset/shutdown fence every state.
        # Queue-limit/timeout aborts can finish without checkpoint.
        # Remove the scheduling guard, but keep a separate allocation ledger:
        # dropping the only slot record would leak such pre-admission restores.
        lease = self._restore_leases.pop(rid, None)
        if lease is not None:
            self._aborted_restore_leases[lease.generation] = lease
        # Preserve request cleanup flags/boundaries. Scheduled requests still
        # release through checkpoint; orphaned allocations await an idle
        # flush, whose connector reset fences H2D before freeing them.

    def inc_lock_ref(self, node: Any) -> IncLockRefResult:
        return self._inner_cache.inc_lock_ref(node)

    def dec_lock_ref(self, node: Any, params: Optional[DecLockRefParams] = None) -> Any:
        return self._inner_cache.dec_lock_ref(node, params)

    def resolve_node_handle(self, node_handle):
        return self._inner_cache.resolve_node_handle(node_handle)

    def root_node_handle(self, extra_key: Optional[str] = None):
        return self._inner_cache.root_node_handle(extra_key)

    def is_root(self, node):
        return self._inner_cache.is_root(node)

    def dfs_weight_order(self, node_handles):
        return self._inner_cache.dfs_weight_order(node_handles)

    def rotation_base_of(self, node):
        return self._inner_cache.rotation_base_of(node)

    def evict_for_alloc(self, params: EvictParams):
        return self._inner_cache.evict_for_alloc(params)

    def swa_retain_floor(self, req):
        return self._inner_cache.swa_retain_floor(req)

    def swa_transient_size(self):
        return self._inner_cache.swa_transient_size()

    @property
    def _flexkv_stores_swa(self) -> bool:
        if self._target_uses_request_window:
            return False
        connector = self.flexkv_connector
        return bool(
            self.supports_swa()
            and connector._swa_kv_pool is not None
            and connector.cache_config.swa is not None
            and connector.cache_config.enable_swa_transfer
        )

    def supports_swa(self) -> bool:
        return self._inner_cache.supports_swa()

    def free_kv_row(self, kv, ranges) -> None:
        for restore in list(self.__dict__.get("_mamba_restores", {}).values()):
            if restore.req.kv is kv:
                # release_kv_cache uses replicated request order across TP;
                # its second overallocated-tail release sees a retired ledger.
                self._require_mamba_restore_complete(restore.req)
        leases = list(self._restore_leases.values()) + list(
            self._aborted_restore_leases.values()
        )
        for lease in leases:
            if lease.req.kv is kv:
                self._validate_restore_lease(lease.req)
                self._apply_restore_swa_boundary(lease.req)
                break
        self._inner_cache.free_kv_row(kv, ranges)

    def on_release(self, req: Req, *, checkpointed: bool) -> None:
        self._require_mamba_restore_complete(req)
        lease = self._validate_restore_lease(req)
        if lease is not None:
            self._forget_restore_lease(lease)
        self._inner_cache.on_release(req, checkpointed=checkpointed)

    def _forget_restore_lease(self, lease) -> None:
        req = lease.req
        if self._restore_lease_matches_req(req, lease):
            for name in (
                "_flexkv_draft_swa_restore_start",
                "_flexkv_swa_evicted_seqlen",
            ):
                if hasattr(req, name):
                    delattr(req, name)
        super()._forget_restore_lease(lease)

    def supports_mamba(self) -> bool:
        return self._inner_cache.supports_mamba()

    def supports_fast_match_prefix(self) -> bool:
        return self._inner_cache.supports_fast_match_prefix()

    def waiting_l1_probe_version(self) -> Optional[int]:
        core = getattr(self._inner_cache, "tree_core", None)
        return (
            getattr(core, "_l1_structure_version", None) if core is not None else None
        )

    def match_prefix_len_readonly(self, key: RadixKey) -> int:
        return self._inner_cache.match_prefix_len_readonly(key)

    # BasePrefixCache provides default implementations for these methods, so
    # __getattr__ cannot forward them. Delegate them explicitly; otherwise the
    # scheduler sees zero evictable/protected tokens and reports the inner
    # UnifiedRadixCache's live pages as a pool leak.
    def evictable_size(self) -> int:
        return self._inner_cache.evictable_size()

    def full_evictable_size(self) -> int:
        return self._inner_cache.full_evictable_size()

    def swa_evictable_size(self) -> int:
        return self._inner_cache.swa_evictable_size()

    def protected_size(self) -> int:
        return self._inner_cache.protected_size()

    def full_protected_size(self) -> int:
        return self._inner_cache.full_protected_size()

    def swa_protected_size(self) -> int:
        return self._inner_cache.swa_protected_size()

    def total_size(self) -> int:
        return self._inner_cache.total_size()

    def pretty_print(self) -> None:
        return self._inner_cache.pretty_print()

    def ready_to_load_host_cache(self) -> Any:
        """Seal this batch's layerwise loads and name the slot forward waits on.

        Overrides the delegation to ``_inner_cache``: the layerwise counter
        belongs to *this* object's connector, not to the inner radix cache,
        which has no FlexKV state at all and would always answer -1.

        -1 when nothing was loaded, when layerwise is off, or when the
        pipelined path is off -- in which case the connector keeps tracking
        the single live slot itself, exactly as before.
        """
        if not self.flexkv_connector.enable_layerwise:
            # Deferred non-layerwise restores: the batch-wide wait belongs
            # here, immediately before the forward that reads those slots.
            self.seal_deferred_restores()
            return self._inner_cache.ready_to_load_host_cache()
        restores = self.__dict__.get("_mamba_restores", {})
        ready = not any(restore.failed for restore in restores.values())
        if self._mamba is not None:
            ready = self.flexkv_connector.sync_load_ready(ready)
        if not ready:
            raise RuntimeError("FlexKV Mamba restore failed; reset is required")
        try:
            counter_id = self._seal_layerwise_restores()
            for restore in restores.values():
                if not restore.layerwise_sealed:
                    # prepare_for_extend collects state indices and COW/clear flags
                    # after seal; per-layer waits fence reads, not slot release.
                    self._adopt_mamba_restore(restore)
                    restore.layerwise_sealed = True
        except Exception:
            for restore in restores.values():
                if not restore.layerwise_sealed:
                    restore.failed = True
            raise
        return counter_id

    def _seal_layerwise_restores(self) -> int:
        if self._batch_restore_mappings:
            rids = self._pending_layerwise_restore_rids
            error = None
            try:
                for rid in rids:
                    lease = self._restore_leases.get(rid)
                    if lease is None:
                        lease = next(
                            (item for item in self._aborted_restore_leases.values()
                             if item.rid == rid),
                            None,
                        )
                    if lease is None:
                        raise RuntimeError(
                            "Deferred FlexKV restore lost its allocation lease"
                        )
                    self._fence_restore_destinations(lease.device_indices)
            except Exception as exc:
                error = exc
            ready = int(error is None)
            sync_ctx = self.flexkv_connector._sync_ctx
            if self._mamba is not None:
                if sync_ctx.needs_sync_without_pp:
                    ready = sync_ctx.all_reduce_min(ready, skip_pp=True)
            elif sync_ctx.needs_sync:
                ready = sync_ctx.all_reduce_min(ready)
            if not ready:
                if error is not None:
                    raise error
                raise RuntimeError(
                    "Another rank rejected deferred FlexKV restore readiness"
                )
            self.flexkv_connector.flush_layerwise_loads(rids)
            self._pending_layerwise_restore_rids = []
        return self.flexkv_connector.seal_layerwise_batch()

    def seal_deferred_restores(self) -> int:
        """Await every non-layerwise restore this batch submitted, in one RPC.

        This is the batch-wide counterpart of the layerwise seal: the restore
        H2D is submitted during admission (so it overlaps the forward that is
        already running) and its completion is only awaited here, immediately
        before the batch that consumes those slots is handed to the forward.
        Returns the number of restores that failed; the caller must not run a
        batch whose admission was planned on slots that never landed.
        """
        if self.flexkv_connector.enable_layerwise:
            return 0
        restores = self.__dict__.get("_mamba_restores", {})
        if any(item.failed for item in restores.values()):
            raise RuntimeError("FlexKV Mamba restore failed; reset is required")
        try:
            failed = self.flexkv_connector.flush_pending_retrieves()
            if failed:
                raise RuntimeError(
                    f"FlexKV restore did not complete for {failed} request(s) in "
                    "this batch; their slots cannot be proven loaded"
                )
        except Exception:
            for restore in restores.values():
                restore.failed = True
                restore.req.mamba_branching_seqlen = restore.marker.mamba_branching_seqlen
            # Do not infer per-request DMA completion from a batch failure.
            # Reset fences all writes before freeing either allocation ledger.
            raise
        for generation in list(restores):
            self._finish_mamba_restore(generation, success=True)
        return failed

    def set_layerwise_consumer(self, counter_id: int) -> None:
        """Point the forward about to run at its batch's slot."""
        if self.flexkv_connector.enable_layerwise:
            self.flexkv_connector.activate_layerwise_consumer(counter_id)

    @property
    def layerwise_pipelined(self) -> bool:
        return (
            self.flexkv_connector.enable_layerwise
            and self.flexkv_connector.layerwise_pipelined
        )

    def layerwise_consumer_hook(self) -> "_FlexKVHybridLayerConsumerHook":
        """A hook shaped like sglang's hicache layer counter.

        Reuses the existing ``set_hicache_consumer`` delivery point rather
        than adding a parallel one; see the FlexKVRadixCache equivalent.
        """
        return _FlexKVHybridLayerConsumerHook(self)

    def take_events(self) -> list[Any]:
        return self._inner_cache.take_events()

    def swa_reprefill_tail_tokens(self) -> int:
        return self._inner_cache.swa_reprefill_tail_tokens()

    def supports_streaming_session(self) -> bool:
        return self._inner_cache.supports_streaming_session()

    def release_session(self, session_id: str) -> None:
        self._inner_cache.release_session(session_id)

    def release_radix_session(self, session_id: str) -> None:
        self._inner_cache.release_radix_session(session_id)

    def session_held_tokens(self, active_pool_idxs: Optional[set] = None) -> int:
        return self._inner_cache.session_held_tokens(active_pool_idxs)

    def session_held_full_tokens(self, active_pool_idxs: Optional[set] = None) -> int:
        return self._inner_cache.session_held_full_tokens(active_pool_idxs)

    def session_held_swa_tokens(self, active_pool_idxs: Optional[set] = None) -> int:
        return self._inner_cache.session_held_swa_tokens(active_pool_idxs)

    def session_held_req_count(self, active_pool_idxs: Optional[set] = None) -> int:
        return self._inner_cache.session_held_req_count(active_pool_idxs)

    def session_held_mamba_slots(self, active_pool_idxs: Optional[set] = None) -> int:
        return self._inner_cache.session_held_mamba_slots(active_pool_idxs)

    def is_chunk_cache(self) -> bool:
        return self._inner_cache.is_chunk_cache()

    def is_tree_cache(self) -> bool:
        return self._inner_cache.is_tree_cache()

    def available_and_evictable_str(self) -> str:
        return self._inner_cache.available_and_evictable_str()

    def init_metrics_collector(self) -> None:
        self._inner_cache.init_metrics_collector()

    def _empty_indices(self) -> torch.Tensor:
        return torch.empty((0,), dtype=torch.int64, device=self.device)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        inner = self.__dict__.get("_inner_cache")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)
