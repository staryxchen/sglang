# SPDX-License-Identifier: Apache-2.0
"""Opt-in hierarchical DP collectives with explicitly owned CUDA IPC resources.

Gather is byte preserving, including integer token IDs. Reduce-scatter uses
FP32 accumulation inside each local BF16 stage and rounds between stages; it
is not numerically equivalent to every flat NCCL reduction order. Calls sharing
an instance must be ordered on one stream (or by explicit stream dependencies).
"""

import logging
import socket

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_parallel,
    get_resources,
)

logger = logging.getLogger(__name__)


def _check_collective_error(error, group):
    errors = [None] * dist.get_world_size(group)
    dist.all_gather_object(errors, error, group=group)
    if any(item is not None for item in errors):
        raise RuntimeError(f"Hierarchical DP initialization failed: {errors}")


class _OneShotStep:
    """A fixed-capacity, double-buffered one-shot stage on a single host."""

    def __init__(
        self, module, cpu_group, size, rank, cap_bytes, device, blocks, threads
    ):
        from sglang.kernels.ops.communication.hier_dp import (
            FLAG_BYTES,
            IPC_HANDLE_BYTES,
            MAXB,
        )

        self.module = module
        self.size, self.rank = size, rank
        self.nmax = cap_bytes // 16
        self.blocks, self.threads = blocks, threads
        self.base = 0
        self.opened = []
        self.ctr = None
        try:
            error = None
            try:
                self.ctr = torch.zeros(MAXB, dtype=torch.int32, device=device)
                self.base = module.alloc_buf(FLAG_BYTES + 2 * size * cap_bytes)
                handle = torch.empty(IPC_HANDLE_BYTES, dtype=torch.uint8, device="cpu")
                module.get_handle(self.base, handle)
            except Exception as exc:
                error = str(exc)
            _check_collective_error(error, cpu_group)
            handles = [torch.empty_like(handle) for _ in range(size)]
            dist.all_gather(handles, handle, group=cpu_group)
            bases = []
            error = None
            try:
                for index, peer_handle in enumerate(handles):
                    if index == rank:
                        bases.append(self.base)
                    else:
                        pointer = module.open_handle(peer_handle)
                        self.opened.append(pointer)
                        bases.append(pointer)
            except Exception as exc:
                error = str(exc)
            _check_collective_error(error, cpu_group)
            self.flags = bases
            self.data = [pointer + FLAG_BYTES for pointer in bases]
            torch.cuda.synchronize(device)
            dist.barrier(group=cpu_group)
        except Exception:
            self.close_mappings()
            # All members observed the stage's failure before releasing owners.
            dist.barrier(group=cpu_group)
            self.free()
            raise

    def __call__(self, is_ag, inp, out, chunk_bytes, mapping=None, nsub=0, sub_bytes=0):
        from sglang.kernels.ops.communication.hier_dp import hier_dp_exchange

        hier_dp_exchange(
            is_ag,
            self.data,
            self.flags,
            inp,
            out,
            self.ctr,
            self.rank,
            chunk_bytes // 16,
            self.nmax,
            self.blocks,
            self.threads,
            mapping,
            nsub,
            sub_bytes // 16,
        )

    def close_mappings(self):
        while self.opened:
            self.module.close_handle(self.opened.pop())

    def free(self):
        if self.base:
            self.module.free_buf(self.base)
            self.base = 0
        self.ctr = None


class HierDpComm:
    """World-wide DP gather/scatter using node, socket-cross and socket stages."""

    def __init__(self):
        from sglang.srt.distributed.parallel_state import get_world_group

        self.tp = get_parallel().tp_group
        self.world = get_world_group()
        self.rank = dist.get_rank()
        self.W = dist.get_world_size()
        self.dev = torch.device("cuda", torch.cuda.current_device())
        self.node_gc = None
        self.cpu_groups = []
        self.steps = []
        self.ag_s = self.rs_s = self.ag_l = self.rs_l = None
        self.map = None
        self.input_stage = self.output_stage = self.node_mid = self.socket_mid = None
        self.n_ag = self.n_rs = 0
        self.closed = False
        try:
            self._initialize()
        except Exception:
            self.destroy()
            raise

    def _initialize(self):
        from sglang.kernels.ops.communication.hier_dp import MAXB, MAXR, _load_module
        from sglang.srt.distributed.parallel_state import init_model_parallel_group

        if list(self.tp.ranks) != list(range(self.W)):
            raise RuntimeError("Hierarchical DP requires TP ranks to equal world ranks")
        hosts = [None] * self.W
        dist.all_gather_object(hosts, socket.gethostname(), group=self.world.cpu_group)
        self.rpn = hosts.count(hosts[0])
        if self.W % self.rpn:
            raise RuntimeError(f"Uneven hierarchical DP ranks per node: {hosts}")
        self.N = self.W // self.rpn
        if any(hosts[r] != hosts[(r // self.rpn) * self.rpn] for r in range(self.W)):
            raise RuntimeError(
                f"Hierarchical DP requires contiguous ranks per node: {hosts}"
            )
        if len({hosts[n * self.rpn] for n in range(self.N)}) != self.N:
            raise RuntimeError(f"Duplicate hierarchical DP host blocks: {hosts}")
        self.G = envs.SGLANG_HIER_DP_GPUS_PER_SOCKET.get()
        max_tokens = envs.SGLANG_HIER_DP_MAX_TOKENS.get()
        max_row_bytes = envs.SGLANG_HIER_DP_MAX_ROW_BYTES.get()
        blocks = envs.SGLANG_HIER_DP_BLOCKS.get()
        threads = envs.SGLANG_HIER_DP_THREADS.get()
        self.cap_rank_bytes = max_tokens * max_row_bytes
        if not 2 <= self.G <= MAXR or self.rpn % self.G:
            raise RuntimeError(
                f"Invalid GPUs per socket {self.G} for {self.rpn} ranks per node"
            )
        self.S = self.rpn // self.G
        if not 1 <= self.S <= MAXR:
            raise RuntimeError(
                f"Hierarchical DP supports at most {MAXR} sockets per node"
            )
        if max_tokens <= 0 or max_row_bytes <= 0 or self.cap_rank_bytes % 16:
            raise RuntimeError(
                "Hierarchical DP capacity must be positive and 16-byte aligned"
            )
        if not 1 <= blocks <= MAXB or not 32 <= threads <= 1024 or threads % 32:
            raise RuntimeError(
                "Hierarchical DP needs 1..64 blocks and 32..1024 warp-aligned threads"
            )

        module = None
        error = None
        try:
            module = _load_module()
            cap = self.cap_rank_bytes
            # Shared scratch is safe because calls are ordered. Byte storage keeps
            # AG independent of dtype; RS views the same intermediates as BF16.
            self.input_stage = torch.empty(
                self.W * cap, dtype=torch.uint8, device=self.dev
            )
            self.output_stage = torch.empty(
                self.W * cap, dtype=torch.uint8, device=self.dev
            )
            self.node_mid = torch.empty(
                self.N * cap, dtype=torch.uint8, device=self.dev
            )
            self.socket_mid = torch.empty(
                self.N * self.S * cap, dtype=torch.uint8, device=self.dev
            )
            mapping = [
                node * self.rpn + socket_index * self.G + lane
                for lane in range(self.G)
                for socket_index in range(self.S)
                for node in range(self.N)
            ]
            self.map = torch.tensor(mapping, dtype=torch.int32, device=self.dev)
        except Exception as exc:
            error = str(exc)
        _check_collective_error(error, self.world.cpu_group)
        self.nsub = self.S * self.N
        backend = dist.get_backend(self.world.device_group)
        if self.N > 1:
            self.node_gc = init_model_parallel_group(
                [
                    [node * self.rpn + lane for node in range(self.N)]
                    for lane in range(self.rpn)
                ],
                self.world.local_rank,
                backend,
                use_pynccl=True,
                use_custom_allreduce=False,
                use_mscclpp=False,
                use_torch_symm_mem_allreduce=False,
                use_message_queue_broadcaster=False,
                group_name="hier_dp_node",
            )
            pc = self.node_gc.pynccl_comm
            _check_collective_error(
                None
                if pc is not None and pc.available
                else "Hierarchical DP requires PyNccl",
                self.world.cpu_group,
            )

        cross_group = socket_group = None
        if self.S > 1:
            for node in range(self.N):
                for lane in range(self.G):
                    ranks = [
                        node * self.rpn + socket_index * self.G + lane
                        for socket_index in range(self.S)
                    ]
                    group = dist.new_group(ranks, backend="gloo")
                    if self.rank in ranks:
                        self.cpu_groups.append(group)
                        cross_group = group
        for node in range(self.N):
            for socket_index in range(self.S):
                ranks = [
                    node * self.rpn + socket_index * self.G + lane
                    for lane in range(self.G)
                ]
                group = dist.new_group(ranks, backend="gloo")
                if self.rank in ranks:
                    self.cpu_groups.append(group)
                    socket_group = group

        def make_step(group, size, rank, capacity):
            step = None
            error = None
            try:
                step = _OneShotStep(
                    module, group, size, rank, capacity, self.dev, blocks, threads
                )
                self.steps.append(step)
            except Exception as exc:
                error = str(exc)
            _check_collective_error(error, self.world.cpu_group)
            return step

        socket_rank = (self.rank % self.rpn) // self.G
        lane = self.rank % self.G
        if self.S > 1:
            self.ag_s = make_step(cross_group, self.S, socket_rank, self.N * cap)
            self.rs_s = make_step(cross_group, self.S, socket_rank, self.N * cap)
        self.ag_l = make_step(socket_group, self.G, lane, self.N * self.S * cap)
        self.rs_l = make_step(socket_group, self.G, lane, self.N * self.S * cap)
        torch.cuda.synchronize(self.dev)
        if self.rank == 0:
            logger.info(
                "Hierarchical DP ready: world=%d nodes=%d sockets/node=%d GPUs/socket=%d capacity/rank=%d",
                self.W,
                self.N,
                self.S,
                self.G,
                self.cap_rank_bytes,
            )

    def can_ag(self, out, inp):
        # These metadata are globally identical under MAX_LEN padding. Layout
        # differences are staged, never used for rank-local collective fallback.
        if (
            self.closed
            or inp.dim() < 1
            or out.dim() != inp.dim()
            or inp.dtype != out.dtype
        ):
            return False
        rows = inp.shape[0]
        if rows <= 0 or out.shape[0] != self.W * rows or out.shape[1:] != inp.shape[1:]:
            return False
        nbytes = inp.numel() * inp.element_size()
        return (
            nbytes > 0
            and nbytes % 16 == 0
            and nbytes <= self.cap_rank_bytes
            and inp.is_cuda
        )

    def can_rs(self, out, inp):
        if self.closed or inp.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
            return False
        if inp.dim() != 2 or out.dim() != 2:
            return False
        rows = out.shape[0]
        if rows <= 0 or inp.shape[0] != self.W * rows or inp.shape[1:] != out.shape[1:]:
            return False
        nbytes = out.numel() * out.element_size()
        return (
            nbytes > 0
            and nbytes % 16 == 0
            and nbytes <= self.cap_rank_bytes
            and inp.is_cuda
        )

    @staticmethod
    def _ok_layout(tensor):
        return tensor.is_contiguous() and tensor.data_ptr() % 16 == 0

    @staticmethod
    def _view(storage, nbytes, dtype=torch.uint8, shape=None):
        tensor = storage[:nbytes].view(dtype)
        return tensor if shape is None else tensor.view(shape)

    def _stage(self, out, inp):
        if inp.device != self.dev or out.device != self.dev:
            raise RuntimeError(f"Hierarchical DP tensors must reside on {self.dev}")
        if not self._ok_layout(inp):
            staged = self._view(
                self.input_stage, inp.numel() * inp.element_size(), inp.dtype, inp.shape
            )
            staged.copy_(inp)
            inp = staged
        target = out
        if not self._ok_layout(out):
            out = self._view(
                self.output_stage,
                out.numel() * out.element_size(),
                out.dtype,
                out.shape,
            )
        return out, inp, target

    def all_gather(self, out, inp):
        """Gather fixed-size rank blocks without interpreting their element dtype."""
        out, inp, target = self._stage(out, inp)
        rank_bytes = inp.numel() * inp.element_size()
        current = inp.view(-1).view(torch.uint8)
        chunk_bytes = rank_bytes
        if self.N > 1:
            intermediate = self._view(self.node_mid, self.N * chunk_bytes)
            pc = self.node_gc.pynccl_comm
            with pc.change_state(enable=True):
                pc.all_gather(intermediate, current)
            current, chunk_bytes = intermediate, chunk_bytes * self.N
        if self.S > 1:
            intermediate = self._view(self.socket_mid, self.S * chunk_bytes)
            self.ag_s(True, current, intermediate, chunk_bytes)
            current, chunk_bytes = intermediate, chunk_bytes * self.S
        self.ag_l(
            True,
            current,
            out.view(-1).view(torch.uint8),
            chunk_bytes,
            self.map,
            self.nsub,
            rank_bytes,
        )
        if target is not out:
            target.copy_(out)
        self.n_ag += 1

    def reduce_scatter(self, out, inp):
        """BF16 sum with FP32 local accumulation and inter-stage BF16 rounding."""
        out, inp, target = self._stage(out, inp)
        rank_bytes = out.numel() * out.element_size()
        local = (
            out
            if self.S == self.N == 1
            else self._view(
                self.socket_mid, self.N * self.S * rank_bytes, torch.bfloat16
            )
        )
        self.rs_l(
            False,
            inp,
            local,
            self.N * self.S * rank_bytes,
            self.map,
            self.nsub,
            rank_bytes,
        )
        current = local
        if self.S > 1:
            intermediate = (
                out
                if self.N == 1
                else self._view(self.node_mid, self.N * rank_bytes, torch.bfloat16)
            )
            self.rs_s(False, current, intermediate, self.N * rank_bytes)
            current = intermediate
        if self.N > 1:
            pc = self.node_gc.pynccl_comm
            with pc.change_state(enable=True):
                pc.reduce_scatter(out, current)
        if target is not out:
            target.copy_(out)
        self.n_rs += 1

    def selftest(self):
        """Check byte/order/sum integrity, not general BF16 numerical equivalence."""
        # Sixteen bytes is the smallest supported rank block. Values stay small
        # enough to sum exactly in BF16, even for unusually large world sizes.
        gathered = torch.empty((2 * self.W,), dtype=torch.int64, device=self.dev)
        reference = torch.empty_like(gathered)
        reduced = torch.empty((1, 8), dtype=torch.bfloat16, device=self.dev)
        reduced_reference = torch.empty_like(reduced)
        valid = True
        for repeat in range(3):
            token_ids = torch.tensor(
                [self.rank, self.rank + (1 << 40) + repeat],
                dtype=torch.int64,
                device=self.dev,
            )
            dist.all_gather_into_tensor(
                reference, token_ids, group=self.tp.device_group
            )
            self.all_gather(gathered, token_ids)
            values = torch.arange(self.W * 8, device=self.dev).reshape(self.W, 8)
            values = ((values + self.rank + repeat) % 3 - 1).to(torch.bfloat16)
            if self.rank >= 128:
                values.zero_()
            dist.reduce_scatter_tensor(
                reduced_reference, values, group=self.tp.device_group
            )
            self.reduce_scatter(reduced, values)
            torch.cuda.synchronize(self.dev)
            valid = (
                bool(
                    torch.equal(gathered, reference)
                    and torch.equal(reduced, reduced_reference)
                )
                and valid
            )
        status = torch.tensor([int(valid)], dtype=torch.int32, device="cpu")
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=self.world.cpu_group)
        self.n_ag = self.n_rs = 0
        return bool(status.item())

    def destroy(self):
        """Collectively close mappings before freeing owners or process groups."""
        if self.closed:
            return
        torch.cuda.synchronize(self.dev)
        dist.barrier(group=self.world.cpu_group)
        for step in self.steps:
            step.close_mappings()
        dist.barrier(group=self.world.cpu_group)
        for step in self.steps:
            step.free()
        self.steps.clear()
        self.ag_s = self.rs_s = self.ag_l = self.rs_l = None
        self.map = None
        self.input_stage = self.output_stage = self.node_mid = self.socket_mid = None
        for group in reversed(self.cpu_groups):
            dist.destroy_process_group(group)
        self.cpu_groups.clear()
        if self.node_gc is not None:
            pc = self.node_gc.pynccl_comm
            if pc is not None and pc.available:
                pc.nccl.ncclCommDestroy(pc.comm)
                pc.available = False
                pc.disabled = True
            self.node_gc.destroy()
            self.node_gc = None
        self.closed = True


def initialize_hier_dp():
    """Initialize once after DP topology setup; the default-off path is inert."""
    if not envs.SGLANG_ENABLE_HIER_DP_COMM.get():
        return
    resources = get_resources()
    if resources.hier_dp_comm is not None:
        return
    from sglang.srt.distributed.parallel_state import get_world_group

    parallel = get_parallel()
    world = get_world_group()
    configuration = None
    error = None
    try:
        configuration = (
            parallel.attn_tp_size,
            parallel.attn_cp_size,
            parallel.attn_dp_size,
            parallel.tp_size,
            parallel.pp_size,
            tuple(parallel.tp_group.ranks),
            get_device().device,
            get_exec().deterministic.enable_deterministic_inference,
            envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get(),
            get_disagg().enable_pdmux,
            envs.SGLANG_HIER_DP_GPUS_PER_SOCKET.get(),
            envs.SGLANG_HIER_DP_MAX_TOKENS.get(),
            envs.SGLANG_HIER_DP_MAX_ROW_BYTES.get(),
            envs.SGLANG_HIER_DP_BLOCKS.get(),
            envs.SGLANG_HIER_DP_THREADS.get(),
            envs.SGLANG_HIER_DP_SELFTEST.get(),
            torch.cuda.is_available(),
            bool(torch.version.hip),
        )
    except Exception as exc:
        error = str(exc)
    _check_collective_error(error, world.cpu_group)
    size = dist.get_world_size()
    supported = (
        parallel.attn_tp_size == parallel.attn_cp_size == parallel.pp_size == 1
        and parallel.attn_dp_size == parallel.tp_size == size
        and tuple(parallel.tp_group.ranks) == tuple(range(size))
        and get_device().device == "cuda"
        and torch.cuda.is_available()
        and not torch.version.hip
        and not get_exec().deterministic.enable_deterministic_inference
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        and not get_disagg().enable_pdmux
    )
    configurations = [None] * size
    dist.all_gather_object(
        configurations, (supported, configuration), group=world.cpu_group
    )
    if not all(item[0] for item in configurations):
        if dist.get_rank() == 0:
            logger.warning(
                "Hierarchical DP disabled: requires CUDA, attn_tp=attn_cp=pp=1, "
                "attn_dp=tp=world, world-ordered TP ranks, and no deterministic inference or PD multiplexing"
            )
        return
    if any(item[1] != configuration for item in configurations):
        raise RuntimeError(
            f"Inconsistent hierarchical DP topology/environment: {configurations}"
        )
    comm = HierDpComm()
    try:
        if envs.SGLANG_HIER_DP_SELFTEST.get():
            if not comm.selftest():
                comm.destroy()
                if comm.rank == 0:
                    logger.error(
                        "Hierarchical DP integer integrity selftest failed; backend disabled"
                    )
                return
            if comm.rank == 0:
                logger.info(
                    "Hierarchical DP integer integrity selftest passed (not BF16 numerical equivalence)"
                )
    except Exception:
        comm.destroy()
        raise
    resources.hier_dp_comm = comm


def destroy_hier_dp():
    """Release the runtime-owned instance before model parallel groups disappear."""
    resources = get_resources()
    comm = resources.hier_dp_comm
    if comm is not None:
        comm.destroy()
        resources.hier_dp_comm = None
