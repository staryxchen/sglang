"""SM120 row exchange over the NIC: every rank fetches the table rows it needs from the ranks that own them.

For a table sharded over the ranks (the Engram tables under TP: rank r owns the global rows [lo_r, hi_r)) and a rank that
needs n rows spread over all shards. The stock path gathers every rank's row ids to every rank (all-gather), has each rank
look up the rows it owns for ALL ranks' ids and returns them with a reduce-scatter: the collective moves world x n rows per
rank, all but 1 / world of them zeros, and takes two rings' latency.

Here the exchange is point to point, two hops over the NIC (GPU-initiated puts, as in the MegaMoE kernel), in one kernel:
  1. requests: a rank sends each owner the ids it needs from it;
  2. rows: every rank copies the rows it was asked for out of its shard and puts each requester exactly its rows.
A rank moves n ids and n rows in all, and nothing waits on a ring. The rows are copied as stored (bytes), so the result is
the table's own bytes.

Collective; build one before CUDA graph capture. lookup() is one kernel launch on the current stream (plus the output's
allocation): it can be captured in a CUDA graph.
"""
import os

import torch
import torch.distributed as dist

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csrc', 'sm120_row_xch.cu')
_SIG = 0  # GIN signals of this exchange's own session: _SIG + source rank (requests), _SIG + world + source rank (rows)


class Sm120RowExchange:
    def __init__(self, fp4, group: dist.ProcessGroup, row_bytes: int, cap: int):
        """fp4: the loaded sm120_fp4 module (its NIC session and build helper are reused). row_bytes: bytes of one row as
        exchanged (a multiple of 8). cap: the most rows one rank asks for in one lookup."""
        self.rank, self.world, self.cap, self.rb = group.rank(), group.size(), int(cap), int(row_bytes)
        W = self.world
        assert 1 < W <= 32 and row_bytes % 8 == 0 and cap >= 1, (W, row_bytes, cap)
        dist.barrier(group=group)  # ProcessGroupNCCL creates its communicator lazily
        backend = group._get_backend(torch.device('cuda'))
        if not hasattr(backend, '_comm_ptr'):
            raise RuntimeError('the row exchange needs a ProcessGroupNCCL group')
        comm = int(backend._comm_ptr())
        session = fp4._gin_session(W)
        gin_type = int(session.gin_type(comm, self.rank, W))
        if gin_type not in fp4._GIN_BUILDS:
            raise RuntimeError(f'the row exchange needs NCCL GIN (GIN type {gin_type})')
        req, row = W * (self.cap + 1) * 8, W * self.cap * self.rb
        self._off = (0, req, 2 * req, 2 * req + row)  # requests out / in [W][cap + 1] int64, rows out / in [W][cap][rb]
        self.window_bytes = 2 * req + 2 * row
        handle = session.create(comm, self.rank, W, (self.window_bytes + 4095) // 4096 * 4096, fp4._GIN_CONTEXTS)
        base, win, dev_comm, contexts = (int(v) for v in session.info(handle))
        if not dev_comm:
            session.destroy(handle)
            raise RuntimeError('the NCCL communicator has no GIN device communicator')
        self.gin_name = fp4._GIN_BUILDS[gin_type][0]
        self.ext = fp4._build('sm120_row_xch_gin_' + self.gin_name, _SRC,
                              ['-D_CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE', *fp4._GIN_BUILDS[gin_type][1]], True)
        dev = torch.device('cuda')
        self.seen = torch.zeros(2, W, dtype=torch.int64, device=dev)
        self.err = torch.zeros(1, dtype=torch.int32, device=dev)
        self._idx = torch.zeros(W, self.cap, dtype=torch.int32, device=dev)  # the kernel's scratch
        self._none = torch.empty(0, dtype=torch.int64, device=dev)
        self._gin = (dev_comm, win, contexts, base)
        self._session = (session, handle)
        dist.barrier(group=group)

    def lookup(self, ids: torch.Tensor, bounds: torch.Tensor, src0: int, bytes0: int, src1: int = 0, bytes1: int = 0,
               stamps: torch.Tensor = None, wide_loads: bool = True) -> torch.Tensor:
        """ids [n] int64 on the device (n <= cap): the global rows this rank needs. bounds [world, 2] int64 on the device:
        first and end row of every rank's shard (disjoint). src0 / src1: addresses of this rank's shard, two arrays with
        bytes0 / bytes1 bytes per row (bytes0 + bytes1 = row_bytes, multiples of 8, 8-byte aligned). Returns the rows
        [n, row_bytes] uint8 (zeros for an id no rank owns)."""
        dev_comm, win, nctx, base = self._gin
        assert bytes0 + bytes1 == self.rb and bytes0 % 8 == 0 and bytes1 % 8 == 0, (bytes0, bytes1, self.rb)
        out = torch.zeros((ids.numel(), self.rb), dtype=torch.uint8, device=ids.device)
        self.ext.lookup(dev_comm, win, nctx, self.world, self.rank, _SIG, ids, bounds, self.seen, self.err, self._idx, base, *self._off,
                        self.cap, int(src0), bytes0 // 8, int(src1), bytes1 // 8, out, self._none if stamps is None else stamps, bool(wide_loads))
        return out

    def error(self) -> int:
        """Non-zero after a wait timed out (a peer missing or stuck)."""
        return int(self.err.item())

    def destroy(self) -> None:
        """Collective: release the NCCL window before the process group is destroyed."""
        if self._session is not None:
            torch.cuda.synchronize()
            self._session[0].destroy(self._session[1])
            self._session = None
