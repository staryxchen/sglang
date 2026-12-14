# Unit test of the point-to-point row exchange (sm120_row_xch) against the collective path it would replace, on a synthetic
# sharded table with the Engram lookup's shape: every rank needs N rows (N = tokens per rank x hash columns) spread over all
# ranks' shards; a row is B0 bytes from one array and B1 bytes from another (fp8 codes and block-scale bytes).
#   torchrun ... xch_test.py [tokens per rank=96] [hash columns=24] [B0=256] [B1=8] [replays=300]
# Checks that both paths return exactly the expected bytes (random ids, all ids in one shard, one repeated id; eagerly and
# replayed from a CUDA graph with new ids) and prints microseconds per lookup for each (CUDA events around graph replays),
# plus where the time goes inside the exchange kernel. HOST=1: the shard lives in registered host memory (read at its host
# address, as the Engram host tables are). Lines start with XCH. Synthetic data only.
import importlib.util
import os
import sys

import torch
import torch.distributed as dist

ROOT = os.environ.get('SGLANG_SM120_MEGA_MOE_DIR', '').strip()


def _load(name):
    if not ROOT:
        import importlib
        return importlib.import_module(f'sglang.kernels.ops.moe.sm120_megamoe.{name}')
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'deep_gemm', 'mega', f'{name}.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    arg = lambda i, d: int(sys.argv[i]) if len(sys.argv) > i else d
    tok, cols, b0, b1, reps = arg(1, 96), arg(2, 24), arg(3, 256), arg(4, 8), arg(5, 300)
    rb = b0 + b1
    lr = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(lr)
    dist.init_process_group('nccl', device_id=torch.device('cuda', lr))
    rank, world = dist.get_rank(), dist.get_world_size()
    fp4 = _load('sm120_fp4'); xch = _load('sm120_row_xch')
    dev = torch.device('cuda')
    n = tok * cols
    R = 20000                                                    # rows per shard (synthetic)
    bounds = torch.stack([torch.arange(world) * R, (torch.arange(world) + 1) * R], 1).to(torch.int64).contiguous().to(dev)
    col = torch.arange(rb, dtype=torch.int64, device=dev)

    def row_bytes(g):                                            # the table's content, by global row id: any rank can compute any row
        return (((g[:, None] * 2654435761) >> 7) + col[None, :] * 37 + (g[:, None] % 251)).bitwise_and(255).to(torch.uint8)

    table = row_bytes(torch.arange(rank * R, (rank + 1) * R, dtype=torch.int64, device=dev))   # this rank's shard [R, rb]
    t0, t1 = table[:, :b0].contiguous(), table[:, b0:].contiguous()                           # stored as two arrays
    p0, p1 = t0.data_ptr(), t1.data_ptr()
    host = os.environ.get('HOST', '0') == '1'
    if host:  # the shard in pinned host memory, read by the kernel at its host address (as the Engram host tables are)
        h0, h1 = t0.cpu(), t1.cpu()
        for h in (h0, h1):
            err = torch.cuda.cudart().cudaHostRegister(h.data_ptr(), h.numel(), 0)
            assert int(err) == 0, f'cudaHostRegister failed: {err}'
        p0, p1 = h0.data_ptr(), h1.data_ptr()
        assert p0 % 8 == 0 and p1 % 8 == 0

    gen = torch.Generator(device=dev).manual_seed(4242 + rank)
    ids = torch.empty(n, dtype=torch.int64, device=dev)

    def new_ids(kind='random'):
        if kind == 'random':
            ids.copy_(torch.randint(0, world * R, (n,), generator=gen, device=dev))
        elif kind == 'one shard':                                # the worst case for one pair: every id owned by the next rank
            ids.copy_(torch.randint(0, R, (n,), generator=gen, device=dev) + ((rank + 1) % world) * R)
        else:                                                    # one repeated id
            ids.fill_(int(torch.randint(0, world * R, (1,), generator=gen, device=dev)))

    ex = xch.Sm120RowExchange(fp4, dist.group.WORLD, rb, n)
    out_p2p = torch.empty(n, rb, dtype=torch.uint8, device=dev)
    out_col = torch.empty(n, rb, dtype=torch.uint8, device=dev)
    ids_all = torch.empty(world * n, dtype=torch.int64, device=dev)
    stamps = torch.zeros(world, 6, dtype=torch.int64, device=dev)

    def p2p(st=None):
        out_p2p.copy_(ex.lookup(ids, bounds, p0, b0, p1, b1, stamps=st, wide_loads=os.environ.get('WIDE', '1') == '1'))

    def collective():                                            # the stock shape: all-gather the ids, look up for all ranks, reduce-scatter
        dist.all_gather_into_tensor(ids_all, ids)
        mine = (ids_all >= rank * R) & (ids_all < (rank + 1) * R)
        dense = table.index_select(0, (ids_all - rank * R).clamp(0, R - 1)) * mine[:, None]
        dist.reduce_scatter_tensor(out_col.view(torch.int32), dense.view(torch.int32))

    ok = True
    for kind in ('random', 'one shard', 'one id', 'random'):     # eager
        new_ids(kind); p2p(); collective(); torch.cuda.synchronize()
        want = row_bytes(ids)
        ok = ok and bool((out_p2p == want).all()) and bool((out_col == want).all())
    assert ex.error() == 0, 'row exchange: a wait timed out'
    dist.barrier()

    def timed(fn, out):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        dist.barrier()
        good = True
        for kind in ('random', 'one shard', 'random'):           # replays with new ids: the graph reads them at run time
            new_ids(kind); g.replay(); torch.cuda.synchronize()
            good = good and bool((out == row_bytes(ids)).all())
            dist.barrier()
        for _ in range(30):
            g.replay()
        torch.cuda.synchronize(); dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            g.replay()
        b.record(); b.synchronize()
        dist.barrier()
        return a.elapsed_time(b) * 1e3 / reps, good

    t_p2p, ok_p2p = timed(p2p, out_p2p)
    t_col, ok_col = timed(collective, out_col)
    # where the time goes inside the exchange kernel: per pair (CTA), nanoseconds since the kernel's first CTA started
    ph = torch.zeros(20, 5, dtype=torch.float64, device=dev)
    for k in range(20):
        p2p(stamps); torch.cuda.synchronize()
        s = (stamps - stamps[:, 0].min()).double()
        other = torch.arange(world, device=dev) != rank
        ph[k] = torch.stack([s[other, 1].median(), s[other, 2].median(), s[other, 3].median(), s[other, 4].max(), s[:, 5].max()])
        dist.barrier()
    res = torch.cat([torch.tensor([t_p2p, t_col, float(ok and ok_p2p and ok_col), float(ex.error())], device=dev, dtype=torch.float64),
                     ph.median(0).values / 1e3])
    allr = [torch.zeros_like(res) for _ in range(world)]
    dist.all_gather(allr, res)
    if rank == 0:
        M = torch.stack(allr).cpu()
        med = lambda c: M[:, c].median().item()
        where = 'registered host memory' if host else 'device memory'
        print(f'XCH EP{world}: {tok} tokens x {cols} columns = {n} rows per rank, {rb} bytes per row | useful bytes per rank {n * rb / 1e6:.2f} MB, '
              f'the collective moves {world * n * rb / 1e6:.1f} MB per rank | window {ex.window_bytes / 1e6:.0f} MB | NIC backend {ex.gin_name} | shard in {where} | 16-byte loads {os.environ.get("WIDE", "1")}', flush=True)
        print(f'XCH exact bytes on every rank (random ids, one shard, one id; eager and graph replays; both paths): {bool(M[:, 2].min() == 1)} | timeouts: {int(M[:, 3].sum())}', flush=True)
        print(f'XCH point-to-point exchange: {med(0):.1f} us per lookup (min {M[:, 0].min().item():.1f}, max {M[:, 0].max().item():.1f} over the ranks)', flush=True)
        print(f'XCH all-gather + lookup for all ranks + reduce-scatter: {med(1):.1f} us per lookup (min {M[:, 1].min().item():.1f}, max {M[:, 1].max().item():.1f})', flush=True)
        print(f'XCH inside the exchange kernel (eager, us since its start; median over ranks): request posted {med(4):.1f} (median pair) | request arrived {med(5):.1f} | '
              f'rows posted {med(6):.1f} | last rows arrived {med(7):.1f} | done {med(8):.1f}', flush=True)
    torch.cuda.synchronize(); dist.barrier()
    ex.destroy()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
