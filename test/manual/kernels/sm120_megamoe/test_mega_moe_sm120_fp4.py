# SM120 W4A4 MegaMoE (deep_gemm/mega/sm120_fp4.py): MXFP4 and NVFP4.
#   torchrun --nproc_per_node=8 tests/test_mega_moe_sm120_fp4.py verify mxfp4 [small|readme|wide]
#       EP vs a quantization-exact reference, every tokens-per-item width (small: H512 / I256 / E128 / top-6;
#       readme: the README shape H3072 / I1280 / E384 / top-8; wide: H5120 / I256 / E128 / top-6, the token goes
#       out in several dispatch chunks)
#   torchrun --nproc_per_node=8 tests/test_mega_moe_sm120_fp4.py bench nvfp4 2 4 8 16 64 256 512 1024
#       cold-L2 kernel time, README shape (SHAPE=dsv41: DeepSeek-V4.1-Flash), global M tokens (TILE=8/16 forces the tokens per item); `w4a8` is this
#       kernel with MXFP8 activations; `stamps` instead of `bench` prints the per-phase kernel stamps
#   torchrun --nproc_per_node=8 tests/test_mega_moe_sm120_fp4.py two_slots w4a8_rm
#       two MoE shapes in one process on buffer slots 0 and 1 (DSV4.1's and its DSPARK draft model's), eager and in a
#       CUDA graph
#   Either mode takes a transport among its arguments (p2p, the default, or a transport table of
#   deep_gemm/mega/sm120_fp4.py TRANSPORTS: all_gin / all_lsa / lsa_where_reachable / auto / tuned), e.g.
#   `verify mxfp4 small all_gin` (every other rank over the NIC, which a single host can exercise), or an explicit
#   table `cells=0,1,2,...` (world x world: 0 self, 1 P2P, 2 NIC). Two hosts (EP16):
#   sm120_6000d/bench/run_ep16.sh.
# The reference applies the kernel's quantization to the activations and to the SwiGLU output:
#   MXFP4: per 32, scale 2^ceil(log2(amax/6)), E2M1 round-to-nearest-even.
#   W4A8: per 32, scale 2^ceil(log2(amax/448)), E4M3.
#   NVFP4: per 16, scale E4M3(amax/6 / g) with the tensor's global scale g, E2M1 of v / (scale * g).
import importlib.util
import os
import statistics
import sys

import torch
import torch.distributed as dist


def _load(name):  # in-tree package by default; SGLANG_SM120_MEGA_MOE_DIR overrides with an external checkout
    root = os.environ.get('SGLANG_SM120_MEGA_MOE_DIR', '').strip()
    if not root:
        import importlib
        return importlib.import_module(f'sglang.kernels.ops.moe.sm120_megamoe.{name}')
    spec = importlib.util.spec_from_file_location(name, os.path.join(root, 'deep_gemm', 'mega', f'{name}.py'))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fp4 = _load('sm120_fp4')
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
LIMIT = 10.0
A1, A2 = 4.0 / 2688, 64.0 / 2688  # NVFP4 FC1 / FC2 input global scales (amax / (6 * 448))


def e2m1_rn(v):  # round to the E2M1 grid, nearest even code, saturating at 6
    a = v.abs().clamp(max=6.0)
    q = torch.where(a < 2, torch.round(a * 2) / 2, torch.where(a < 4, torch.round(a), torch.round(a / 2) * 2))
    return q * torch.sign(v)


def fp4_quant(x, fmt, gscale):  # quantize-dequantize along the last dim
    vec = fp4.FORMATS[fmt]
    s = x.unflatten(-1, (-1, vec))
    amax = s.abs().amax(-1, keepdim=True)
    if fmt.startswith('w4a8'):  # MXFP8: E4M3 values, scale 2^ceil(log2(amax/448))
        e = torch.where(amax > 0, torch.ceil(torch.log2(amax / 448)), torch.full_like(amax, -127.0)).clamp(-127, 127)
        sc = torch.exp2(e)
        return ((s / sc).clamp(-448, 448).to(torch.float8_e4m3fn).float() * sc).flatten(-2)
    if fmt.startswith('mxfp4'):  # 'mxfp4' and 'mxfp4_m' (the main-branch kernel source)
        e = torch.where(amax > 0, torch.ceil(torch.log2(amax / 6)), torch.full_like(amax, -127.0)).clamp(-127, 127)
        sc = torch.exp2(e)
        q = e2m1_rn(s / sc)
        return (q * sc).flatten(-2)
    sc = (amax / 6 * (1 / gscale)).clamp(max=448).to(torch.float8_e4m3fn).float()
    q = torch.where(sc > 0, e2m1_rn(s * ((1 / gscale) / sc)), torch.zeros_like(s))
    return (q * sc * gscale).flatten(-2)


def expert_codes(e, h, i, fmt):  # deterministic per global expert, checkpoint row order (gate rows then up rows)
    vec = fp4.FORMATS[fmt]
    gen = torch.Generator(device='cuda').manual_seed(1000 + e)
    lo, hi = (122, 126) if fmt != 'nvfp4' else (0x30, 0x40)  # UE8M0 2^-5..2^-2 / E4M3 0.5..1.875
    c13 = torch.randint(0, 16, (2 * i, h), device='cuda', dtype=torch.uint8, generator=gen)
    s13 = torch.randint(lo, hi, (2 * i, h // vec), device='cuda', dtype=torch.uint8, generator=gen)
    c2 = torch.randint(0, 16, (h, i), device='cuda', dtype=torch.uint8, generator=gen)
    s2 = torch.randint(lo, hi, (h, i // vec), device='cuda', dtype=torch.uint8, generator=gen)
    g = torch.rand(2, device='cuda', generator=gen) * 0.05 + 0.05  # NVFP4 W13 / W2 global scales
    return c13, s13, c2, s2, g


def to_checkpoint(codes):  # [..., K] codes -> [..., K/2] bytes, low nibble first
    return codes[..., 0::2] | (codes[..., 1::2] << 4)


def dq(codes, sf, fmt, g):
    vec = fp4.FORMATS[fmt]
    s = torch.exp2(sf.float() - 127) if fmt != 'nvfp4' else sf.view(torch.float8_e4m3fn).float() * g
    return E2M1.to(codes.device)[codes.long()] * s.repeat_interleave(vec, -1)


def reference(x, ids, wts, expert_of, i, fmt):
    xdq = fp4_quant(x.float(), fmt, A1)
    ref = torch.zeros(x.shape, device='cuda')
    for t in range(x.shape[0]):
        for k in range(ids.shape[1]):
            e = int(ids[t, k])
            if e < 0:
                continue
            c13, s13, c2, s2, g = expert_of(e)
            hh = dq(c13, s13, fmt, g[0]) @ xdq[t]
            gate, up = hh[:i].clamp(max=LIMIT), hh[i:].clamp(-LIMIT, LIMIT)
            act = fp4_quant((gate * torch.sigmoid(gate) * up)[None], fmt, A2)[0]
            y = dq(c2, s2, fmt, g[1]) @ act
            ref[t] += wts[t, k] * y.bfloat16().float()
    return ref


def routing(t, e, k, seed):
    gen = torch.Generator(device='cuda').manual_seed(seed)
    w, ids = torch.topk(torch.softmax(torch.randn(t, e, device='cuda', generator=gen), -1), k, -1)
    return ids.to(torch.int32).contiguous(), (w / w.sum(-1, keepdim=True)).float().contiguous()


SHAPES = {  # hidden, intermediate, experts, top-k
    'small': (512, 256, 128, 6),
    'readme': (3072, 1280, 384, 8),  # the README's validated shape (48 local experts at EP8)
    'wide': (5120, 256, 128, 6),
    'dsv41': (5120, 2304, 384, 6),  # DeepSeek-V4.1-Flash routed experts (bench: SHAPE=dsv41)
    'dsv41_draft': (5120, 2304, 128, 3),  # its DSPARK draft model's MoE
    'dsv41_eplb16': (5120, 2304, 400, 6),  # DeepSeek-V4.1-Flash with 16 redundant experts (EPLB)
}


def kernel_inputs(fmt, experts, up_first=False):
    swap = (lambda t: torch.cat(t.chunk(2, dim=1)[::-1], dim=1)) if up_first else (lambda t: t)  # W13 up rows first
    l1 = (swap(torch.stack([to_checkpoint(c[0]) for c in experts])), swap(torch.stack([c[1] for c in experts])))
    l2 = (torch.stack([to_checkpoint(c[2]) for c in experts]), torch.stack([c[3] for c in experts]))
    l1, l2 = fp4.transform_fp4_weights_for_mega_moe_sm120(l1, l2, fmt, up_first)
    gs = None
    if fmt == 'nvfp4':
        gs = fp4.nvfp4_global_scales(A1, A2, torch.stack([c[4][0] for c in experts]),
                                     torch.stack([c[4][1] for c in experts]))
    return l1, l2, gs


def show_transport(buf):
    if buf.rank == 0 and buf.transport != 'p2p':
        t = buf.transport_table
        print(f'transport {buf.transport}: table {t.name}, rank 0 reaches ranks '
              f'{[w for w in range(buf.world) if buf.gin_mask >> w & 1]} over the NIC, the others over P2P', flush=True)
        if buf.transport_report:
            r = buf.transport_report
            print('probe ({:.0f} KB per destination): '.format(r['bytes_per_dest'] / 1024) +
                  ', '.join(f"{c['name']} {c['ms'] * 1e3:.0f} us" for c in r['candidates']) +
                  f" -> {r['chosen']['name']}", flush=True)


def verify(fmt, shape, rank, world, group, transport):
    h, i, e, topk = SHAPES[shape]
    el = e // world
    codes = [expert_codes(rank * el + j, h, i, fmt) for j in range(el)]
    # also with W13 stored up rows first (w13_up_first): 'w4a8_rm' reads it that way at run time, the packed formats
    # get it through the weight transform alone
    weights = [(u, kernel_inputs(fmt, codes, u)) for u in ((False, True) if fmt != 'nvfp4' else (False,))]
    buf = fp4.Sm120Fp4MegaMoeBuffer(group, fmt, e, 128, topk, h, i, transport)
    show_transport(buf)
    worst = 0.0
    for trial, t in enumerate([1, 3, 8, 13, 64, 128] if shape == 'small' else [1, 3, 13, 40, 128]):
        ids, wts = routing(t, e, topk, 77 + 10 * trial + rank)
        if trial % 2 == 1:  # padding token: every k is -1
            ids[-1] = -1
        x = (torch.randn(t, h, device='cuda', generator=torch.Generator(device='cuda').manual_seed(5 + rank + trial))
             * 0.5).bfloat16()
        ref = reference(x, ids, wts, lambda g: expert_codes(g, h, i, fmt), i, fmt)
        for up_first, (l1, l2, gs) in weights:
            for tile in (0, 8, 16, 32) + ((64,) if fmt in fp4._MAIN_FORMATS else ()):  # 0: the automatic choice
                y = torch.zeros(t, h, device='cuda', dtype=torch.bfloat16)
                for _ in range(2):  # the second call checks the per-call state was reset
                    fp4.fp4_mega_moe_sm120(y, x, ids, wts, l1, l2, buf, gs, activation_clamp=LIMIT, tile_tokens=tile,
                                           w13_up_first=up_first and fmt == 'w4a8_rm')
                torch.cuda.synchronize()
                rel = ((y.float() - ref).norm() / ref.norm()).item()
                worst = max(worst, rel)
                print(f'{fmt} rank{rank} T={t} up_first={int(up_first)} tile={tile} err={buf.error()} rel_l2={rel:.2e}',
                      flush=True)
    w = torch.tensor([worst], device='cuda')
    dist.all_reduce(w, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(f'{fmt} {shape} EP{world} {transport if isinstance(transport, str) else "explicit"} VERIFY max rel_l2 {w.item():.2e}',
              'PASS' if w.item() < 2e-2 else 'FAIL', flush=True)
    buf.destroy()


STAMPS = [(8, 'route-push'), (1, 'dispatched'), (12, 'flag-sent'), (9, 'route-ok'), (10, 'map-ok'), (2, 'rows-ok'),
          (14, 'first-FC2'), (13, 'last-FC1'), (15, 'comb-release'), (3, 'work-end'), (4, 'comb-ok'), (5, 'end')]


def bench(fmt, rank, world, group, ms, transport, stamps=False):
    """README shape and method (the H20 / B200 tables' L2 flush): global M tokens over the
    ranks (one row per rank up to M = world), balanced routing with weight 1/top-k: copy s of global token g goes to
    rank s * world / top-k + g % (world / top-k) (rank s at EP8), local expert (g + 7 s) % EL; when top-k does not
    divide the world (DSV4.1's top-6 at EP8 / EP16): rank (g * top-k + s) % world, as balanced.
    Cold L2: 256 MB written before each graph replay, ranks released by a barrier, median of 30 replays, median over
    3 passes."""
    shape = os.environ.get('SHAPE', 'readme')
    h, i, e, topk = SHAPES[shape]
    el = e // world
    gen = torch.Generator(device='cuda').manual_seed(20261023 + rank)
    vec, sf = (32, 124) if fmt != 'nvfp4' else (16, 0x38)
    w13 = torch.randint(0, 256, (el, 2 * i, h // 2), device='cuda', dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (el, h, i // 2), device='cuda', dtype=torch.uint8, generator=gen)
    l1 = (w13, torch.full((el, 2 * i, h // vec), sf, device='cuda', dtype=torch.uint8))
    l2 = (w2, torch.full((el, h, i // vec), sf, device='cuda', dtype=torch.uint8))
    assert topk <= world, 'the balanced routing sends the top-k copies of a token to different ranks'
    stride = world // topk if world % topk == 0 else 0  # copy s of global token g goes to rank s * stride + g % stride
    dest = (lambda g, s: s * stride + g % stride) if stride else (lambda g, s: (g * topk + s) % world)
    cap = max(max(1, m // world) for m in ms)
    tile = int(os.environ.get('TILE', '0'))
    gs = fp4.nvfp4_global_scales(A1, A2, torch.full((el,), 0.06, device='cuda'),
                                 torch.full((el,), 0.06, device='cuda')) if fmt == 'nvfp4' else None
    buf = fp4.Sm120Fp4MegaMoeBuffer(group, fmt, e, cap, topk, h, i, transport)
    show_transport(buf)
    run_fn = lambda y, x, ids, w, st=None: fp4.fp4_mega_moe_sm120(y, x, ids, w, l1, l2, buf, gs,
                                                                  activation_clamp=LIMIT, tile_tokens=tile, stamps=st)
    flush = torch.empty(256 << 20, dtype=torch.uint8, device='cuda')
    for m in ms:
        rows = max(1, m // world)
        ids = torch.full((rows, topk), -1, dtype=torch.int32)
        for r in range(rows):
            gi = rank * rows + r
            if gi < m:
                ids[r] = torch.tensor([dest(gi, s) * el + (gi + 7 * s) % el for s in range(topk)],
                                      dtype=torch.int32)
        ids = ids.cuda()
        wts = torch.full((rows, topk), 1.0 / topk, device='cuda')
        x = (torch.randn(rows, h, device='cuda', generator=gen) * 0.1).bfloat16()
        y = torch.empty(rows, h, device='cuda', dtype=torch.bfloat16)
        for _ in range(3):
            run_fn(y, x, ids, wts)
        torch.cuda.synchronize()
        assert buf.error() == 0, f'rank {rank}: kernel error word {buf.error()}'
        if stamps:  # per-phase globaltimer stamps (us since this rank's first CTA start, max over CTAs) of the last of
            # 8 graph replays, cold L2 as below
            st = torch.zeros(4096, 16, dtype=torch.int64, device='cuda')
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_fn(y, x, ids, wts, st)
            torch.cuda.synchronize()
            dist.barrier()
            for _ in range(8):
                flush.fill_(1)
                torch.cuda.synchronize()
                dist.barrier()
                graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            del graph
            st = st[st[:, 0] > 0].double()
            t0 = st[:, 0].min()
            line = [f'{name} {((st[:, k][st[:, k] > 0].max() - t0) / 1e3).item():.1f}' for k, name in STAMPS
                    if (st[:, k] > 0).any()]
            if rank == 0:
                print(f'stamps {fmt} M{m} rank0: ' + ' | '.join(line), flush=True)
            continue
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_fn(y, x, ids, wts)
        dist.barrier()
        cold = []
        for _ in range(3):
            ts = []
            for k in range(32):
                flush.fill_(k)
                torch.cuda.synchronize()
                dist.barrier()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                graph.replay()
                b.record()
                b.synchronize()
                ts.append(a.elapsed_time(b) * 1e3)
            cold.append(statistics.median(ts[2:]))
        assert buf.error() == 0
        us = torch.tensor([statistics.median(cold)], device='cuda')
        allus = [torch.zeros_like(us) for _ in range(world)]
        dist.all_gather(allus, us)
        if rank == 0:
            print(f'{fmt} {shape} EP{world} {transport if isinstance(transport, str) else "explicit"} tile {tile or "auto"} M{m} (T/rank {rows}): gpu0 cold '
                  f'{allus[0].item():.1f} us | max-rank {max(a.item() for a in allus):.1f}', flush=True)
        del graph
        torch.cuda.synchronize()
        dist.barrier()
    buf.destroy()


def two_slots(fmt, rank, world, group, transport):
    """Two MoE shapes in one process (SGLang: the model's and its draft model's MoE): buffer slot 0 'dsv41' at 96
    tokens per rank, slot 1 'dsv41_draft' at 80, called in turn eagerly and from one CUDA graph."""
    bufs = []
    fmts = (fmt, os.environ.get('FMT1', fmt))  # FMT1: another format for slot 1 (e.g. the model W4A4, its draft model W4A8)
    for slot, (shape, t) in enumerate((('dsv41', 96), ('dsv41_draft', 80))):
        fmt = fmts[slot]
        h, i, e, topk = SHAPES[shape]
        el = e // world
        gen = torch.Generator(device='cuda').manual_seed(7 + rank + slot)
        l1 = (torch.randint(0, 256, (el, 2 * i, h // 2), device='cuda', dtype=torch.uint8, generator=gen),
              torch.full((el, 2 * i, h // 32), 124, device='cuda', dtype=torch.uint8))
        l2 = (torch.randint(0, 256, (el, h, i // 2), device='cuda', dtype=torch.uint8, generator=gen),
              torch.full((el, h, i // 32), 124, device='cuda', dtype=torch.uint8))
        buf = fp4.Sm120Fp4MegaMoeBuffer(group, fmt, e, 128, topk, h, i, transport, slot=slot)
        ids, wts = routing(t, e, topk, 5 + rank + slot)
        x = (torch.randn(t, h, device='cuda', generator=gen) * 0.1).bfloat16()
        y = torch.empty(t, h, device='cuda', dtype=torch.bfloat16)
        bufs.append((buf, lambda y=y, x=x, ids=ids, wts=wts, l1=l1, l2=l2, buf=buf:
                     fp4.fp4_mega_moe_sm120(y, x, ids, wts, l1, l2, buf, None, activation_clamp=LIMIT)))
        if rank == 0:
            print(f'slot {slot} {shape}: buffer up', flush=True)
    for k in range(3):
        for buf, run in bufs:
            run()
        torch.cuda.synchronize()
        if rank == 0:
            print(f'eager round {k} ok', flush=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(3):
            for buf, run in bufs:
                run()
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    errs = [b.error() for b, _ in bufs]
    if rank == 0:
        print(f'{fmts[0]} + {fmts[1]} EP{world} two slots: graph ok, error words {errs}', 'PASS' if not any(errs) else 'FAIL',
              flush=True)
    for buf, _ in bufs:
        buf.destroy()


def stress(fmt, rank, world, group, transport, shape='dsv41_eplb16', n=300, two=False, sparse=False, hog=False):
    """Back-to-back eager calls with no sync between them and a random per-rank delay before each (the ranks drift
    apart as in a model's forward), against the same inputs run one at a time behind a barrier. sparse: each rank sends
    to the experts of 2 ranks only, so a rank can finish a call without waiting for the ranks it sent nothing; hog:
    another stream's GEMM holds the SMs while a call starts, so some of its CTAs start late."""
    gen = torch.Generator(device='cuda').manual_seed(11 + rank)
    slots = []
    for slot, sh in enumerate((shape, 'dsv41_draft') if two else (shape,)):
        h, i, e, topk = SHAPES[sh]
        el = e // world
        l1, l2, gs = kernel_inputs(fmt, [expert_codes(rank * el + j, h, i, fmt) for j in range(el)])
        b = fp4.Sm120Fp4MegaMoeBuffer(group, fmt, e, 128, topk, h, i, transport, slot=slot)
        show_transport(b)
        slots.append((b, l1, l2, gs, e, topk, h))
    inputs = []  # (slot, x, ids, wts): with two, the slots take turns, the way a model's and its draft model's layers do
    for k in range(8):
        sl = k % len(slots)
        b, l1, l2, gs, e, topk, h = slots[sl]
        t = (96, 80, 42, 80, 96, 30, 72, 80)[k]
        ids, wts = routing(t, e, topk, 1000 * k + rank)
        if sparse:  # this rank sends only to the experts of 2 ranks (the others get nothing from it this call)
            el = e // world
            dst = torch.tensor([(rank + k) % world, (rank + 3 * k + 1) % world], device='cuda')
            pick = torch.rand(t, 2 * el, device='cuda', generator=gen).argsort(-1)[:, :topk]  # distinct per token
            ids = (dst[pick // el] * el + pick % el).int()
        x = (torch.randn(t, h, device='cuda', generator=gen) * 0.1).bfloat16()
        inputs.append((sl, x, ids, wts))

    def run(k):
        sl, x, ids, wts = inputs[k]
        b, l1, l2, gs = slots[sl][:4]
        y = torch.empty_like(x)
        fp4.fp4_mega_moe_sm120(y, x, ids, wts, l1, l2, b, gs, activation_clamp=LIMIT)
        return y

    refs = []
    for k in range(len(inputs)):
        dist.barrier()
        refs.append(run(k))
        torch.cuda.synchronize()
    rng = torch.Generator().manual_seed(77 + rank)
    side = torch.cuda.Stream()
    hog_a = torch.randn(8192, 8192, device='cuda', dtype=torch.bfloat16)
    outs = []
    for j in range(n):
        torch.cuda._sleep(int(torch.randint(0, 3_000_000, (1,), generator=rng)))  # up to ~2 ms on this rank only
        if hog and torch.rand(1, generator=rng).item() < 0.5:
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                hog_a @ hog_a
        outs.append((j % len(inputs), run(j % len(inputs))))
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    bad = sum(int(((y.float() - refs[k].float()).norm() / refs[k].float().norm().clamp_min(1e-6)).item() > 1e-2)
              for k, y in outs)
    res = torch.tensor([bad, sum(s[0].error() for s in slots)], device='cuda')
    dist.all_reduce(res)
    if rank == 0:
        print(f'{fmt} {shape}{" + dsv41_draft" if two else ""}{" sparse" if sparse else ""}{" hog" if hog else ""} EP{world} stress {n} calls: '
              f'mismatching outputs (all ranks) {res[0].item()}, error words {res[1].item()}',
              'PASS' if res.sum().item() == 0 else 'FAIL', flush=True)
    for s in slots:
        s[0].destroy()


def main():
    mode, fmt, args = sys.argv[1], sys.argv[2], sys.argv[3:]
    transport = next((a for a in args if a in fp4.TRANSPORTS), 'p2p')
    cells = next((a for a in args if a.startswith('cells=')), None)  # an explicit table: cells=0,1,2,...
    if cells:
        transport = tuple(int(c) for c in cells[len('cells='):].split(','))
    args = [a for a in args if a not in fp4.TRANSPORTS and not a.startswith('cells=')]
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', device_id=torch.device('cuda', local_rank))
    rank, world = dist.get_rank(), dist.get_world_size()
    if rank == 0:  # build once before the other ranks load it
        fp4._ext(fmt, world=world)
    dist.barrier()
    if mode == 'stress':
        stress(fmt, rank, world, dist.group.WORLD, transport, next((a for a in args if a in SHAPES), 'dsv41_eplb16'),
               two='two' in args, sparse='sparse' in args, hog='hog' in args)
    elif mode == 'two_slots':
        two_slots(fmt, rank, world, dist.group.WORLD, transport)
    elif mode == 'verify':
        verify(fmt, args[0] if args else 'small', rank, world, dist.group.WORLD, transport)
    else:
        bench(fmt, rank, world, dist.group.WORLD, [int(a) for a in args] or [2, 4, 8, 16, 64, 256, 512, 1024], transport,
              mode == 'stamps')
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
