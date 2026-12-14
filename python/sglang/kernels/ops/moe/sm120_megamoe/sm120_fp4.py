# SM120 (RTX PRO 6000 / 6000D) decode MegaMoE, W4A4: FP4 weights x FP4 activations, SwiGLU, top-k combine, EP over
# PCIe P2P, or over the NIC (NCCL GIN) for the peers P2P cannot reach, e.g. on another host (`transport`). Kernel: `include/deep_gemm/impls/sm120_fp4_mega_moe.cu`, one torch extension per format, built on first
# use for sm_120a:
#   * 'mxfp4': E2M1 with a UE8M0 scale per 32 values (weights and activations).
#   * 'nvfp4': E2M1 with a UE4M3 scale per 16 values, plus fp32 global dequant scales: one per expert for W13 and W2
#     (checkpoint `weight_scale_2`), one per tensor for the FC1 and FC2 inputs (checkpoint `input_scale`; the same
#     value on every rank, e.g. the max over experts).
#   * 'w4a8': MXFP4 weights x MXFP8 activations (E4M3, UE8M0 scale per 32): the formats of `sm120.py`, on this
#     kernel's dataflow.
#   * 'w4a8_rm': 'w4a8' reading the weights in the checkpoint's row-major layout, unchanged (only the scales are
#     rearranged), so they can be shared with another backend that keeps that layout (FlashInfer's SM120 CUTLASS MoE).
#   * 'mxfp4_m' (W4A4): the format and weight layout of 'mxfp4', built from `sm120_fp4_mega_moe_main.cu`, the repo's
#     top-level kernel at main 6c79bcf (activation layout in the GEMM lanes' read order, 64-token work items, prefetch;
#     sm120_6000d/W4A4.md). No in-kernel router.
# Dataflow: the dispatch quantizes each token once and pushes
# its top-k copies into the owners' expert pools, FC1 + SwiGLU + FC2 run as swap-AB `mma.sync kind::mxf4nvf4`
# m16n8k64, the bf16 partials go back to the source rank and are combined there. Epoch-tagged flags, no cross-rank
# barriers, CUDA-graph safe. One buffer per format per process.

import contextlib
import importlib.util
import os
from pathlib import Path
import socket
import sys
from typing import Optional, Tuple

import torch
import torch.distributed as dist

_IMPLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csrc')
_SRC = os.path.join(_IMPLS, 'sm120_fp4_mega_moe.cu')
_SRC_MAIN = os.path.join(_IMPLS, 'sm120_fp4_mega_moe_main.cu')  # the top-level kernel of main 6c79bcf
_GIN_SRC = os.path.join(_IMPLS, 'sm120_fp4_mega_moe_gin.cu')  # NIC transport session (host only)
FORMATS = {'mxfp4': 32, 'nvfp4': 16, 'w4a8': 32, 'w4a8_rm': 32, 'mxfp4_m': 32}  # format -> values per block scale
_MAIN_FORMATS = ('mxfp4_m',)  # built from _SRC_MAIN
# 'p2p': every peer over PCIe P2P (cudaIpc). Otherwise the buffer is one NCCL window and a per-pair transport table
# (sm120_fp4_transport.py, the rules of FlashInfer's Cake SM120 MegaMoE) says which pairs use P2P stores (LSA) and
# which NCCL GIN puts through the NIC. Which pairs can use P2P at all is NCCL's peer mapping of the window (e.g. on the
# CX8 hosts only the GPUs of one CPU socket when NCCL_IB_HCA lists all 8 NICs, every pair with one NIC):
#   'all_gin': every other rank over GIN. 'all_lsa': every pair over P2P (an error if NCCL cannot map one).
#   'lsa_where_reachable': P2P where NCCL maps the pair, GIN elsewhere (e.g. another host).
#   'auto': a setup-time probe times the candidate tables (all_gin, all_lsa, lsa_where_reachable, lsa_where_faster:
#     P2P where it is mapped and its measured pair bandwidth is at least GIN's) in an all-to-all round of one full
#     call's bytes and keeps a mixed table only when it beats the best uniform one by 3 %; rank 0 decides.
#   'tuned': the table recorded for this deployment (DG_SM120_TRANSPORT_TABLES; 'auto' with DG_SM120_TRANSPORT_RECORD=1
#     records it), all_gin when none is.
#   Or a tuple of world * world cells (0 SELF on the diagonal, 1 P2P, 2 GIN, symmetric).
TRANSPORTS = ('p2p', 'all_gin', 'all_lsa', 'lsa_where_reachable', 'auto', 'tuned')
# NCCL GIN type -> (name, the defines that keep only that backend's device code)
_GIN_BUILDS = {2: ('proxy', ['-DNCCL_GIN_GDAKI_ENABLE=0', '-DNCCL_GIN_GPI_ENABLE=0']),
               3: ('gdaki', ['-DNCCL_GIN_PROXY_ENABLE=0', '-DNCCL_GIN_GPI_ENABLE=0']),
               4: ('gpi', ['-DNCCL_GIN_PROXY_ENABLE=0', '-DNCCL_GIN_GDAKI_ENABLE=0'])}
_GIN_CONTEXTS = 4  # GIN queue-pair sets the CTAs spread their puts over
# Groups of up to 16 ranks load the default build (kMaxWorld 16, 256 local experts, kMaxTiles 2304); larger groups, up
# to 32 ranks, the '_w32' build (kMaxWorld 32, 128 local experts, kMaxTiles 6400): the same source, three constants.
_WIDE_FLAGS, _WIDE_TAG, _WIDE_TILES, _TILES = ['-DSM120_FP4_MAX_WORLD=32', '-DSM120_FP4_MAX_TILES=6400'], '_w32', 6400, 2304
_EXT = {}
_KEY = {}


def _nccl():  # NCCL headers with the Device API and the library: NCCL_HOME first, then the nvidia-nccl wheel
    roots = []
    nccl_home = os.environ.get('NCCL_HOME')
    if nccl_home:
        roots.append(os.path.expanduser(nccl_home))
    try:
        import nvidia.nccl
        roots.extend(list(nvidia.nccl.__path__))
    except (ImportError, AttributeError):
        pass
    for root in roots:
        include = os.path.join(root, 'include')
        if not os.path.isfile(os.path.join(include, 'nccl_device.h')):
            continue
        for lib_dir in ('lib', 'lib64'):
            library = os.path.join(root, lib_dir, 'libnccl.so.2')
            if os.path.isfile(library):
                return include, library
    raise RuntimeError(
        f'the NIC transport needs NCCL with the Device API (nccl_device.h, libnccl.so.2); '
        f'checked {roots or ["NCCL_HOME", "nvidia.nccl"]}'
    )


def _build_lock(build_dir: str):
    try:
        from sglang.srt.utils.cpp_extension_loader import _extension_build_lock
        return _extension_build_lock(Path(build_dir))
    except ImportError:
        return contextlib.nullcontext()


def _build(name: str, source: str, cflags, nccl: bool):
    # environment variables: sm120_6000d/ENV.md
    from torch.utils.cpp_extension import load
    build_dir = os.path.join(os.environ.get('DG_SM120_MEGA_MOE_BUILD_DIR',
                                            os.path.join(os.path.expanduser('~'), '.deep_gemm', 'sm120_mega_moe')), name)
    extra = {}
    if nccl:
        include, library = _nccl()
        extra = dict(extra_include_paths=[include], extra_ldflags=[library, f'-Wl,-rpath,{os.path.dirname(library)}'])
    with _build_lock(build_dir):
        os.makedirs(build_dir, exist_ok=True)
        return load(name=name, sources=[source], build_directory=build_dir,
                    extra_cuda_cflags=['-gencode=arch=compute_120a,code=sm_120a', '-O3', '-std=c++20', *cflags], **extra)


def _wide(world: int) -> bool:
    return world > 16


def max_tiles(world: int) -> int:
    """The work-item table (kMaxTiles) of the build a group of `world` ranks loads. With a window transport a buffer
    needs local experts + world * tokens per rank * top-k / 8 of them."""
    return _WIDE_TILES if _wide(world) else _TILES


def _ext(fmt: str, gin_type: int = 0, slot: int = 0, world: int = 0):
    # gin_type: an NCCL GIN type of _GIN_BUILDS (a build with the NIC transport), 0 = P2P only. slot: the extension
    # keeps one buffer's state (static), so each further buffer of a process (another MoE shape) loads its own copy.
    # world: the group's size; more than 16 ranks load the '_w32' build
    wide = _wide(world)
    key = (fmt, gin_type, slot, wide)
    if key not in _EXT:
        name = f'sm120_fp4_mega_moe_{fmt}' + (f'_gin_{_GIN_BUILDS[gin_type][0]}' if gin_type else '') + \
            (f'_s{slot}' if slot else '') + (_WIDE_TAG if wide else '')
        so = None if gin_type or slot or wide else os.environ.get(f'DG_SM120_FP4_MEGA_MOE_SO_{fmt.upper()}')
        if so:
            spec = importlib.util.spec_from_file_location(name, so)
            _EXT[key] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_EXT[key])
        else:
            gin = ['-DSM120_FP4_GIN=1', '-D_CCCL_ATOMIC_UNSAFE_AUTOMATIC_STORAGE', *_GIN_BUILDS[gin_type][1]] if gin_type else []
            _EXT[key] = _build(name, _SRC_MAIN if fmt in _MAIN_FORMATS else _SRC,
                               ['--use_fast_math', f'-DSM120_FP4_NV={int(fmt == "nvfp4")}',
                                f'-DSM120_FP4_A8={int(fmt.startswith("w4a8"))}',
                                f'-DSM120_FP4_RM={int(fmt == "w4a8_rm")}', *gin,
                                *(_WIDE_FLAGS if wide else [])], bool(gin_type))
    return _EXT[key]


def _transport_module():
    if 'transport' not in _EXT:
        if __package__:
            from . import sm120_fp4_transport as mod
        else:
            spec = importlib.util.spec_from_file_location(
                'sm120_fp4_transport', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sm120_fp4_transport.py'))
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod  # its dataclasses look their module up there
            spec.loader.exec_module(mod)
        _EXT['transport'] = mod
    return _EXT['transport']


def _gin_session(world: int = 0):
    key = ('session', _wide(world))  # the session asks NCCL for 5 * kMaxWorld GIN signals
    if key not in _EXT:
        _EXT[key] = _build('sm120_fp4_mega_moe_gin_session' + (_WIDE_TAG if key[1] else ''), _GIN_SRC,
                           _WIDE_FLAGS[:1] if key[1] else [], True)
    return _EXT[key]


# ----------------------------------------------------------------------------------------------------------------------
# Weights
# ----------------------------------------------------------------------------------------------------------------------

def _unpack_e2m1(packed: torch.Tensor) -> torch.Tensor:  # [E, N, K/2] uint8 -> [E, N, K] codes (low nibble first)
    p = packed.view(torch.uint8)
    return torch.stack((p & 0xF, p >> 4), dim=-1).flatten(-2)


def _pack_w(codes: torch.Tensor) -> torch.Tensor:  # [E, N, K] codes (kernel row order) -> m16n8k64 A-fragment layout
    e, n, k = codes.shape
    x = codes.view(e, n // 16, 2, 8, k // 64, 2, 4, 4, 2)  # [E, nb, half, g, kc, p, c, byte, nibble]
    b = x[..., 0] | (x[..., 1] << 4)                         # [E, nb, half, g, kc, p, c, byte]
    return b.permute(0, 1, 4, 3, 6, 5, 2, 7).contiguous().view(e, -1)  # [E, nb, kc, g, c, p, half, byte]


def _pack_w_a8(codes: torch.Tensor) -> torch.Tensor:  # [E, N, K] codes -> W4A8 layout (two m16n8k32 A fragments)
    e, n, k = codes.shape
    x = codes.view(e, n // 16, 2, 8, k // 64, 2, 2, 4, 4)  # [E, nb, half, g, kc, s, p, c, j]
    b = x[:, :, 0] | (x[:, :, 1] << 4)
    return b.permute(0, 1, 3, 2, 6, 4, 5, 7).contiguous().view(e, -1)


def _pack_sf(sf: torch.Tensor) -> torch.Tensor:  # [E, N, K/vec] -> [E, nb, K/(4 vec), 16, 4]
    e, n, ks = sf.shape
    return sf.view(torch.uint8).view(e, n // 16, 16, ks // 4, 4).permute(0, 1, 3, 2, 4).contiguous().view(e, -1)


def _l1_rows(intermediate_hidden: int, device, up_first: bool = False) -> torch.Tensor:
    # kernel row -> checkpoint row (gate 0..I-1, up I..2I-1; with `up_first` up 0..I-1, gate I..2I-1): each 16-row
    # block holds gate rows 8b..8b+7 then up rows 8b..8b+7, so a SwiGLU pair lands in one thread (accumulator rows g
    # and g + 8)
    r = torch.arange(2 * intermediate_hidden, device=device)
    blk, w = r // 16, r % 16
    gate, up = (intermediate_hidden, 0) if up_first else (0, intermediate_hidden)
    return torch.where(w < 8, gate + blk * 8 + w, up + blk * 8 + (w - 8))


def transform_fp4_weights_for_mega_moe_sm120(
    l1_weights: Tuple[torch.Tensor, torch.Tensor],
    l2_weights: Tuple[torch.Tensor, torch.Tensor],
    fmt: str,
    w13_up_first: bool = False,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
    """Checkpoint FP4 -> kernel layout.

    `l1_weights`: (w13 [E, 2I, H/2] uint8, two E2M1 per byte, low nibble first, gate rows 0..I-1 then up rows;
                   sf [E, 2I, H/vec] (UE8M0 for 'mxfp4', vec 32; E4M3 for 'nvfp4', vec 16)).
    `l2_weights`: (w2 [E, H, I/2] uint8; sf [E, H, I/vec]).
    The outputs keep the input shapes (the bytes are permuted). NVFP4 global scales go to `nvfp4_global_scales`.
    'w4a8_rm' returns the weight tensors themselves (the kernel reads the checkpoint layout) and new scale tensors;
    `w13_up_first`: W13 (and its scales) holds the up rows first (FlashInfer CUTLASS order). For 'w4a8_rm' the same flag
    goes to every `fp4_mega_moe_sm120` call; the other formats' outputs are in the kernel's row order either way.
    """
    vec = FORMATS[fmt]
    (w13, sf13), (w2, sf2) = l1_weights, l2_weights
    e, two_i, half_h = w13.shape
    hidden, inter = half_h * 2, two_i // 2
    assert sf13.shape == (e, two_i, hidden // vec) and w2.shape == (e, hidden, inter // 2), (w13.shape, sf13.shape)
    assert sf2.shape == (e, hidden, inter // vec), sf2.shape
    perm = _l1_rows(inter, w13.device, w13_up_first)
    if fmt == 'w4a8_rm':
        return ((w13, _pack_sf(sf13[:, perm]).view(e, two_i, hidden // vec)),
                (w2, _pack_sf(sf2).view(e, hidden, inter // vec)))
    pack_w = _pack_w_a8 if fmt.startswith('w4a8') else _pack_w
    return ((pack_w(_unpack_e2m1(w13)[:, perm]).view(e, two_i, half_h),
             _pack_sf(sf13[:, perm]).view(e, two_i, hidden // vec)),
            (pack_w(_unpack_e2m1(w2)).view(e, hidden, inter // 2),
             _pack_sf(sf2).view(e, hidden, inter // vec)))


def nvfp4_global_scales(fc1_input_scale: float, fc2_input_scale: float, w13_scale_2: torch.Tensor,
                        w2_scale_2: torch.Tensor) -> torch.Tensor:
    """Pack the NVFP4 dequant global scales of this rank's experts (once, at load): [2 + 2 * local experts] fp32."""
    head = torch.tensor([fc1_input_scale, fc2_input_scale], dtype=torch.float32, device=w13_scale_2.device)
    return torch.cat([head, w13_scale_2.float().flatten(), w2_scale_2.float().flatten()]).contiguous()


def _clamp(activation_clamp: Optional[float]) -> float:
    return float(activation_clamp) if activation_clamp is not None else 3.0e38


# ----------------------------------------------------------------------------------------------------------------------
# EP
# ----------------------------------------------------------------------------------------------------------------------

class Sm120Fp4MegaMoeBuffer:
    """Peer-visible pools (expert inputs, routing, combine) of this rank: one cudaMalloc opened by every peer over
    cudaIpc ('p2p'), or one NCCL window with a per-pair transport table (TRANSPORTS; the group must be a
    ProcessGroupNCCL).
    Collective; build it before CUDA graph capture. One buffer per format and `slot` per process: a second MoE shape
    (e.g. a draft model's) takes slot 1."""

    def __init__(self, group: dist.ProcessGroup, fmt: str, num_experts: int, num_max_tokens_per_rank: int,
                 num_topk: int, hidden: int, intermediate_hidden: int, transport: str = 'p2p', slot: int = 0):
        assert fmt in FORMATS, fmt
        assert transport in TRANSPORTS or isinstance(transport, (tuple, list)), transport
        self.group, self.fmt, self.slot = group, fmt, slot
        self.rank, self.world = group.rank(), group.size()
        assert num_experts % self.world == 0
        self.num_experts = num_experts
        self.num_local_experts = num_experts // self.world
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.transport = 'p2p' if self.world == 1 else (tuple(transport) if isinstance(transport, list) else transport)
        self.transport_table, self.transport_report, self.gin_mask = None, None, 0
        key = (self.rank, self.world, self.num_local_experts, num_max_tokens_per_rank, hidden, intermediate_hidden,
               num_topk)
        if (fmt, slot) not in _KEY:
            if self.transport == 'p2p':
                ext = _ext(fmt, slot=slot, world=self.world)
                handle = ext.init(*key)
                handles = [None] * self.world
                dist.all_gather_object(handles, handle, group=group)
                ext.open_peers(handles)
            else:
                ext = self._init_window(key)
            _KEY[fmt, slot] = (key + (self.transport,), ext)
        assert _KEY[fmt, slot][0] == key + (self.transport,), \
            f'one SM120 {fmt} MegaMoE buffer per process and slot: {_KEY[fmt, slot][0]}'
        self.ext = _KEY[fmt, slot][1]

    def _init_window(self, key):
        """The buffer as one NCCL symmetric window; the transport table (TRANSPORTS) gives each pair P2P or GIN."""
        T = _transport_module()
        group, rank, world = self.group, self.rank, self.world
        dist.barrier(group=group)  # ProcessGroupNCCL creates its communicator lazily
        backend = group._get_backend(torch.device('cuda'))
        if not hasattr(backend, '_comm_ptr'):
            raise RuntimeError(f"transport '{self.transport}' needs a ProcessGroupNCCL group")
        comm = int(backend._comm_ptr())
        session = _gin_session(world)
        gin_type = int(session.gin_type(comm, rank, world))
        handle = session.create(comm, rank, world, int(_ext(self.fmt, slot=self.slot, world=world).window_bytes(*key)),
                                _GIN_CONTEXTS)
        base, win, dev_comm, contexts = (int(v) for v in session.info(handle))
        peers = [int(p) for p in session.peers(handle)]
        gin_ok = dev_comm != 0 and gin_type in _GIN_BUILDS
        pair_ok = T.gather_lsa_pair_matrix([p != 0 for p in peers], group)
        spec, report = self.transport, None
        if spec == 'auto':
            feasible = T.build_candidates(world, pair_ok, gin_ok, {}, {})
            if gin_ok and len(feasible) > 1:  # the probe runs on the GIN build
                probe_ext = _ext(self.fmt, gin_type, self.slot, world)
                probe_ext.window_bytes(*key)
                token_row = self.hidden // (1 if self.fmt.startswith('w4a8') else 2) + self.hidden // FORMATS[self.fmt] + 16
                table, report = T.select_transport_table(
                    probe_ext, group=group, rank=rank, world=world, comm=dev_comm, win=win, base=base, peers=peers,
                    lsa_reachable=[p != 0 for p in peers], gin_available=gin_ok,
                    traffic=T.probe_traffic(world=world, rows=self.num_max_tokens_per_rank, top_k=self.num_topk,
                                            hidden=self.hidden, token_row_bytes=token_row),
                    report_path=os.environ.get('DG_SM120_TRANSPORT_REPORT'))
                if os.environ.get('DG_SM120_TRANSPORT_RECORD') == '1' and rank == 0:
                    T.record_tuned(self._deployment_key(T, pair_ok, gin_ok), table, report)
            else:
                table = feasible[0]
        elif spec == 'tuned':
            key_ = self._deployment_key(T, pair_ok, gin_ok)
            payload = [T.lookup_tuned(key_) if rank == 0 else None]
            dist.broadcast_object_list(payload, src=dist.get_global_rank(group, 0), group=group)
            cells = None if payload[0] is None else payload[0].get('transport_table')
            table = T.uniform_table(world, T.TRANSPORT_GIN) if cells is None else \
                T.TransportTable(world, tuple(int(c) for c in cells), f"tuned:{payload[0].get('table_name')}")
        elif spec == 'all_gin':
            table = T.uniform_table(world, T.TRANSPORT_GIN)
        elif spec == 'all_lsa':
            table = T.uniform_table(world, T.TRANSPORT_LSA)
        elif spec == 'lsa_where_reachable':
            table = T.lsa_where_reachable(world, pair_ok)
        else:
            table = T.TransportTable(world, tuple(int(c) for c in spec), 'override')
        T.validate_table(table, pair_ok, gin_ok)
        row = table.row(rank)
        mask = sum(1 << w for w in range(world) if w != rank and row[w] == T.TRANSPORT_GIN)
        # without GIN peers the build without the GIN code (faster)
        ext = _ext(self.fmt, gin_type if mask else 0, self.slot, world)
        ext.init_window(*key, base, [0 if mask >> w & 1 else peers[w] for w in range(world)], mask, dev_comm, win,
                        contexts)
        self.gin_mask, self.transport_table, self.transport_report = mask, table, report
        self._session = (session, handle)
        dist.barrier(group=group)
        return ext

    def _deployment_key(self, T, pair_ok, gin_ok):
        hosts = [None] * self.world
        dist.all_gather_object(hosts, socket.gethostname(), group=self.group)
        return {'fmt': self.fmt, 'world': self.world, 'hidden': self.hidden, 'intermediate': self.intermediate_hidden,
                'experts': self.num_experts, 'topk': self.num_topk, 'max_tokens': self.num_max_tokens_per_rank,
                'topology': T.topology_digest(pair_ok, gin_ok, hosts)}

    def destroy(self) -> None:
        """Collective: release the NCCL window (every transport but 'p2p') before the process group is destroyed. The
        buffer of this format is unusable afterwards."""
        session = getattr(self, '_session', None)
        if session is not None:
            torch.cuda.synchronize()
            session[0].destroy(session[1])
            self._session = None

    def error(self) -> int:
        """Non-zero after a spin wait timed out (peer missing or stuck)."""
        return int(self.ext.counters()[3])


def fp4_mega_moe_sm120(y: torch.Tensor,
                       x: torch.Tensor,
                       topk_idx: torch.Tensor,
                       topk_weights: torch.Tensor,
                       l1_weights: Tuple[torch.Tensor, torch.Tensor],
                       l2_weights: Tuple[torch.Tensor, torch.Tensor],
                       sym_buffer: Sm120Fp4MegaMoeBuffer,
                       global_scales: Optional[torch.Tensor] = None,
                       activation_clamp: Optional[float] = None,
                       tile_tokens: int = 0,
                       stamps: Optional[torch.Tensor] = None,
                       w13_up_first: bool = False,
                       *,
                       router_logits: Optional[torch.Tensor] = None,
                       router_bias: Optional[torch.Tensor] = None,
                       router_bias_alt: Optional[torch.Tensor] = None,
                       input_ids: Optional[torch.Tensor] = None,
                       alt_token_id: int = -1,
                       logical_to_all_physical: Optional[torch.Tensor] = None,
                       renormalize: bool = True,
                       renormalize_epsilon: float = 0.0,
                       apply_routed_scaling: bool = False,
                       routed_scaling_factor: float = 1.0) -> torch.Tensor:
    """EP MegaMoE over the buffer's group. `x` [T, H] bf16 (T <= num_max_tokens_per_rank), `topk_idx` [T, K] global
    expert ids (-1 = skip), `topk_weights` [T, K]; `y` [T, H] bf16 receives the combined output. Weights are this
    rank's experts from `transform_fp4_weights_for_mega_moe_sm120`; 'nvfp4' also takes `nvfp4_global_scales`.
    `tile_tokens`: tokens per work item (8 / 16 / 32; each weight fragment feeds that many tokens), 0 = chosen
    ('w4a8_rm': 32 from 32 tokens per rank, 16 below, a tile skipping its empty sub-tiles; other formats: from the
    expected tokens per local expert). `w13_up_first`: as given to the weight transform ('w4a8_rm').
    In-kernel router (DeepSeek-V4.1, SGLang's moe_fused_gate with sqrtsoftplus via log1p): with `router_logits`
    ([T, E] or [slices, T, E] fp32 gate logits, E <= 384 logical experts), the kernel routes first and `topk_idx` /
    `topk_weights` (int32 / fp32 [T, K], contiguous) receive the routes: score + `router_bias` ranks (`router_bias_alt`
    for the rows whose int64 `input_ids` equal `alt_token_id`), the weights are renormalized (+ epsilon) and scaled
    when asked, and `logical_to_all_physical` ([E, R] int32, ascending, -1 padded) maps row t to replica t % n.
    Every rank of the group must call it."""
    assert x.shape[0] <= sym_buffer.num_max_tokens_per_rank
    assert (global_scales is not None) == (sym_buffer.fmt == 'nvfp4')
    if sym_buffer.fmt in _MAIN_FORMATS:  # the top-level kernel's entry: no row-major weights, no in-kernel router
        assert router_logits is None and not w13_up_first, sym_buffer.fmt
        sym_buffer.ext.run(x.to(torch.bfloat16).contiguous(), topk_idx.to(torch.int32).contiguous(),
                           topk_weights.to(torch.float32).contiguous(), y, l1_weights[0], l1_weights[1], l2_weights[0],
                           l2_weights[1], global_scales, _clamp(activation_clamp), tile_tokens, stamps)
        return y
    if router_logits is not None:
        assert topk_idx.dtype == torch.int32 and topk_weights.dtype == torch.float32
        assert topk_idx.is_contiguous() and topk_weights.is_contiguous()
        logits = router_logits if router_logits.dim() == 3 else router_logits.unsqueeze(0)
        sym_buffer.ext.run(x.to(torch.bfloat16).contiguous(), topk_idx, topk_weights, y, l1_weights[0], l1_weights[1],
                           l2_weights[0], l2_weights[1], global_scales, _clamp(activation_clamp), tile_tokens, stamps,
                           w13_up_first, logits.float().contiguous(), router_bias.float(),
                           router_bias_alt.float() if router_bias_alt is not None else None,
                           input_ids.long() if router_bias_alt is not None else None, int(alt_token_id),
                           logical_to_all_physical, bool(renormalize), float(renormalize_epsilon),
                           bool(apply_routed_scaling), float(routed_scaling_factor))
        return y
    sym_buffer.ext.run(x.to(torch.bfloat16).contiguous(), topk_idx.to(torch.int32).contiguous(),
                       topk_weights.to(torch.float32).contiguous(), y, l1_weights[0], l1_weights[1], l2_weights[0],
                       l2_weights[1], global_scales, _clamp(activation_clamp), tile_tokens, stamps, w13_up_first,
                       None, None, None, None, -1, None, True, 0.0, False, 1.0)
    return y
