"""Execute the unchanged Triton pack/unpack source with CPU interpretation.

This checks opaque byte transport, native scale swizzles and packed routing.
It does not execute CUDA, quantization, experts, collectives or model inference.
Large cases use a larger interpreter block; integrated GPU checks remain required.
"""
import datetime
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import triton as tr
import moe_linear_wire as wire

R = Path('/results')
assert os.environ['TRITON_INTERPRET'] == '1'
assert not torch.cuda.is_available()
assert tr.__version__ == '3.7.1'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(wire.__file__) == '09f8f3ad5314c6df73984dccd626c6b595f14a97a69ba84484ec7d01cc77984b'
state = dict(status='running_cpu_interpreter', rows=[], scope=__doc__,
             cuda_available=False, triton=tr.__version__, torch=torch.__version__,
             kernel_sha256=sha(wire.__file__), probe_sha256=sha(__file__))


def save():
    p = R / 'result.json'
    t = p.with_suffix('.tmp')
    t.write_text(json.dumps(state, indent=2) + '\n')
    t.replace(p)


def equal_bytes(x, y):
    return x.shape == y.shape and x.dtype == y.dtype and torch.equal(
        x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))


def native_scale_layout(real, padding_value):
    rows, cols = real.shape
    assert cols == 160
    padded = tr.cdiv(rows, 128) * 128
    row_major = torch.full((padded, 160), padding_value, dtype=torch.uint8)
    row_major[:rows] = real
    # Inverse of native CUTLASS scale decoding; independent of kernel _sf_offset.
    return row_major.reshape(padded // 128, 4, 32, 40, 4).permute(
        0, 3, 2, 1, 4).contiguous().reshape(-1)


save()
try:
    for m, block in [(128, 1024), (129, 1024), (736, 65536),
                     (928, 65536), (1024, 65536), (4096, 65536)]:
        started = time.monotonic()
        ranks = 8
        gm = ranks * m
        row_ids = torch.arange(gm, dtype=torch.int32)
        q = ((row_ids[:, None] * 29 + torch.arange(5120, dtype=torch.int32)[None, :] * 7)
             & 255).to(torch.uint8)
        q[:, :4] = row_ids.contiguous().view(torch.uint8).reshape(gm, 4)
        q[:, 4:8] = (row_ids // m).contiguous().view(torch.uint8).reshape(gm, 4)
        exponents = (120 + (row_ids[:, None] + torch.arange(160)[None, :]) % 15).to(torch.uint8)
        ids = ((row_ids[:, None] * 6 + torch.arange(6)[None, :]) % 384).to(torch.int32)
        weight_bits = (0x3e000000 + row_ids[:, None] * 6 + torch.arange(6)[None, :]).to(torch.int32)
        weights = weight_bits.view(torch.float32)
        packed = (row_ids[:, None] * 512 + torch.arange(6)[None, :]).to(torch.int32)
        packets = []
        for rank in range(ranks):
            local = q[rank * m:(rank + 1) * m].contiguous()
            sf = native_scale_layout(exponents[rank * m:(rank + 1) * m], 241)
            packet = torch.empty(m * 5328, dtype=torch.uint8)
            grid = tr.cdiv(m * 5120, block) + tr.cdiv(m * 160, block) + tr.cdiv(m * 6, block)
            wire._pack[(grid,)](local, sf, ids, weights, packet, packet.view(torch.int32),
                                m, rank * m, block, num_warps=4)
            packets.append(torch.cat([packet, packed[rank * m:(rank + 1) * m]
                                      .contiguous().view(torch.uint8).reshape(-1)]))
        received = torch.cat(packets)
        matrix = received.reshape(ranks, m * 5352)
        core = matrix[:, :m * 5328].contiguous().reshape(-1)
        packed_out = matrix[:, m * 5328:].contiguous().view(torch.int32).reshape(gm, 6)
        q_out = torch.empty_like(q)
        sf_out = torch.empty(tr.cdiv(gm, 128) * 128 * 160, dtype=torch.uint8)
        ids_out = torch.empty_like(ids)
        weights_out = torch.empty_like(weights)
        shared = torch.empty((gm, 160), dtype=torch.float32)
        grid = tr.cdiv(gm * 5120, block) + tr.cdiv(sf_out.numel(), block) + tr.cdiv(gm * 6, block)
        wire._unpack[(grid,)](core, core.view(torch.int32), q_out, sf_out, ids_out,
                              weights_out, shared, m, ranks, block, num_warps=4)
        checks = dict(q_bytes=equal_bytes(q_out, q),
                      native_scale_bytes=equal_bytes(sf_out, native_scale_layout(exponents, 0)),
                      native_shared_scales=equal_bytes(shared, (exponents.to(torch.int32) << 23).view(torch.float32)),
                      ids=equal_bytes(ids_out, ids), weights=equal_bytes(weights_out, weights),
                      packed_topk=equal_bytes(packed_out, packed))
        row = dict(local_rows=m, global_rows=gm, ranks=ranks, block=block,
                   checks=checks, passed=all(checks.values()),
                   elapsed_s=time.monotonic() - started)
        state['rows'].append(row)
        save()
        print(json.dumps(row), flush=True)
        assert row['passed'], row
        del q, exponents, ids, weights, weight_bits, packed, packets, received, matrix
        del core, q_out, sf_out, ids_out, weights_out, shared, packed_out
    state['status'] = 'passed_cpu_interpreter'
    state['finished_at_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
except BaseException as error:
    state.update(status='failed_cpu_interpreter', error=repr(error))
    save()
    raise
