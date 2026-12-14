"""Fuse only attention output storage expressions, retaining native LSE math.

The historical kernels use explicit FP32 round-to-nearest multiply/add/divide.
The native Torch weight and LSE calculations remain unchanged. Every changed
output and LSE is checked byte-for-byte on the same inputs during logit capture.
Unknown layouts and decode retain the native implementation.
"""
import functools
import hashlib
import json
from pathlib import Path

import torch
import attention_epilogue_exact_v48 as candidate

_installed = False


def make_hook(config):
    global _installed
    assert not _installed
    from sglang.srt.runtime_context import get_parallel
    from sglang.kernels.ops.attention import flash_mla_sm120_triton as module
    from sglang.srt.models.deepseek_v4 import DeepseekV4Model

    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    assert sha(module.__file__) == '37e6dd6dcab87a812b20a2ea2d35ae01a32cdb2e8dd67fa0ebbf799873c1e4a7'
    assert sha(candidate.__file__) == '29d2f27658e69f020f2f7bc4c9849da1bb5bfee5aafb7eb051593ad5503f86ab'
    table_path = Path(config['table'])
    table = json.loads(table_path.read_text())
    assert sha(table_path) == '37f93b2a77413fe771605558592dd3442c2bceacdfa797ef499ad64763637dbd'
    assert table['source_sha256'] == sha(module.__file__)
    assert table['candidate_sha256'] == sha(candidate.__file__)
    entries = {entry['key']: entry for entry in table['choices']}
    assert len(entries) == 8 and all(entry['block'] == 1024 for entry in entries.values())
    parallel = get_parallel()
    assert parallel.attn_cp_size == 8 and parallel.pp_group.world_size == 1 and parallel.tp_group.world_size == 8
    rank = parallel.world_group.rank
    directory = Path(config['output'])
    directory.mkdir(parents=True, exist_ok=True)
    control = Path(config['control'])
    current = json.loads(control.read_text())
    forward_mode = None
    state = dict(rank=rank, source_sha256=sha(module.__file__),
                 candidate_sha256=sha(candidate.__file__), hook_sha256=sha(__file__),
                 table_sha256=sha(table_path), failures=0, phases={}, scope=__doc__)

    def save():
        path = directory / f'rank{rank}.json'
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        tmp.replace(path)

    def eligible(kind, tensors):
        out = next(iter(tensors.values()))
        if not all(t.is_cuda and t.is_contiguous() and t.device == out.device
                   for t in tensors.values()):
            return False
        if out.ndim != 4 or out.shape[1:] != (1, 64, 512):
            return False
        # The kernels mask every flattened element. The extension changes only
        # element count; heads, dimensions, dtypes and row-major layout stay fixed.
        if not 128 <= out.shape[0] <= 8192:
            return False
        output_names = ['out1', 'out2'] if kind == 'merge' else ['out']
        lse_names = ['lse1', 'lse2'] if kind == 'merge' else ['lse']
        if not all(tensors[name].shape == out.shape and tensors[name].dtype == torch.bfloat16
                   for name in output_names):
            return False
        if not all(tensors[name].shape == out.shape[:-1] and tensors[name].dtype == torch.float32
                   for name in lse_names):
            return False
        if kind == 'sink':
            sink = tensors['attn_sink']
            if sink.shape != (64,) or sink.dtype != torch.float32:
                return False
        return True

    def wrap(kind, native, fused, names):
        @functools.wraps(native)
        def call(*args, **kwargs):
            if kwargs or len(args) != len(names):
                return native(*args, **kwargs)
            phase = state['phases'].setdefault(current['epoch'], dict(
                control=dict(current), calls=0, changed=0, template_calls=0,
                shadow_calls=0, bytes_checked=0, all_bytes_equal=True, shapes={}))
            assert phase['control'] == current
            phase['calls'] += 1
            tensors = dict(zip(names, args))
            out = args[0]
            key = kind + '_' + '_'.join(map(str, out.shape))
            row = phase['shapes'].setdefault(key, dict(
                kind=kind, calls=0, changed=0, shadow_calls=0,
                output_bytes_equal=True, lse_bytes_equal=True,
                shapes={name: list(t.shape) for name, t in tensors.items()},
                strides={name: list(t.stride()) for name, t in tensors.items()},
                dtypes={name: str(t.dtype) for name, t in tensors.items()}))
            row['calls'] += 1
            use = (current['mode'] == 'candidate' and forward_mode == 'EXTEND'
                   and eligible(kind, tensors))
            if not use:
                return native(*args)
            entry = entries.get(key)
            if entry is not None:
                actual = dict(shapes={name: list(t.shape) for name, t in tensors.items()},
                              strides={name: list(t.stride()) for name, t in tensors.items()},
                              dtypes={name: str(t.dtype) for name, t in tensors.items()})
                if not all(actual[field] == entry[field] for field in ['shapes', 'strides', 'dtypes']):
                    return native(*args)
            else:
                phase['template_calls'] += 1
            result = fused(*args, block=1024)
            phase['changed'] += 1
            row['changed'] += 1
            if current.get('capture_isl') is not None:
                reference = native(*args)
                assert len(result) == len(reference) == 2
                equal = [x.shape == y.shape and x.dtype == y.dtype and
                         torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
                         for x, y in zip(result, reference)]
                phase['shadow_calls'] += 1
                row['shadow_calls'] += 1
                phase['bytes_checked'] += sum(t.numel() * t.element_size() for t in result)
                row['output_bytes_equal'] &= equal[0]
                row['lse_bytes_equal'] &= equal[1]
                phase['all_bytes_equal'] &= all(equal)
                if not all(equal):
                    state['failures'] += 1
                    save()
                    raise AssertionError(('epilogue_byte_mismatch', rank, key, equal))
            return result
        return call

    module._merge_partial_attn = wrap('merge', module._merge_partial_attn, candidate.merge,
                                     ['out1', 'lse1', 'out2', 'lse2'])
    module._apply_attn_sink = wrap('sink', module._apply_attn_sink, candidate.sink,
                                 ['out', 'lse', 'attn_sink'])
    original_forward = DeepseekV4Model.forward

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        nonlocal current, forward_mode
        assert forward_mode is None
        current = json.loads(control.read_text())
        assert current['mode'] in ['reference', 'candidate']
        batch = kwargs.get('forward_batch', args[2] if len(args) > 2 else None)
        assert batch is not None
        forward_mode = batch.forward_mode.name
        try:
            return original_forward(self, *args, **kwargs)
        except BaseException:
            state['failures'] += 1
            save()
            raise
        finally:
            forward_mode = None
            if current['epoch'] != 'timing' or state['failures']:
                save()

    DeepseekV4Model.forward = forward
    _installed = True
    save()
    print('EPILOGUE_RUNTIME_ALLROWS_V38_READY', rank, flush=True)
    return lambda module, args, output: None
