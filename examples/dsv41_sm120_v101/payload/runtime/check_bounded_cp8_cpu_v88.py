"""Actual-image CPU checks of native tail layout and the CP-ID repair.

Executes extracted native Python layout/scatter bodies with CPU tensors. The
collective is a deterministic CPU delegate, not a CUDA or NCCL correctness test.
"""
import ast
import datetime
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import torch

assert not torch.cuda.is_available()
torch.set_num_threads(1)
R = Path('/test')
SG = Path('/sgl-workspace/sglang/python/sglang')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
sources = {
    'backend': SG/'srt/layers/attention/deepseek_v4_backend.py',
    'layout': SG/'kernels/ops/attention/dsv4_attn_metadata_kernels.py',
    'model': R/'model_bounded_cp8_v88.py',
}
namespace = dict(torch=torch, get_parallel=lambda: parallel,
                 InterleaveContextParallelMetadata=lambda **kw: SimpleNamespace(**kw))

def extract(path, name):
    tree = ast.parse(path.read_text())
    found = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name]
    assert len(found) == 1, name
    node = found[0]
    node.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), 'exec'), namespace)
    return namespace[name]

layout = extract(sources['layout'], 'late_layer_tail_layout')
cp_layout = extract(sources['backend'], '_late_layer_tail_cp_layout')
scatter = extract(sources['model'], '_scatter_tail_rows')
gather_ids = extract(sources['model'], '_gather_late_cp_ids_v88')
rows = []
cases = [[1], [127], [128], [129], [8192], [4096], [8192]*8,
         [3,129,1,515], [128,129,130,131,132,133,134,135], [0,257,7]]
for lengths in cases:
    seqs = [n+90000+i*23 for i,n in enumerate(lengths)]
    indices, tails, floor = layout(extend_lens_cpu=lengths, seq_lens_cpu=seqs, tail_len=128, device=torch.device('cpu'))
    expected = []; expected_floor = []; start = 0
    for n,s in zip(lengths,seqs):
        expected.extend(range(start+max(0,n-128),start+n))
        expected_floor.extend([s-min(n,128)]*min(n,128))
        start += n
    assert indices.tolist() == expected and floor.tolist() == expected_floor
    full_ids = torch.arange(sum(lengths),dtype=torch.int64)+17
    positions = torch.cat([torch.arange(s-n,s,dtype=torch.int64) for n,s in zip(lengths,seqs)])
    batch = SimpleNamespace(batch_size=len(lengths), positions=positions)
    for cp in (4,8):
        layouts=[]; local_ids=[]; local_states=[]
        for rank in range(cp):
            parallel = SimpleNamespace(attn_cp_rank=rank,attn_cp_size=cp)
            item = cp_layout(None,batch,indices,torch.tensor(tails,dtype=torch.int32))
            local_full = full_ids[rank::cp]
            selected = local_full[item['local_token_indices']]
            selected = torch.cat([selected,selected.new_zeros(item['pad_rows'])])
            local_ids.append(selected)
            x = torch.stack([selected,selected+11],dim=1)
            local_states.append(x)
            layouts.append(item)
            assert item['local_lens_cpu'] == [sum(1 for k in expected[sum(tails[:i]):sum(tails[:i+1])] if k%cp==rank) for i in range(len(tails))]
        gathered = torch.cat(local_ids)
        for rank,item in enumerate(layouts):
            seen=[]
            def delegate(x):
                seen.append(x.clone())
                assert x.shape == (len(local_ids[rank]),1) and x.dtype==torch.int64
                return gathered[:,None].clone()
            namespace['attn_cp_interleave_gather']=delegate
            actual = gather_ids(local_ids[rank])
            assert len(seen)==1 and torch.equal(seen[0][:,0],local_ids[rank])
            assert torch.equal(actual[item['cp_metadata'].gather_index], full_ids[indices])
            count = len(item['local_token_indices'])
            tail = SimpleNamespace(scatter_indices=None,contiguous_start=None,token_indices=item['local_token_indices'])
            num_tokens=(sum(lengths)+cp-1)//cp
            output=scatter(tail,local_states[rank],num_tokens)
            assert torch.equal(output[tail.token_indices],local_states[rank][:count])
        rows.append(dict(extend_lens=lengths,cp=cp,tail_rows=len(indices),per_rank_rows=[len(x) for x in local_ids],passed=True))

# Prove the model delta is confined to the intended branch plus helper.
old=ast.parse((R/'model_text_cp8_v26.py').read_text()); new=ast.parse(sources['model'].read_text())
def inventory(tree):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
a,b=inventory(old),inventory(new)
assert set(b)-set(a)=={'_gather_late_cp_ids_v88'} and not set(a)-set(b)
assert {n for n in a if a[n]!=b[n]}=={'_forward_layers_hc_pre_from_prev'}
report=dict(status='passed_cpu_tail_layout_and_id_contract',at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            cuda_available=False,cases=len(rows),rows=rows,source_sha256={n:sha(p) for n,p in sources.items()},
            model_ast_delta_verified=True,scope=__doc__)
Path('/out/result.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status=report['status'],cases=len(rows),cuda_available=False)))
