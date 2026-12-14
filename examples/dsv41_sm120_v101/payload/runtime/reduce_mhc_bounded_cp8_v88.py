"""Controlled geometry ablations on native0.5.22; no weight or history changes.

Variants: native, reduce_scatter, legacy_combine, both. Diagnostic control is read once
per model forward. Timing requires choosing a separately qualified variant.
"""
import functools
import hashlib
import json
from pathlib import Path

_installed=False


def make_hook(config):
    global _installed
    assert not _installed
    from sglang.kernels.ops.attention import flash_mla_sm120_triton as mla
    from sglang.srt.models import deepseek_v4_mhc as mhc
    from sglang.srt.models.deepseek_v4 import DeepseekV4Model
    from sglang.srt.runtime_context import get_parallel
    from sglang.kernels.ops.layernorm.mhc import hc_combine

    source={m.__name__:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in [mla,mhc]}
    assert source==config['source_sha256']
    parallel=get_parallel();assert parallel.attn_cp_size==8 and parallel.pp_group.world_size==1 and parallel.tp_group.world_size==8 and parallel.moe_ep_size==8
    rank=parallel.world_group.rank
    root=Path(config['output']);root.mkdir(exist_ok=True,parents=True);control=Path(config['control'])
    current=dict(epoch='startup',geometry='both')
    state=dict(rank=rank,failures=0,phases={},source_sha256=source,scope=__doc__)

    def save():
        p=root/f'rank{rank}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)

    def phase():
        p=state['phases'].setdefault(current['epoch'],dict(geometry=current.get('geometry','native'),attention_calls=0,fixed16_calls=0,combine_calls=0,legacy_combine_calls=0,native_attention_configs={}))
        assert p['geometry']==current.get('geometry','native')
        return p

    import inspect,textwrap
    import torch
    from sglang.srt.models import deepseek_v4 as model
    # local(flexkv): whole-file gate removed; the exact-snippet asserts below still guard the rewrite.
    state['model_sha256']=hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()
    original_ffn=model.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync
    function_source=inspect.getsource(original_ffn)
    old = """                parallel = get_parallel()
                hidden_states = parallel.tp_group.all_reduce(hidden_states)
                hidden_states = hidden_states.tensor_split(parallel.attn_cp_size)[
                    parallel.attn_cp_rank
                ].contiguous()
"""
    new = "                hidden_states = _rs_v13(hidden_states)\n"
    assert function_source.count(old)==1
    changed_source=textwrap.dedent(function_source.replace(old,new))
    assert changed_source.count('attn_cp_interleave_gather(hidden_states)')==1
    changed_source=changed_source.replace('attn_cp_interleave_gather(hidden_states)','_cp_gather_dynamic_v28(hidden_states)')
    state.update(ffn_native_sha256=hashlib.sha256(function_source.encode()).hexdigest(),ffn_candidate_sha256=hashlib.sha256(changed_source.encode()).hexdigest(),ffn_replacement_old=old,ffn_replacement_new=new)

    def reduce_scatter(x):
        assert x.dtype==torch.bfloat16 and x.ndim==2 and x.shape[1]==5120 and x.shape[0]%8==0
        p=phase();p['reduce_scatter_calls']=p.get('reduce_scatter_calls',0)+1
        shapes=p.setdefault('reduce_scatter_shapes',{});shapes[str(x.shape[0])]=shapes.get(str(x.shape[0]),0)+1
        return model.attn_cp_interleave_reduce_scatter(x)

    namespace=dict(model.__dict__,_rs_v13=reduce_scatter,_cp_gather_dynamic_v28=lambda hidden:model.attn_cp_interleave_gather(hidden))
    exec(compile('from __future__ import annotations\n'+changed_source,'<controlled_reduce_scatter_v13b>','exec',dont_inherit=True),namespace)
    candidate_ffn=namespace[original_ffn.__name__]

    @functools.wraps(original_ffn)
    def ffn(self,hidden_states,forward_batch,*args,**kwargs):
        p=phase();p['ffn_calls']=p.get('ffn_calls',0)+1
        eligible=(p['geometry'] in ('reduce_scatter','both') and self.config.model_type=='deepseek_v41'
                  and model.is_cp_active(forward_batch) and model.get_moe_a2a_backend().is_none())
        if eligible:
            p['candidate_ffn_calls']=p.get('candidate_ffn_calls',0)+1
            return candidate_ffn(self,hidden_states,forward_batch,*args,**kwargs)
        return original_ffn(self,hidden_states,forward_batch,*args,**kwargs)

    model.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync=ffn

    original_combine=mhc.combine

    @functools.wraps(original_combine)
    def combine(hc,hc_state,quantized=None):
        p=phase();p['combine_calls']+=1
        x=hc_state.residual
        if p['geometry'] in ('legacy_combine','both') and x.shape[0]>8:
            # Match historical prefill: round the combined streams to BF16,
            # then invoke the native RMSNorm. CP excludes cached/fused inputs.
            assert hc_state.input is None and hc.cfg.mult==4 and hc.cfg.hidden==5120
            p['legacy_combine_calls']+=1
            if hc_state.pre is None:
                return hc.norm(x[:,0,:].contiguous())
            return hc.norm(hc_combine(x.flatten(1),hc_state.pre,hc.cfg.mult,x.dtype))
        return original_combine(hc,hc_state,quantized)

    mhc.combine=combine
    original_forward=DeepseekV4Model.forward

    @functools.wraps(original_forward)
    def forward(self,*args,**kwargs):
        nonlocal current
        current=json.loads(control.read_text());current['geometry']='both'
        assert current.get('geometry','native') in ('native','reduce_scatter','legacy_combine','both')
        try:
            return original_forward(self,*args,**kwargs)
        except BaseException as e:
            state['failures']+=1;state['error']=repr(e);save();raise
        finally:
            if current['epoch']!='timing' or state['failures']:save()

    DeepseekV4Model.forward=forward
    _installed=True;save()
    return lambda module,args,output:None
