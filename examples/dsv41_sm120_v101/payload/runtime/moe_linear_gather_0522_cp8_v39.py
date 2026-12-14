"""Experimental opaque MXFP8/top-k CP gather; native expert and sum arithmetic.

Reference mode retains the adopted128-row-aligned packed-scale transport.
Candidate mode fuses packing/unpacking and supports arbitrary CP shard lengths
of at least128rows. Quality phases compare against unconsumed native MoE output.
Never deploy without the frozen payload gate and full-model cosine checks.
"""
import functools
import hashlib
import json
from pathlib import Path

_installed=False


def make_hook(config):
    global _installed
    assert not _installed
    import torch
    import flashinfer
    import moe_linear_wire as linear_wire
    assert hashlib.sha256(Path(linear_wire.__file__).read_bytes()).hexdigest()=='09f8f3ad5314c6df73984dccd626c6b595f14a97a69ba84484ec7d01cc77984b'
    from sglang.srt.models import deepseek_v4 as model
    from sglang.srt.models import deepseek_v2 as moe_model
    from sglang.srt.layers import linear
    from sglang.srt.layers.moe import topk,hash_topk
    from sglang.srt.layers.moe.token_dispatcher import standard
    from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.multimodal.dsv41 import vl_routing
    from sglang.srt.runtime_context import get_parallel,get_exec,get_forward
    from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder

    pinned={model:'b902e77b71b3cad711d8f851803fe7211bfc2efe19a686643f4eb49316e476d7',
            moe_model:'1edf877e54ca6acf37e2d7dccb1704054175e2b78b8737bb9b617ffc97a2134e',
            linear:'3ce31df0a8aab09ed8afa0ada8c0ce30ca207a748c02c3073d7f53648b9b7c3c',
            topk:'cc9fdacbe95dce71dcd5d60d89ba2e687e585caba1a3dfb52c0bd3716cb2f3b6',
            hash_topk:'491ec8853a08c667c003cb08c53ee6299a84944bf15f6e9ee390af9c13ddddc9',
            standard:'ae50c4634f4024db4f6e80d09b028c2ce2f6e99805f7a89e2b8e15f90836aa19',
            flashinfer_cutlass:'652c8d72167110f448cc0a4b83b3ed6111b0d3a43bfd2f54eadf588d1dbf2cba',
            fp8_utils:'31ee485f151f504d70a7c7e7e99d067d8fc412c9c3434ce0336545927b0585e6'}
    pinned[vl_routing]='4ea6c6baa6ad4626de0b7e0065d0051ecb7bd1e3a7a8ba69300af49d0b30ce1e'
    for module,sha in pinned.items():assert hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()==sha
    parallel=get_parallel();group=parallel.attn_cp_group
    assert parallel.attn_cp_size==8 and parallel.attn_dp_size==parallel.attn_tp_size==1
    assert group.world_size==8 and group.rank_in_group==parallel.attn_cp_rank
    cp_rank=parallel.attn_cp_rank;rank=parallel.world_group.rank
    root=Path(config['output']);root.mkdir(parents=True,exist_ok=True)
    control=Path(config['control']);current=json.loads(control.read_text())
    context=None;checked=set();payload_checked=set()
    state=dict(rank=rank,cp_rank=cp_rank,failures=0,current_control=current,phases={},operator_checks=[],payload_checks=[],
               source_sha256={m.__name__:s for m,s in pinned.items()},scope='Opaque native MXFP8/top-k gather; original shared/routed GEMMs and BF16 reduce-scatter. Reference uses adopted aligned packed-scale transport; candidate uses fused linear-scale transport on arbitrary shards. No shape-altering expert compaction or weight quantization.')
    native_quant=flashinfer.mxfp8_quantize
    native_gather=model.attn_cp_interleave_gather
    native_ffn=model.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync
    native_column_forward=linear.ColumnParallelLinear.forward
    native_vision_topk=moe_model.vision_topk

    def save():
        p=root/f'rank{rank}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)

    def phase():
        return state['phases'].setdefault(current['epoch'],dict(control=dict(current),calls=0,candidate_calls=0,
            native_calls=0,reference_quantized_calls=0,quantized_calls=0,shadow_calls=0,local_payload_bytes=0,original_local_bf16_bytes=0,layers={},shapes={},execution_modes={}))

    def unpack_scale(sf,rows):
        padded=(rows+127)//128*128
        assert sf.numel()==padded*160
        x=sf.reshape(padded//128,40,32,4,4).permute(0,3,2,1,4).contiguous().reshape(padded,160)[:rows]
        return (x.to(torch.int32)<<23).view(torch.float32)

    def native_route(hidden):
        mlp=context['mlp'];batch=context['forward_batch']
        with get_forward().scoped(mlp_reduce_scatter=True),model._every_row_routed(batch,hidden.shape[0]):
            router=context['native_gate_forward'](hidden,None)
            topk_kwargs=dict(num_token_non_padded=batch.moe_num_token_non_padded(),expert_location_dispatch_info=None)
            if mlp.gate.e_score_correction_bias_vl is not None:
                selected=native_vision_topk(mlp,router,context['input_ids_global'],num_token_non_padded=batch.moe_num_token_non_padded())
            else:
                if getattr(mlp,'is_hash',False):topk_kwargs['input_ids']=context['input_ids_global']
                selected=context['native_topk_forward'](hidden,router,**topk_kwargs)
        return router,selected

    def same_bytes(x,y):
        return x.shape==y.shape and x.dtype==y.dtype and torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))

    def topk_transport(output):
        assert context is not None
        assert type(output) in (topk.StandardTopKOutput,topk.StandardTopKOutputPacked)
        module=context['mlp'].topk
        assert type(get_global_expert_distribution_recorder()).__name__=='_ExpertDistributionRecorderNoop'
        assert getattr(module,'waterfill_balancer',None) is None
        hidden=context['local'];rows=hidden.shape[0];start=cp_rank*rows
        assert output.topk_ids.shape==output.topk_weights.shape==(rows*8,6)
        assert output.topk_ids.dtype==torch.int32 and output.topk_weights.dtype==torch.float32
        q,sf=native_quant(hidden,is_sf_swizzled_layout=True,alignment=32)
        assert q.shape==hidden.shape
        base=linear_wire.pack(q,sf,output.topk_ids,output.topk_weights,row_start=start)
        has_packed=type(output) is topk.StandardTopKOutputPacked
        if has_packed:
            local_packed=output.packed_topk_ids[start:start+rows].contiguous()
            assert local_packed.dtype==torch.int32 and tuple(local_packed.shape)==(rows,6)
            packet=torch.cat([base,local_packed.view(torch.uint8).reshape(-1)])
        else:packet=base
        assert packet.numel()==rows*(5352 if has_packed else 5328)
        received=torch.empty(8*packet.numel(),dtype=torch.uint8,device=hidden.device)
        torch.distributed.all_gather_into_tensor(received,packet,group=group.device_group)
        if has_packed:
            matrix=received.reshape(8,packet.numel())
            core=matrix[:,:base.numel()].contiguous().reshape(-1)
            packed=matrix[:,base.numel():].contiguous().view(torch.int32).reshape(rows*8,6)
        else:core=received;packed=None
        context['q'],context['sf'],ids,weights,context['shared_scale']=linear_wire.unpack(core,rows,ranks=8)
        context['packet_bytes']=packet.numel();context['transport_calls']+=1
        # Direct same-input operand/routing comparison is diagnostic only.
        # It adds an unconsumed native BF16 gather, never used during timing.
        key=(int(context['layer_id']),rows)
        if current.get('capture_isl') is not None and key not in payload_checked:
            native_hidden=native_gather(hidden)
            qr,sfr=native_quant(native_hidden,is_sf_swizzled_layout=True,alignment=32)
            _,ref=native_route(native_hidden)
            checks=dict(quantized_values=same_bytes(context['q'],qr),
                valid_scale_exponents=same_bytes(context['shared_scale'],unpack_scale(sfr,rows*8)),
                ids=same_bytes(ids,ref.topk_ids),weights=same_bytes(weights,ref.topk_weights),
                packed_topk=(same_bytes(packed,ref.packed_topk_ids) if has_packed else not hasattr(ref,'packed_topk_ids')))
            record=dict(epoch=current['epoch'],layer=key[0],global_rows=rows*8,checks=checks,
                passed=all(checks.values()),bytes_per_token=5352 if has_packed else 5328,
                scale_scope='All real rows; unused padded rows are excluded.')
            state['payload_checks'].append(record)
            assert record['passed'],('Quantized wire operand mismatch',record)
            payload_checked.add(key)
        if has_packed:return topk.StandardTopKOutputPacked(weights,ids,None,packed)
        return topk.StandardTopKOutput(weights,ids,None)

    @functools.wraps(native_gather)
    def gather(hidden):
        if context is None:return native_gather(hidden)
        assert hidden.data_ptr()==context['local'].data_ptr() and context['gather_calls']==0
        context['gather_calls']+=1
        n=hidden.shape[0]
        placeholder=torch.zeros((8*n,5120),dtype=hidden.dtype,device=hidden.device)
        placeholder[n*cp_rank:n*(cp_rank+1)].copy_(hidden)
        context['placeholder']=placeholder
        router,selected=native_route(placeholder)
        context['topk_output']=topk_transport(selected)
        context['router']=router;context['ready']=True
        return placeholder

    @functools.wraps(native_vision_topk)
    def vision_topk(mlp,logits,input_ids,num_token_non_padded=None):
        if context is None or mlp is not context['mlp']:
            return native_vision_topk(mlp,logits,input_ids,num_token_non_padded=num_token_non_padded)
        assert context['ready'] and logits.data_ptr()==context['router'].data_ptr()
        assert input_ids is context['input_ids_global']
        context['topk_calls']+=1
        return context['topk_output']

    @functools.wraps(native_quant)
    def routed_quant(x,*args,**kwargs):
        if context is None:return native_quant(x,*args,**kwargs)
        if x.data_ptr()!=context['placeholder'].data_ptr():return native_quant(x,*args,**kwargs)
        assert not args and kwargs==dict(is_sf_swizzled_layout=True,alignment=32)
        assert context['transport_calls']==1 and x.shape==context['q'].shape
        context['routed_calls']+=1
        return context['q'],context['sf']

    @functools.wraps(native_column_forward)
    def column_forward(self,input_):
        x=input_
        if context is None or self is not context['mlp'].shared_experts.gate_up_proj:
            return native_column_forward(self,x)
        assert isinstance(x,torch.Tensor) and x.data_ptr()==context['placeholder'].data_ptr()
        assert context['transport_calls']==1
        context['shared_calls']+=1
        return native_column_forward(self,(context['q'],context['shared_scale']))

    @functools.wraps(native_ffn)
    def ffn(self,hidden_states,forward_batch,*,input_ids,input_ids_global,return_moe_output=False):
        nonlocal context
        assert context is None
        hidden=hidden_states
        kwargs=dict(input_ids=input_ids,input_ids_global=input_ids_global,return_moe_output=return_moe_output)
        p=phase();p['calls']+=1
        route=p['execution_modes'].setdefault(forward_batch.forward_mode.name,dict(calls=0,candidate_calls=0))
        route['calls']+=1
        layer=p['layers'].setdefault(str(self.layer_id),dict(calls=0,candidate_calls=0));layer['calls']+=1
        key=str(hidden.shape[0]*8);p['shapes'][key]=p['shapes'].get(key,0)+1
        eligible=(current['mode']=='candidate' and forward_batch.forward_mode.name=='EXTEND'
            and model.is_cp_active(forward_batch)
            and model.get_moe_a2a_backend().is_none() and hidden.ndim==2 and hidden.shape[1]==5120
            and hidden.dtype==torch.bfloat16 and hidden.is_contiguous() and hidden.shape[0]>=128
            and (current['mode']=='candidate' or hidden.shape[0]%128==0))
        if not eligible:
            p['native_calls']+=1
            return native_ffn(self,hidden,forward_batch,**kwargs)
        mlp=self.mlp
        assert not get_exec().moe.enable_eplb
        assert type(mlp.experts.dispatcher) is standard.StandardDispatcher
        assert mlp.experts.dispatcher.skip_local_expert_mapping
        assert not standard.should_use_flashinfer_cutlass_moe_fp4_allgather()
        assert mlp.experts.moe_runner_config.inplace and not mlp._shared_expert_tp1
        assert not mlp._fuse_shared_experts_inside_sbo and mlp.num_fused_shared_experts==0
        assert not mlp._moe_quant_once_enabled()
        assert not get_forward().sp_active
        method=mlp.shared_experts.gate_up_proj.quant_method
        assert not method.use_mxfp8 and method.block_quant and list(method.weight_block_size)==[32,32]
        p['quantized_calls']+=1
        if current['mode']=='candidate':
            p['candidate_calls']+=1;layer['candidate_calls']+=1;route['candidate_calls']+=1
        else:p['reference_quantized_calls']+=1
        context=dict(mlp=mlp,layer_id=int(self.layer_id),local=hidden,forward_batch=forward_batch,input_ids_global=input_ids_global,
            gather_calls=0,transport_calls=0,routed_calls=0,shared_calls=0,gate_calls=0,topk_calls=0,ready=False,
            native_gate_forward=mlp.gate.forward,native_topk_forward=mlp.topk.forward)
        absent=object()
        saved_gate=mlp.gate.__dict__.get('forward',absent)
        saved_topk=mlp.topk.__dict__.get('forward',absent)

        def cached_gate(hidden_states,gemm_output_zero_allocator=None):
            assert context['ready'] and hidden_states.data_ptr()==context['placeholder'].data_ptr()
            assert gemm_output_zero_allocator is None
            context['gate_calls']+=1
            return context['router']

        def cached_topk(hidden_states,router_logits,**topk_kwargs):
            assert context['ready'] and hidden_states.data_ptr()==context['placeholder'].data_ptr()
            assert router_logits.data_ptr()==context['router'].data_ptr()
            assert topk_kwargs['expert_location_dispatch_info'] is None
            if getattr(mlp,'is_hash',False):assert topk_kwargs['input_ids'] is input_ids_global
            context['topk_calls']+=1
            return context['topk_output']

        mlp.gate.forward=cached_gate;mlp.topk.forward=cached_topk
        try:
            result=native_ffn(self,hidden,forward_batch,**kwargs)
            counters=['gather_calls','transport_calls','routed_calls','shared_calls','gate_calls','topk_calls']
            assert {k:context[k] for k in counters}==dict.fromkeys(counters,1)
            p['local_payload_bytes']+=context['packet_bytes'];p['original_local_bf16_bytes']+=hidden.numel()*hidden.element_size()
        except Exception:
            state['failures']+=1;save();raise
        finally:
            for module,saved in [(mlp.gate,saved_gate),(mlp.topk,saved_topk)]:
                if saved is absent:delattr(module,'forward')
                else:module.forward=saved
            context=None
        # Check the actual integrated MoE result against the original transport,
        # retaining the candidate result for the model. Timed phases skip this.
        check_key=(current['epoch'],int(self.layer_id),hidden.shape[0])
        if current.get('capture_isl') is not None and check_key not in checked:
            checked.add(check_key)
            result=result.clone()
            reference=native_ffn(self,hidden,forward_batch,**kwargs)
            same=torch.equal(result.contiguous().view(torch.uint8),reference.contiguous().view(torch.uint8))
            assert torch.isfinite(result).all().item() and torch.isfinite(reference).all().item()
            check=dict(epoch=current['epoch'],layer=int(self.layer_id),global_rows=hidden.shape[0]*8,byte_exact=same,cosine=1.,max_abs=0.)
            if not same:
                x=result.double().reshape(-1);y=reference.double().reshape(-1)
                nx=torch.linalg.vector_norm(x);ny=torch.linalg.vector_norm(y)
                check['cosine']=float((torch.dot(x,y)/(nx*ny)).item()) if nx.item() and ny.item() else (1. if nx.item()==ny.item()==0. else 0.)
                check['max_abs']=float((result.float()-reference.float()).abs().max().item())
            state['operator_checks'].append(check);p['shadow_calls']+=1
            if not check['cosine']>=.99999:
                state['failures']+=1;save();raise AssertionError(('Quantized gather MoE cosine rejected',check))
        return result

    model.attn_cp_interleave_gather=gather
    flashinfer.mxfp8_quantize=routed_quant
    moe_model.vision_topk=vision_topk
    linear.ColumnParallelLinear.forward=column_forward
    model.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync=ffn
    native_model_forward=model.DeepseekV4Model.forward
    @functools.wraps(native_model_forward)
    def model_forward(self,*args,**kwargs):
        nonlocal current
        value=json.loads(control.read_text());assert value['mode'] in ['reference','candidate']
        changed=value!=current
        if changed:save()
        current=value;state['current_control']=current
        try:return native_model_forward(self,*args,**kwargs)
        finally:
            assert context is None
            if changed or current.get('capture_isl') is not None or current['epoch'] in ['startup','drained']:save()
    model.DeepseekV4Model.forward=model_forward
    _installed=True;save()
    return lambda module,args,output:None
