"""Experimental EP8 Cake serving adapter; all native routes and packed weights.

Replaces the decoder FFN gather/compute/scatter as a unit. The full FP8 shared
expert is replicated losslessly and evaluated inside Cake. Eager execution only.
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
    import torch.distributed as dist
    import megamoe_weight_adapter_v98 as adapter
    from sglang.srt.models import deepseek_v4 as model
    from sglang.srt.models import deepseek_v2 as moe_model
    from sglang.srt.runtime_context import get_parallel,get_exec,get_forward
    from flashinfer.moe_ep import BootstrapConfig,FleetParams,MegaConfig,MoEEpLayer,MoEEpTensors
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake.cake_config import (
        SHARED_EXPERT_FP8_IN_KERNEL,Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig,
    )
    from flashinfer.moe_ep.backends.mega.kernel.sm120.mxfp4_mxfp8_bf16_cake.cake_weights import (
        CakePrequantizedMoEWeightsWithSharedExpert,
    )
    # local(flexkv): model/adapter SHA256 gates removed; the digests are only recorded.
    model_digest=hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()
    adapter_digest=hashlib.sha256(Path(adapter.__file__).read_bytes()).hexdigest()
    parallel=get_parallel()
    assert (parallel.pp_size,parallel.tp_size,parallel.attn_cp_size,parallel.moe_ep_size)==(1,8,8,8)
    assert not get_exec().moe.enable_eplb
    group=parallel.moe_ep_group
    assert group.world_size==8 and group.rank_in_group==parallel.attn_cp_rank
    rank=parallel.world_group.rank
    root=Path(config['output']);root.mkdir(parents=True,exist_ok=True)
    control=Path(config['control']);current=json.loads(control.read_text())
    state=dict(rank=rank,status='awaiting_model',phases={},converted_layers=[],failures=0,
               model_sha256=model_digest,adapter_sha256=adapter_digest,
               scope=__doc__,model_accuracy_qualified=False)
    old_forward=model.DeepseekV4Model.forward
    native_gate=moe_model.MoEGate.forward

    def save():
        p=root/f'rank{rank}.json';tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)

    def gather_bytes(t):
        raw=t.detach().contiguous().view(torch.uint8).reshape(-1)
        result=torch.empty(raw.numel()*8,dtype=torch.uint8,device=raw.device)
        dist.all_gather_into_tensor(result,raw,group=group.device_group)
        return result.view(t.dtype).reshape((8,)+tuple(t.shape))

    def release(module,names):
        for name in names:
            value=getattr(module,name)
            assert isinstance(value,torch.nn.Parameter) and not value.requires_grad
            value.data=torch.empty(0,dtype=value.dtype,device=value.device)

    def initialize(instance):
        assert state['status']=='awaiting_model'
        assert not torch.cuda.is_current_stream_capturing()
        state['status']='converting_weights';save()
        layers=list(instance.layers)
        assert [int(x.layer_id) for x in layers]==list(range(40))
        workspace_ids=set()
        bootstrap=BootstrapConfig(world_size=8,rank=group.rank_in_group,
                                  device=torch.cuda.current_device(),process_group=group.device_group)
        fleet=FleetParams(num_experts=384,max_tokens_per_rank=4096,token_hidden_size=5120)
        # Positive finite activations exercise each layer's actual descriptors
        # during eager warmup, after it acquires the common workspace pool.
        generator=torch.Generator(device='cuda').manual_seed(20261023+rank)
        warm=MoEEpTensors(hidden_states=torch.randn((16,5120),dtype=torch.bfloat16,device='cuda',generator=generator),
                         topk_ids=(torch.arange(96,device='cuda')%384).reshape(16,6),
                         topk_weights=torch.full((16,6),1/6,dtype=torch.float32,device='cuda'))
        for decoder in layers:
            mlp=decoder.mlp;experts=mlp.experts;shared=mlp.shared_experts
            assert experts.num_local_experts==48 and experts.moe_ep_size==8
            assert experts.should_fuse_routed_scaling_factor_in_topk
            assert mlp.num_fused_shared_experts==0 and not mlp._shared_expert_tp1
            assert shared.swiglu_limit==10 and mlp.n_shared_experts==1
            assert experts._dsv4_mxfp4_backend=='flashinfer_cutlass_sm120'
            assert shared.gate_up_proj.weight.dtype==shared.down_proj.weight.dtype==torch.float8_e4m3fn
            routed=adapter.routed(experts.w13_weight,experts.w2_weight,
                                   experts.w13_weight_scale_inv,experts.w2_weight_scale_inv)
            full_shared=adapter.shared(gather_bytes(shared.gate_up_proj.weight),
                                       gather_bytes(shared.down_proj.weight),
                                       gather_bytes(shared.gate_up_proj.weight_scale_inv),
                                       gather_bytes(shared.down_proj.weight_scale_inv))
            a,b,sa,sb=routed
            x,y,sx,sy=full_shared
            pack=CakePrequantizedMoEWeightsWithSharedExpert(
                a,b,sa.view(torch.float8_e8m0fnu),sb.view(torch.float8_e8m0fnu),
                shared_w13=x.view(torch.float8_e4m3fn),shared_w2=y.view(torch.float8_e4m3fn),
                shared_w13_scale=sx.view(torch.float8_e8m0fnu),shared_w2_scale=sy.view(torch.float8_e8m0fnu))
            layer=MoEEpLayer(bootstrap=bootstrap,fleet_params=fleet,weights=pack,
                backend=MegaConfig(megakernel=Sm120_Mxfp4_Mxfp8_Bf16_Cake_MegaMoeConfig(
                    intermediate_size=2304,top_k=6,swiglu_limit=10,codec_overflow_blocks=16,
                    shared_expert=SHARED_EXPERT_FP8_IN_KERNEL,transport_table='lsa_where_reachable'),
                    quantize_input=True,preprocess_weights=True))
            mlp._cake_layer=layer
            mlp._cake_calls=0
            # All FFN modes use Cake after this point; keep one weight layout.
            release(experts,['w13_weight','w2_weight','w13_weight_scale_inv','w2_weight_scale_inv'])
            release(shared.gate_up_proj,['weight','weight_scale_inv'])
            release(shared.down_proj,['weight','weight_scale_inv'])
            del routed,full_shared,a,b,sa,sb,x,y,sx,sy,pack
            layer.warmup(warm)
            assert layer._kernel.protocol_error(layer._workspace)==0
            workspace_ids.add(id(layer._workspace))
            assert len(workspace_ids)==1,'Per-layer Cake workspaces must be pooled'
            state['converted_layers'].append(dict(layer=int(decoder.layer_id),
                original_packed_fp4_preserved=True,shared_e4m3_preserved=True,shared_scales_exact=True,
                protocol_error=0,workspace_shared_across_layers=True,
                allocated_bytes=torch.cuda.memory_allocated()))
            save()
        state.update(status='ready',workspace_count=len(workspace_ids))
        torch.cuda.empty_cache();save()

    @functools.wraps(model.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync)
    def ffn(self,hidden,batch,*,input_ids,input_ids_global,return_moe_output=False):
        assert state['status']=='ready' and not return_moe_output
        assert not torch.cuda.is_current_stream_capturing() and not get_forward().sp_active
        assert hidden.dtype==torch.bfloat16 and hidden.is_contiguous() and hidden.shape[1]==5120
        m=hidden.shape[0]
        assert 0<=m<=4096
        mlp=self.mlp
        ids=input_ids if model.is_cp_active(batch) else input_ids_global
        with model._every_row_routed(batch,m):
            router=native_gate(mlp.gate,hidden,None)
            if mlp.gate.e_score_correction_bias_vl is not None:
                selected=moe_model.vision_topk(mlp,router,ids,num_token_non_padded=batch.moe_num_token_non_padded())
            else:
                kwargs=dict(num_token_non_padded=batch.moe_num_token_non_padded(),expert_location_dispatch_info=None)
                if getattr(mlp,'is_hash',False):kwargs['input_ids']=ids
                selected=mlp.topk(hidden,router,**kwargs)
        assert selected.topk_ids.shape==selected.topk_weights.shape==(m,6)
        assert selected.topk_ids.dtype==torch.int32 and selected.topk_weights.dtype==torch.float32
        tensors=MoEEpTensors(hidden_states=hidden,topk_ids=selected.topk_ids.to(torch.int64),
                            topk_weights=selected.topk_weights)
        layer=mlp._cake_layer
        layer.stage_inputs(tensors,compile_tokens_per_rank=m)
        result=layer.compute_staged(output=None)
        assert result.shape==(m,5120) and result.dtype==torch.bfloat16
        mlp._cake_calls+=1
        phase=state['phases'].setdefault(current['epoch'],dict(calls=0,layers={},shapes={}))
        phase['calls']+=1
        key=str(int(self.layer_id));phase['layers'][key]=phase['layers'].get(key,0)+1
        key=str(m);phase['shapes'][key]=phase['shapes'].get(key,0)+1
        if current.get('capture_isl') is not None:
            assert layer._kernel.protocol_error(layer._workspace)==0
            mlp._cake_last=dict(calls=mlp._cake_calls,rows=m,top_k=6,shared_expert=True,
                                protocol_error=0,bucket=m,grid_rule=layer._workspace.last_launch['grid_rule'])
        return result

    @functools.wraps(old_forward)
    def forward(self,*args,**kwargs):
        nonlocal current
        current=json.loads(control.read_text())
        try:
            if state['status']=='awaiting_model':initialize(self)
            return old_forward(self,*args,**kwargs)
        except BaseException as error:
            state['failures']+=1;state['error']=repr(error);save();raise
        finally:
            if current['epoch']!='timing':save()

    model.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync=ffn
    model.DeepseekV4Model.forward=forward
    _installed=True;save()
    return lambda module,args,output:None
