"""Read-only tracing of actual full/tail rows and unchanged native A8W4 MoE."""
import contextvars
import functools
import hashlib
import json
from pathlib import Path

_installed = False

def make_hook(config):
    global _installed
    assert not _installed
    import torch
    from sglang.srt.models import deepseek_v4 as model
    from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as moe
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_parallel, get_exec
    p = get_parallel()
    assert (p.pp_group.world_size,p.tp_group.world_size,p.attn_cp_size,p.moe_ep_size)==(1,8,8,8)
    assert get_exec().features.enable_decoder_swa_bounded_replay
    assert not get_exec().features.enable_encoder_swa_bounded_replay
    assert hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest()==config['model_sha256']
    rank=p.world_group.rank
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    control=Path(config['control']);current=json.loads(control.read_text())
    state=dict(rank=rank,cp_rank=p.attn_cp_rank,failures=0,phases={},
               model_sha256=config['model_sha256'],scope=__doc__)
    layer_context=contextvars.ContextVar('bounded_cp8_layer',default=None)
    active_record=None

    def save():
        path=output/f'rank{rank}.json';temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(path)

    old_forward=model.DeepseekV4Model.forward
    old_ffn=model.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync
    old_getter=moe._flashinfer_cutlass_fused_moe

    @functools.wraps(old_forward)
    def forward(self,*args,**kwargs):
        nonlocal current,active_record
        current=json.loads(control.read_text())
        batch=kwargs.get('forward_batch',args[2] if len(args)>2 else None)
        assert batch is not None
        active_record=None
        phase=state['phases'].setdefault(current['epoch'],dict(forwards=0,records=[],native_a8_calls=0,native_layers={}))
        phase['forwards']+=1
        if current.get('capture_isl') is not None and batch.forward_mode.name=='EXTEND':
            seqs=batch.seq_lens_cpu.tolist()
            if current['capture_isl'] in seqs:
                lens=list(batch.extend_seq_lens_cpu)
                full_rows=max(batch.attn_cp_metadata.per_rank_actual_token)
                indices=[];offset=0
                for n in lens:
                    indices.extend(range(offset+max(0,n-128),offset+n));offset+=n
                counts=[sum(i%8==r for i in indices) for r in range(8)]
                active_record=dict(seq_lens=seqs,extend_lens=lens,full_local_rows=full_rows,
                                   tail_local_rows=max(counts),tail_global_logical_rows=len(indices),
                                   tail_counts=counts,layers={},native_layers={})
                if rank==0:
                    active_record['full_input_ids']=batch.input_ids.detach().cpu().tolist()[:sum(lens)]
                phase['records'].append(active_record)
        try:
            assert self.late_layer_start==21
            return old_forward(self,*args,**kwargs)
        except BaseException as error:
            state['failures']+=1;state['error']=repr(error);save();raise
        finally:
            active_record=None
            if current['epoch']!='timing' or state['failures']:save()

    @functools.wraps(old_ffn)
    def ffn(self,hidden,batch,*args,**kwargs):
        layer=int(self.layer_id)
        token=layer_context.set(layer)
        try:
            if active_record is not None:
                expected=active_record['full_local_rows' if layer<=20 else 'tail_local_rows']
                assert hidden.shape==(expected,5120),(layer,tuple(hidden.shape),expected)
                active_record['layers'][str(layer)]=list(hidden.shape)
                if layer>=21:
                    tail=get_attn_backend().forward_metadata.late_layer_tail
                    assert tail is not None and tail.cp_metadata is batch.attn_cp_metadata
                    ids=kwargs['input_ids_global']
                    assert tuple(ids.shape)==(expected*8,),(layer,tuple(ids.shape),expected)
                    if layer==21:
                        active_record['tail_local_ids']=kwargs['input_ids'].detach().cpu().tolist()
                        active_record['tail_gathered_ids']=ids.detach().cpu().tolist()
            return old_ffn(self,hidden,batch,*args,**kwargs)
        finally:
            layer_context.reset(token)

    @functools.wraps(old_getter)
    def getter():
        native,activation=old_getter()
        @functools.wraps(native)
        def call(*args,**kwargs):
            layer=layer_context.get()
            if layer is not None:
                x=kwargs['input'];ids=kwargs['token_selected_experts'];weights=kwargs['token_final_scales']
                assert kwargs.get('use_mxfp8_act_scaling') and not kwargs.get('use_w4_group_scaling')
                assert x.dtype==torch.float8_e4m3fn
                assert tuple(ids.shape)==tuple(weights.shape)==(x.shape[0],6)
                assert ids.dtype==torch.int32 and weights.dtype==torch.float32
                phase=state['phases'][current['epoch']];phase['native_a8_calls']+=1
                k=str(layer);phase['native_layers'][k]=phase['native_layers'].get(k,0)+1
                if active_record is not None:
                    row=active_record['native_layers'].setdefault(k,dict(calls=0,rows=[]))
                    row['calls']+=1
                    if x.shape[0] not in row['rows']:row['rows'].append(x.shape[0])
            # Preserve native arguments, its list object and all auxiliary tensors.
            return native(*args,**kwargs)
        return call,activation

    model.DeepseekV4DecoderLayer._run_moe_ffn_dp_sync=ffn
    moe._flashinfer_cutlass_fused_moe=getter
    model.DeepseekV4Model.forward=forward
    _installed=True;save()
    return lambda module,args,output:None
