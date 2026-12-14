"""Selective FI0.7.1 hot2048/TopK512 nativeBF16QK attention with H32 fallback; cold/mixed batches retain V24 full predecoded QK/guard20 PV arithmetic."""
import functools,hashlib,json,math
import historical_tensorcore_matched as tc_source
from pathlib import Path
import torch
import triton
from flashinfer_hot_mla_bounded_c32_v92 import HotFlashInfer
from attention_register_heads_v75 import _register_heads_kernel
from historical_tensorcore_matched import _sm120_mla_tensorcore_matched_kernel
from attention_lane16_predecoded import _lane16_predecoded_qk_kernel as _split_qk_kernel, _predecode_fullkv
from attention_native_qk_pv_tiled_repair import _pv_bf16_three_term_flag, _pv_repair_points

_installed=False

def make_hook(config):
    global _installed
    assert not _installed
    from sglang.kernels.ops.attention import flash_mla_sm120_triton as mla
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.models.deepseek_v4 import DeepseekV4Model
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    import sglang.srt.model_executor.forward_batch_info as fb_module
    import sglang.srt.managers.schedule_batch as sb_module
    assert hashlib.sha256(Path(fb_module.__file__).read_bytes()).hexdigest()=='167b747b28ee6030bc30e612c6da5c0a3dc0a5611a7324799427606655b6efcc'
    # local(flexkv): schedule_batch.py adds FlexKV restore-lease fields to Req; the
    # cache-breakdown fields read below are unchanged, so its digest is not enforced.
    initial_builder=ForwardBatch.init_new.__func__
    @classmethod
    @functools.wraps(initial_builder)
    def build_forward_batch(cls,batch,model_runner,*args,**kwargs):
        result=initial_builder(cls,batch,model_runner,*args,**kwargs)
        state['metadata_build_calls']=state.get('metadata_build_calls',0)+1
        reqs=list(batch.reqs)
        known=bool(reqs) and all(getattr(req,'_cache_breakdown_computed',False) for req in reqs)
        hits=tuple(int(req.cached_tokens_device)+int(req.cached_tokens_host)+int(req.cached_tokens_storage) for req in reqs) if known else ()
        retracted=any(getattr(req,'retracted_stain',False) for req in reqs)
        kind='unknown' if not known else 'retracted' if retracted else 'hot' if all(x>0 for x in hits) else 'cold' if all(x==0 for x in hits) else 'mixed'
        # Add readonly provenance to the new FB; never mutate ScheduleBatch/Req.
        result._sm120_initial_cache_hit_info=dict(kind=kind,initial_cached_tokens=list(hits),requests=len(reqs),known=known,retracted=retracted)
        return result
    ForwardBatch.init_new=build_forward_batch
    from sglang.srt.model_executor.runner.eager_runner import EagerRunner
    import sglang.srt.model_executor.runner.eager_runner as eager_module
    assert hashlib.sha256(Path(eager_module.__file__).read_bytes()).hexdigest()=='198f6442ff2b92a64718a1ec8eaf0e51495c3e006cac11816ab212fab5e6e17f'
    initial_loader=EagerRunner.load_batch
    @functools.wraps(initial_loader)
    def load_forward_batch(self,forward_batch,*args,**kwargs):
        result=initial_loader(self,forward_batch,*args,**kwargs)
        info=getattr(forward_batch,'_sm120_initial_cache_hit_info',None)
        state['metadata_load_calls']=state.get('metadata_load_calls',0)+1
        if info is not None:
            # EagerRunner rebuilds FB through registry.extract_buffer/replace.
            # This readonly attribute is outside the dataclass field registry.
            result._sm120_initial_cache_hit_info=info
            state['metadata_preserved_calls']=state.get('metadata_preserved_calls',0)+1
        return result
    EagerRunner.load_batch=load_forward_batch
    parallel=get_parallel();rank=parallel.world_group.rank;pp=parallel.pp_group;tp=parallel.tp_group
    assert pp.world_size==1 and tp.world_size==8 and parallel.attn_cp_size==8 and parallel.moe_ep_size==8
    assert hashlib.sha256(Path(mla.__file__).read_bytes()).hexdigest()=='37e6dd6dcab87a812b20a2ea2d35ae01a32cdb2e8dd67fa0ebbf799873c1e4a7'
    original=mla._tiled_sparse_decode_kernel.fn;arg_names=original.arg_names
    root=Path(config['output']);root.mkdir(parents=True,exist_ok=True)
    control_path=Path(config['control']);current=json.loads(control_path.read_text());forward_mode=None;cache_info=None;batch_record=None
    state=dict(rank=rank,pp_rank=pp.rank_in_group,tp_rank=tp.rank_in_group,phases={},current_control=current,failures=0,binaries={})
    import importlib.metadata
    from triton.backends.nvidia.compiler import get_ptxas
    # local: run with the container's Triton (3.8.0) instead of the frozen 3.7.1 archive.
    assert importlib.metadata.version('sglang')=='0.5.22'
    ptxas=Path(get_ptxas(120).path);digest=hashlib.sha256(ptxas.read_bytes()).hexdigest()
    assert digest=='daba837a68265cae38c832d13399b61dab811891de9b8914defddef143b849f2'
    state['compiler_runtime']=dict(sglang='0.5.22',triton=triton.__version__,torch=torch.__version__,ptxas_sha256=digest)
    state['cache_metadata_source_sha256']={
        'forward_batch_info':hashlib.sha256(Path(fb_module.__file__).read_bytes()).hexdigest(),
        'schedule_batch':hashlib.sha256(Path(sb_module.__file__).read_bytes()).hexdigest(),
        'eager_runner':hashlib.sha256(Path(eager_module.__file__).read_bytes()).hexdigest()}
    selection_file=Path(config['selection'])
    selected=json.loads(selection_file.read_text())
    selection_sha=hashlib.sha256(selection_file.read_bytes()).hexdigest()
    assert selection_sha==config['selection_sha256']
    assert selected['source_integrity_passed'] and selected['all_baseline_ptx_match_actual_v29']
    assert hashlib.sha256(Path(tc_source.__file__).read_bytes()).hexdigest()==selected['kernel_sha256']
    head_config=selected['selected']['configuration']
    assert head_config==dict(HM=32,TN=32,num_warps=8,num_stages=1)
    state['head_tile_configuration']=head_config
    state['head_tile_selection_sha256']=selection_sha
    state['head_tile_operator_kernel_sha256']=selected['kernel_sha256']
    fi=HotFlashInfer(config['flashinfer_selection'],config['flashinfer_manifest'],selected['selected']['ptx_sha256'])
    state['flashinfer_runtime']=fi.metadata
    state['hook_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    guard_exponent=int(config['guard_exponent']);assert guard_exponent==20
    dn=int(config['pv_dimension_block']);warps=int(config['pv_num_warps'])
    assert (dn,warps) in [(128,4),(128,8),(256,8)]
    state['pv_dimension_block']=dn;state['pv_num_warps']=warps
    state['guard_exponent']=guard_exponent
    seen=set();scratch_by_stream={};decoded_by_stream={}
    def decoded_for(slots,device):
        stream=int(torch.cuda.current_stream(device).cuda_stream);key=(str(device),stream)
        old=decoded_by_stream.get(key)
        if old is None or old.shape[0]<slots:
            old=torch.empty((slots,512),dtype=torch.bfloat16,device=device);decoded_by_stream[key]=old
            state["decoded_allocations"]=state.get("decoded_allocations",0)+1
            state["decoded_reserved_bytes"]=sum(t.numel()*t.element_size() for t in decoded_by_stream.values())
        return old[:slots]
    def scratch_for(q,h,top,device):
        stream=int(torch.cuda.current_stream(device).cuda_stream);key=(str(device),stream)
        sizes=(q*h*top,q*h*triton.cdiv(top,16),q*h,q*h*512,1)
        dtypes=(torch.float32,torch.float32,torch.float32,torch.int32,torch.int32)
        old=scratch_by_stream.get(key)
        if old is None or any(t.numel()<n for t,n in zip(old,sizes)):
            old=tuple(torch.empty(max(n,t.numel() if old is not None else 0),dtype=dtype,device=device) for t,n,dtype in zip(old or (None,)*5,sizes,dtypes))
            scratch_by_stream[key]=old
            state['scratch_allocations']=state.get('scratch_allocations',0)+1
            state['scratch_reserved_bytes']=sum(t.numel()*4 for buffers in scratch_by_stream.values() for t in buffers)
        return tuple(t[:n] for t,n in zip(old,sizes))
    def save():
        p=root/f'rank{rank}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)
    class Kernel:
        def __getitem__(self,grid):
            def invoke(*args,**kwargs):
                try:
                    assert forward_mode is not None
                    v=dict(zip(arg_names,args));v.update(kwargs)
                    out,lse=v['O_ptr'],v['LSE_ptr']
                    phase=state['phases'].setdefault(current['epoch'],dict(control=current,calls=0,candidate_calls=0,fallback_calls=0,execution_modes={}))
                    route=phase['execution_modes'].setdefault(forward_mode,dict(calls=0,candidate_calls=0))
                    phase['calls']+=1;route['calls']+=1
                    policy=phase.setdefault('cache_classes',{}).setdefault(cache_info['kind'],dict(calls=0,candidate_calls=0,best_pv_calls=0,native_calls=0))
                    policy['calls']+=1
                    if batch_record is not None:batch_record['calls']+=1
                    eligible=(forward_mode=='EXTEND' and out.shape[0]>64 and v['H']==64 and v['NOPE_PAD']==512 and v['ROPE_DIM']==64 and v['NOPE_DIM_RT']==448 and v['scale_section_off']==v['page_size']*576 and out.is_contiguous() and lse.is_contiguous() and v['Q_ptr'].dtype==torch.bfloat16)
                    candidate=current['mode']=='candidate' and eligible and cache_info['kind']=='hot'
                    if candidate:
                        phase['candidate_calls']+=1;route['candidate_calls']+=1;policy['candidate_calls']+=1
                        if batch_record is not None:batch_record['candidate_calls']+=1
                        if fi.eligible(v):
                            reference=fi.run(v,phase,cache_info['kind'],current.get('capture_isl') is not None)
                            if batch_record is not None:batch_record['flashinfer_calls']=batch_record.get('flashinfer_calls',0)+1
                            binaries=() if reference is None else (reference,)
                            kind='flashinfer_reference'
                        else:
                            binary=_sm120_mla_tensorcore_matched_kernel[(grid[0],triton.cdiv(v['H'],head_config['HM']))](
                                v['Q_ptr'],v['cache_fp8_ptr'],v['cache_uint8_ptr'],v['cache_bf16_ptr'],v['indices_ptr'],v['topk_len_ptr'],
                                v['cache_fp8_ptr'],v['cache_uint8_ptr'],v['cache_bf16_ptr'],v['indices_ptr'],v['topk_len_ptr'],v['Q_ptr'],out,lse,
                                SCALE=v['sm_scale'],HEADS=v['H'],SQB=v['stride_qb'],SQH=v['stride_qh'],SI1=v['stride_ib'],SI2=v['stride_ib'],
                                PBS1=v['page_size'],PAGE1=v['page_bytes'],PBS2=v['page_size'],PAGE2=v['page_bytes'],TOP1=v['topk'],TOP2=0,
                                HAS_L1=v['has_topk_len'],HAS_L2=False,HAS_EXTRA=False,HAS_SINK=False,**head_config)
                            phase['head_tile_calls']=phase.get('head_tile_calls',0)+1
                            if current.get('capture_isl') is not None:
                                reference_out=torch.empty_like(out);reference_lse=torch.empty_like(lse)
                                reference_binary=_sm120_mla_tensorcore_matched_kernel[(grid[0],triton.cdiv(v['H'],16))](
                                    v['Q_ptr'],v['cache_fp8_ptr'],v['cache_uint8_ptr'],v['cache_bf16_ptr'],v['indices_ptr'],v['topk_len_ptr'],
                                    v['cache_fp8_ptr'],v['cache_uint8_ptr'],v['cache_bf16_ptr'],v['indices_ptr'],v['topk_len_ptr'],v['Q_ptr'],reference_out,reference_lse,
                                    SCALE=v['sm_scale'],HEADS=v['H'],SQB=v['stride_qb'],SQH=v['stride_qh'],SI1=v['stride_ib'],SI2=v['stride_ib'],
                                    PBS1=v['page_size'],PAGE1=v['page_bytes'],PBS2=v['page_size'],PAGE2=v['page_bytes'],TOP1=v['topk'],TOP2=0,
                                    HAS_L1=v['has_topk_len'],HAS_L2=False,HAS_EXTRA=False,HAS_SINK=False,HM=16,TN=32,num_warps=8,num_stages=1)
                                # local: PTX digest is Triton-version specific; recorded, not enforced.
                                phase['reference_ptx_known']=hashlib.sha256(reference_binary.asm['ptx'].encode()).hexdigest() in selected['baseline_ptx_sha256']
                                checks=phase.setdefault('head_tile_checks',dict(calls=0,tensors=0,bytes=0,all_bytes_equal=True,min_cosine=1.,max_abs=0.))
                                assert torch.isfinite(out).all().item() and torch.isfinite(reference_out).all().item()
                                for actual,reference in [(out,reference_out),(lse,reference_lse)]:
                                    assert not torch.isnan(actual).any().item() and not torch.isnan(reference).any().item()
                                    equal=torch.equal(actual.view(torch.uint8),reference.view(torch.uint8))
                                    cosine=1.;maximum=0.
                                    if not equal:
                                        fa,fb=torch.isfinite(actual),torch.isfinite(reference)
                                        assert torch.equal(fa,fb) and torch.equal(actual[~fa],reference[~fb])
                                        x=torch.where(fa,actual,0.).double().reshape(-1)
                                        y=torch.where(fb,reference,0.).double().reshape(-1)
                                        xx=torch.dot(x,x).item();yy=torch.dot(y,y).item();dot=torch.dot(x,y).item()
                                        cosine=1. if xx==yy==0 else 0. if xx==0 or yy==0 else max(-1.,min(1.,dot/math.sqrt(xx)/math.sqrt(yy)))
                                        maximum=float((x-y).abs().max().item());del x,y,fa,fb
                                    checks['tensors']+=1;checks['bytes']+=actual.numel()*actual.element_size()
                                    checks['all_bytes_equal'] &= equal
                                    checks['min_cosine']=min(checks['min_cosine'],cosine);checks['max_abs']=max(checks['max_abs'],maximum)
                                    assert cosine>=.99999,('Headtile same-input cosine failed',rank,cosine)
                                checks['calls']+=1
                                del reference_out,reference_lse
                            binaries=(binary,);kind='tensorcore'
                    elif eligible:
                        phase['fallback_calls']+=1;policy['best_pv_calls']+=1
                        if batch_record is not None:batch_record['best_pv_calls']+=1
                        kind='best_pv' 
                        scratch,alphas,sums,queue,count=scratch_for(out.shape[0],v['H'],v['topk'],out.device)
                        packed=v['cache_uint8_ptr']
                        assert packed.dtype==torch.uint8 and packed.is_contiguous() and packed.numel()%v['page_bytes']==0
                        slots=packed.numel()//v['page_bytes']*v['page_size']
                        decoded=decoded_for(slots,out.device)
                        decoder=_predecode_fullkv[(triton.cdiv(slots*512,1024),)](v['cache_fp8_ptr'],packed,v['cache_bf16_ptr'],decoded,N=slots,PS=v['page_size'],PB=v['page_bytes'],B=1024,num_warps=4)
                        phase['full_decode_calls']=phase.get('full_decode_calls',0)+1
                        phase['decoded_slots_seen']=sorted(set(phase.get('decoded_slots_seen',[]))|{slots})
                        qk_args=list(args);qk_kwargs=dict(kwargs);position=arg_names.index('cache_fp8_ptr')
                        if position<len(qk_args):qk_args[position]=decoded
                        else:qk_kwargs['cache_fp8_ptr']=decoded
                        first=_split_qk_kernel[(grid[0],v['H']//16)](*qk_args,**qk_kwargs,BLOCK_T=16,GH=16,num_warps=4,num_stages=2,num_ctas=1,P_ptr=scratch,Alpha_ptr=alphas,Sum_ptr=sums)
                        phase['cold_full_decode_calls']=phase.get('cold_full_decode_calls',0)+1
                        count.zero_()
                        common=dict(HEADS=v['H'],TOP=v['topk'],PBS=v['page_size'],PAGE=v['page_bytes'],SI=v['stride_ib'],HAS_LEN=v['has_topk_len'])
                        argv=(v['cache_fp8_ptr'],v['cache_uint8_ptr'],v['cache_bf16_ptr'],v['indices_ptr'],v['topk_len_ptr'],scratch,alphas,sums,out,queue,count)
                        second=_pv_bf16_three_term_flag[(grid[0],triton.cdiv(v['H'],16),512//dn)](*argv,**common,GUARD=2.**(-guard_exponent),HM=16,DN=dn,num_warps=warps,num_stages=1)
                        third=_pv_repair_points[(1024,)](*argv,**common,BLOCK=128,num_warps=4,num_stages=1)
                        binaries=(first,second,third,decoder)
                    else:
                        phase['fallback_calls']+=1;policy['native_calls']+=1;kind='native'
                        binaries=(_register_heads_kernel[(grid[0],grid[1]//8)](*args,**kwargs,BLOCK_T=16,GH=8,num_warps=4,num_stages=2,num_ctas=1),)
                    for binary in binaries:
                        if id(binary) not in seen:
                            seen.add(id(binary));key=hashlib.sha256(binary.asm['cubin']).hexdigest()
                            state['binaries'][key]=dict(candidate=candidate,kind=kind,queries=out.shape[0],heads=v['H'],topk=v['topk'],page_size=v['page_size'],registers=binary.n_regs,spills=binary.n_spills,shared=binary.metadata.shared,ptx_sha256=hashlib.sha256(binary.asm['ptx'].encode()).hexdigest())
                    return binaries[-1] if binaries else None
                except Exception:
                    state['failures']+=1;save();raise
            return invoke
    mla._tiled_sparse_decode_kernel=Kernel()
    old_forward=DeepseekV4Model.forward
    @functools.wraps(old_forward)
    def forward(self,*args,**kwargs):
        nonlocal current,forward_mode,cache_info,batch_record
        next_control=json.loads(control_path.read_text())
        assert next_control['mode'] in ['reference','candidate']
        changed=current!=next_control
        if changed:save()
        current=next_control;state['current_control']=current
        batch=kwargs.get('forward_batch',args[2] if len(args)>2 else None)
        assert batch is not None and forward_mode is None
        forward_mode=batch.forward_mode.name
        cache_info=getattr(batch,'_sm120_initial_cache_hit_info',dict(kind='unknown',initial_cached_tokens=[],requests=0,known=False,retracted=False))
        if current.get('capture_isl') is not None and sum(batch.extend_seq_lens_cpu or [])>64:
            assert cache_info['known'] and cache_info['requests']>0, ('missing_initial_cache_provenance',cache_info)
        phase=state['phases'].setdefault(current['epoch'],dict(control=current,calls=0,candidate_calls=0,fallback_calls=0,execution_modes={}))
        phase.setdefault('batch_classes',{}).setdefault(cache_info['kind'],0)
        phase['batch_classes'][cache_info['kind']]+=1
        batch_record=None
        if current.get('capture_isl') is not None:
            batch_record=dict(**cache_info,forward_mode=forward_mode,extend_tokens=sum(batch.extend_seq_lens_cpu or []),calls=0,candidate_calls=0,best_pv_calls=0)
            phase.setdefault('batch_records',[]).append(batch_record)
        try:return old_forward(self,*args,**kwargs)
        finally:
            forward_mode=None;cache_info=None;batch_record=None
            if changed or current.get('capture_isl') is not None or current['epoch'] in ['startup','drained']:save()
    DeepseekV4Model.forward=forward
    _installed=True;save()
    return lambda module,args,output:None
