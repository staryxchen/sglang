"""Use the unchanged dense kernel with audited geometry on exact known calls.

An optional same-input reference requires cosine >=0.99999; byte identity is diagnostic.
Control changes are consumed before a forward; the client drains a request and
checks all rank receipts before starting each measured phase.
"""
import hashlib,json,math,functools
from dense_mxfp8_k32_order_v61 import kernel as hardware_kernel
from pathlib import Path
import torch
import triton

def make_hook(config):
    from sglang.srt.runtime_context import get_parallel
    from sglang.kernels.ops.gemm import fp8_kernel as module
    parallel=get_parallel();rank=parallel.world_group.rank
    table_path=Path(config['table']);table=json.loads(table_path.read_text())
    digest=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    assert digest==table['source_sha256']
    entries={v['key']:v for v in table['choices']}
    control=Path(config['control']);directory=Path(config['output']);directory.mkdir(parents=True,exist_ok=True)
    current=json.loads(control.read_text());current['shadow']=current.get('capture_isl') is not None;original=module._w8a8_block_fp8_matmul
    state=dict(rank=rank,pp_rank=parallel.pp_group.rank_in_group,tp_rank=parallel.tp_group.rank_in_group,source_sha256=digest,hook_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               table_sha256=hashlib.sha256(table_path.read_bytes()).hexdigest(),current_control=current,
               total_forwards=0,phases={},failures=0,cosine_threshold=.99999,scope='Geometry-only dense0.5.22 trial; candidate outputs are consumed. One same-input operator shadow per matching shape per frozen phase; unknown calls retain native. Same-input shadow requires cosine>=.99999; byte equality is diagnostic. Unknown calls use original. Final model logits gate remains required.')
    from sglang.srt.layers.quantization import fp8 as fp8_module
    from sglang.srt.layers.quantization import fp8_utils as fp8_utils
    assert hashlib.sha256(Path(fp8_module.__file__).read_bytes()).hexdigest()=='2ad20c0d7d399d597230bf32aa85c7d470fb96f5c3ca32c498179292c2e6595c'
    assert hashlib.sha256(Path(fp8_utils.__file__).read_bytes()).hexdigest()=='31ee485f151f504d70a7c7e7e99d067d8fc412c9c3434ce0336545927b0585e6'
    selection_path=Path(config['hardware_selection']);selection=json.loads(selection_path.read_text())
    assert selection['source_integrity_passed'] and selection['threshold']==.97
    hardware={v['key']:v['selected']['configuration'] for v in selection['families'] if v['selected'] is not None}
    assert len(hardware)==5
    state['hardware_selection_sha256']=hashlib.sha256(selection_path.read_bytes()).hexdigest()
    state['hardware_kernel_sha256']=hashlib.sha256(Path(hardware_kernel.fn.__code__.co_filename).read_bytes()).hexdigest()
    state['scope']='Selected perK32zero-partial/RNadd MXFP8 GEMM on five byte-exact faster operator families; original FP8 A/B and exact power2 scales. All other shapes retain V29 geometry. Same-input originalK32 shadow once per shape/phase >=.99999. Full model gates required.'
    state['scale_contract_source_sha256']={'fp8':'2ad20c0d7d399d597230bf32aa85c7d470fb96f5c3ca32c498179292c2e6595c','fp8_utils':'31ee485f151f504d70a7c7e7e99d067d8fc412c9c3434ce0336545927b0585e6'}
    state['weight_scale_contract_checks']=[];state['hardware_binaries']={}
    dense_context=None;validated_weights={};seen_hardware=set()
    old_apply=fp8_module.Fp8LinearMethod.apply
    @functools.wraps(old_apply)
    def apply(method,layer,x,bias=None):
        nonlocal dense_context
        previous=dense_context;dense_context=None
        linear=method.w8a8_block_fp8_linear
        known=(not isinstance(x,tuple) and isinstance(linear,functools.partial)
               and linear.func is fp8_utils.triton_w8a8_block_fp8_linear
               and linear.keywords.get('act_scale_ue8m0') is True
               and list(method.weight_block_size or [])==[32,32]
               and getattr(method.quant_config,'scale_fmt',None)=='ue8m0'
               and not method.use_mxfp8
               and not (method.block_fp8_as_mxfp8 and getattr(layer,'block_fp8_mxfp8_ready',False)))
        if known:
            weight,scale=layer.weight,layer.weight_scale_inv
            identity=(weight.data_ptr(),None if torch.is_inference(weight) else weight._version,scale.data_ptr(),None if torch.is_inference(scale) else scale._version,tuple(weight.shape),tuple(scale.shape))
            if identity not in validated_weights:
                bits=scale.contiguous().view(torch.int32);exponent=(bits>>23)&255
                valid=scale.dtype==torch.float32 and bool(((bits>0)&(exponent>0)&(exponent<255)&((bits&0x7fffff)==0)).all().item())
                validated_weights[identity]=valid
                state['weight_scale_contract_checks'].append(dict(weight_shape=list(weight.shape),scale_shape=list(scale.shape),exact_positive_normal_pow2=valid))
            if validated_weights[identity]:dense_context=(weight.data_ptr(),scale.data_ptr())
        try:return old_apply(method,layer,x,bias)
        finally:dense_context=previous
    fp8_module.Fp8LinearMethod.apply=apply
    checked=set()
    def save():
        p=directory/f'rank{rank}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)
    class Kernel:
        def __getattr__(self,name):return getattr(original,name)
        def __getitem__(self,grid):
            def call(*args,**kwargs):
                m,n,k,gn,gk=map(int,args[5:10]);key=f'{m}_{n}_{k}_{gn}_{gk}'
                phase=state['phases'].setdefault(current['epoch'],dict(control=dict(current),calls=0,changed=0,shadow_calls=0,bytes_checked=0,failures=0,shapes={}))
                assert phase['control']==current
                phase['calls']+=1
                tensors=dict(zip(['A','B','C','As','Bs'],args[:5]));entry=entries.get(key)
                eligible=bool(entry and kwargs==entry['reference_config'] and
                    {name:str(t.dtype) for name,t in tensors.items()}==entry['dtypes'] and
                    {name:list(t.stride()) for name,t in tensors.items()}==entry['strides'])
                changed=eligible and current['mode']=='candidate'
                row=phase['shapes'].setdefault(key,dict(calls=0,eligible=0,changed=0,shadow_calls=0,all_bytes_equal=True,min_cosine=1.,max_abs=0.))
                row['calls']+=1;row['eligible']+=int(eligible)
                if not changed:return original[grid](*args,**kwargs)
                cfg=entry['config'];assert {q for q in kwargs if kwargs[q]!=cfg[q]}<={'BLOCK_SIZE_M','BLOCK_SIZE_N','GROUP_SIZE_M'}
                cg=(triton.cdiv(m,cfg['BLOCK_SIZE_M'])*triton.cdiv(n,cfg['BLOCK_SIZE_N']),)
                use_hardware=(key in hardware and dense_context==(tensors['B'].data_ptr(),tensors['Bs'].data_ptr()))
                if use_hardware:
                    hc=hardware[key]
                    hargs=[*args[:5],m,n,k,*tensors['A'].stride(),*tensors['B'].stride(),*tensors['As'].stride(),*tensors['Bs'].stride()]
                    binary=hardware_kernel[(triton.cdiv(m,hc['BM'])*triton.cdiv(n,hc['BNT']),)](*hargs,**hc)
                    phase['hardware_calls']=phase.get('hardware_calls',0)+1;row['hardware_calls']=row.get('hardware_calls',0)+1
                    if id(binary) not in seen_hardware:
                        seen_hardware.add(id(binary));ptx=binary.asm['ptx']
                        assert 'mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale' in ptx
                        binary_key=hashlib.sha256(binary.asm['cubin']).hexdigest()
                        state['hardware_binaries'][binary_key]=dict(shape=key,configuration=hc,ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest(),registers=binary.n_regs,spills=binary.n_spills,shared=binary.metadata.shared)
                else:binary=original[cg](*args,**cfg)
                phase['changed']+=1;row['changed']+=1
                check_key=(current['epoch'],key,use_hardware)
                if current['shadow'] and check_key not in checked:
                    checked.add(check_key)
                    if use_hardware:
                        av=tensors['As'];bits=av.contiguous().view(torch.int32);exponent=(bits>>23)&255
                        assert bool(((bits>0)&(exponent>0)&(exponent<255)&((bits&0x7fffff)==0)).all().item()),'Actual activation scale violates exact UE8M0 contract'
                        phase['hardware_scale_checks']=phase.get('hardware_scale_checks',0)+1
                        row['hardware_scale_checks']=row.get('hardware_scale_checks',0)+1
                    out=args[2];reference=torch.empty_strided(out.shape,out.stride(),dtype=out.dtype,device=out.device)
                    reference_args=list(args);reference_args[2]=reference
                    original[grid](*reference_args,**kwargs)
                    # torch.equal performs a reduction, with no full-sized Boolean
                    # indexing allocation. Eligibility requires recorded contiguous C.
                    equal=torch.equal(out.view(torch.uint8),reference.view(torch.uint8))
                    phase['shadow_calls']+=1;row['shadow_calls']+=1;phase['bytes_checked']+=out.numel()*out.element_size()
                    row['all_bytes_equal'] &= equal
                    cosine=1.;max_abs=0.;finite=bool(torch.isfinite(out).all().item())
                    if not equal:
                        u=out.double().reshape(-1);v=reference.double().reshape(-1)
                        finite=finite and bool(torch.isfinite(v).all().item())
                        dot=torch.dot(u,v).item();xx=torch.dot(u,u).item();yy=torch.dot(v,v).item()
                        cosine=(1. if xx==yy==0 else 0. if xx==0 or yy==0 else max(-1.,min(1.,dot/math.sqrt(xx)/math.sqrt(yy)))) if finite else 0.
                        max_abs=float((u-v).abs().max().item());del u,v
                    row['min_cosine']=min(row['min_cosine'],cosine);row['max_abs']=max(row['max_abs'],max_abs)
                    if use_hardware:
                        phase['hardware_shadow_calls']=phase.get('hardware_shadow_calls',0)+1;row['hardware_shadow_calls']=row.get('hardware_shadow_calls',0)+1
                    if not finite or cosine<.99999:
                        phase['failures']+=1;state['failures']+=1;save()
                        raise AssertionError(f'Dense geometry cosine gate failed rank={rank} shape={key} cosine={cosine}')
                return binary
            return call
    module._w8a8_block_fp8_matmul=Kernel()
    save();print(f'DENSE_RUNTIME_READY rank={rank}',flush=True)
    from sglang.srt.models.deepseek_v4 import DeepseekV4Model
    saved_forward=DeepseekV4Model.forward
    def controlled_forward(self,*args,**kwargs):
        nonlocal current
        value=json.loads(control.read_text());assert value['mode'] in ['reference','candidate']
        value['shadow']=value.get('capture_isl') is not None
        changed=value!=current
        if changed:save()
        current=value;state['current_control']=current;state['total_forwards']+=1
        try:return saved_forward(self,*args,**kwargs)
        except BaseException:
            state['failures']+=1;save();raise
        finally:
            if current['epoch']!='timing':save()
    DeepseekV4Model.forward=controlled_forward
    def post(module,args,output):return None
    return post
