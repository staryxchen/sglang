"""Same dense kernel and K32 arithmetic, extending known geometry to aligned M.

An optional same-input reference requires cosine >=0.99999; byte identity is diagnostic.
Control changes are consumed before a forward; the client drains a request and
checks all rank receipts before starting each measured phase.
"""
import bisect,hashlib,json,math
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
    templates={}
    for entry in table['choices']:
        parts=tuple(map(int,entry['key'].split('_')));templates.setdefault(parts[1:],[]).append((parts[0],entry))
    for values in templates.values():values.sort(key=lambda v:v[0])
    template_ms={key:[m for m,_ in values] for key,values in templates.items()}
    control=Path(config['control']);directory=Path(config['output']);directory.mkdir(parents=True,exist_ok=True)
    current=json.loads(control.read_text());current['shadow']=current.get('capture_isl') is not None;original=module._w8a8_block_fp8_matmul
    checked=set()
    state=dict(rank=rank,pp_rank=parallel.pp_group.rank_in_group,tp_rank=parallel.tp_group.rank_in_group,source_sha256=digest,hook_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               table_sha256=hashlib.sha256(table_path.read_bytes()).hexdigest(),current_control=current,
               total_forwards=0,phases={},failures=0,cosine_threshold=.99999,scope='Geometry-only dense0.5.22 largebatch trial; candidate outputs are consumed. One same-input operator shadow per matching shape per frozen phase; unknown calls retain native. Same-input shadow requires cosine>=.99999; byte equality is diagnostic. Known N/K/native-config/dtype/stride families may reuse the nearest smaller tuned M for128-aligned M<=32768. Every new shape is shadow-checked during capture. Other calls use original. Final model logits gate remains required.')
    def save():
        p=directory/f'rank{rank}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)
    class Kernel:
        def __getattr__(self,name):return getattr(original,name)
        def __getitem__(self,grid):
            def call(*args,**kwargs):
                m,n,k,gn,gk=map(int,args[5:10]);key=f'{m}_{n}_{k}_{gn}_{gk}'
                phase=state['phases'].setdefault(current['epoch'],dict(control=dict(current),calls=0,changed=0,shadow_calls=0,bytes_checked=0,failures=0,template_calls=0,shapes={}))
                assert phase['control']==current
                phase['calls']+=1
                tensors=dict(zip(['A','B','C','As','Bs'],args[:5]));entry=entries.get(key)
                templated=False
                if entry is None and m%128==0 and 128<=m<=32768:
                    family=(n,k,gn,gk)
                    index=bisect.bisect_right(template_ms.get(family,[]),m)-1
                    if index>=0:entry=templates[family][index][1];templated=True
                eligible=bool(entry and kwargs==entry['reference_config'] and
                    {name:str(t.dtype) for name,t in tensors.items()}==entry['dtypes'] and
                    {name:list(t.stride()) for name,t in tensors.items()}==entry['strides'])
                changed=eligible and current['mode']=='candidate'
                row=phase['shapes'].setdefault(key,dict(calls=0,eligible=0,changed=0,shadow_calls=0,all_bytes_equal=True,min_cosine=1.,max_abs=0.))
                row['calls']+=1;row['eligible']+=int(eligible)
                if not changed:return original[grid](*args,**kwargs)
                cfg=entry['config'];assert {q for q in kwargs if kwargs[q]!=cfg[q]}<={'BLOCK_SIZE_M','BLOCK_SIZE_N','GROUP_SIZE_M'}
                cg=(triton.cdiv(m,cfg['BLOCK_SIZE_M'])*triton.cdiv(n,cfg['BLOCK_SIZE_N']),)
                binary=original[cg](*args,**cfg)
                phase['changed']+=1;row['changed']+=1
                if templated:
                    phase['template_calls']+=1;row['template_source_key']=entry['key']
                check_key=(current['epoch'],key)
                if current['shadow'] and check_key not in checked:
                    checked.add(check_key)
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
