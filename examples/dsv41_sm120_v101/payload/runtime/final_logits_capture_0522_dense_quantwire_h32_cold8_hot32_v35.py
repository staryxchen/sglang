"""Read-only full-logit observer for official 0.5.22 ModelRunner.sample before sampling."""
import functools,hashlib,json
from pathlib import Path

_installed=False

def make_hook(config):
    global _installed
    assert not _installed
    import torch
    import sglang.srt.model_executor.model_runner as rm
    import sglang.srt.layers.logits_processor as lm
    from sglang.srt.runtime_context import get_parallel
    expected={'model_runner': '0192531598c05e5fc5316a634ba291b81b6bc1572694fb6b303abc26690a3899', 'logits_processor': '5643e7542ea6540b1f95f0e6c9aaa1b6f8eb1ea49dc8075d6dd327839ff8aa82'}
    assert hashlib.sha256(Path(rm.__file__).read_bytes()).hexdigest()==expected['model_runner']
    assert hashlib.sha256(Path(lm.__file__).read_bytes()).hexdigest()==expected['logits_processor']
    parallel=get_parallel();rank=parallel.world_group.rank;pp=parallel.pp_group;tp=parallel.tp_group
    root=Path(config['output']);root.mkdir(parents=True,exist_ok=True);control=Path(config['control'])
    state=dict(rank=rank,pp_rank=pp.rank_in_group,tp_rank=tp.rank_in_group,captures={},batch_captures={},failures=0,source_sha256=expected)
    def save():
        p=root/f'rank{rank}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)
    original=rm.ModelRunner.sample
    @functools.wraps(original)
    def sample(self,*args,**kwargs):
        if pp.rank_in_group==pp.world_size-1 and tp.rank_in_group==0:
            try:
                cfg=json.loads(control.read_text());isl=cfg.get('capture_isl')
                batch=kwargs['forward_batch'] if 'forward_batch' in kwargs else args[1]
                if cfg.get('batch_capture') and isl is not None and batch.forward_mode.name=='EXTEND':
                    lengths=list(batch.extend_seq_lens_cpu)
                    seqs=batch.seq_lens_cpu.tolist()
                    assert len(lengths)==len(seqs)
                    final=[i for i,(seq,length) in enumerate(zip(seqs,lengths)) if seq==isl and length>=64]
                    if final:
                        output=kwargs['logits_output'] if 'logits_output' in kwargs else args[0]
                        values=output.next_token_logits
                        assert values.dtype==torch.float32 and tuple(values.shape)==(len(seqs),129280)
                        assert torch.isfinite(values).all().item()
                        ids=batch.input_ids.detach().to(device='cpu',copy=True).tolist()
                        assert len(ids)>=sum(lengths)
                        epoch=cfg['epoch'];items=state['batch_captures'].setdefault(epoch,[])
                        offsets=[0]
                        for length in lengths:offsets.append(offsets[-1]+length)
                        for index in final:
                            tail=ids[offsets[index+1]-64:offsets[index+1]]
                            assert len(tail)==64
                            raw=values[index].detach().to(device='cpu',copy=True).contiguous().view(torch.uint8).numpy().tobytes()
                            filename=f'{epoch}_batch_{len(items)}.bin'
                            with (root/filename).open('xb') as f:f.write(raw)
                            items.append(dict(file=filename,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),
                                shape=[1,129280],dtype=str(values.dtype),control=cfg,row=index,batch_size=len(seqs),
                                full_seq_len=seqs[index],extend_len=lengths[index],batch_extend_tokens=sum(lengths),tail_token_ids=tail))
                        save()
                elif isl is not None and batch.forward_mode.name=='EXTEND' and batch.seq_lens_cpu.tolist()==[isl]:
                    epoch=cfg['epoch'];assert epoch not in state['captures']
                    output=kwargs['logits_output'] if 'logits_output' in kwargs else args[0]
                    value=output.next_token_logits;assert value.dtype==torch.float32 and tuple(value.shape)==(1,129280)
                    assert torch.isfinite(value).all().item()
                    raw=value.detach().to(device='cpu',copy=True).contiguous().view(torch.uint8).numpy().tobytes()
                    filename=epoch+'.bin'
                    with (root/filename).open('xb') as f:f.write(raw)
                    state['captures'][epoch]=dict(file=filename,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),shape=list(value.shape),dtype=str(value.dtype),control=cfg)
                    save()
            except Exception:
                state['failures']+=1;save();raise
        return original(self,*args,**kwargs)
    # Observe the actual native path; never change an operator's inputs/output.
    from sglang.srt.layers.attention.dsv4.v41_indexer.full_topk import FullTopKIndexer
    from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import DenseBlocksBackend
    from sglang.srt.models.deepseek_v4 import DeepseekV4Model
    state['indexer_routes']={}
    def instrument(cls,name):
        fn=getattr(cls,name)
        @functools.wraps(fn)
        def checked(self,inputs,*args,**kwargs):
            assert self.use_deep_gemm_prefill == True
            assert inputs.positions.shape[0]==inputs.x.shape[0]
            if not self.use_deep_gemm_prefill:
                assert inputs.req_rows is not None and inputs.req_rows.shape[0]==inputs.x.shape[0]
            key=cls.__name__+'.'+name
            row=state['indexer_routes'].setdefault(key,dict(calls=0,query_rows=0,layers={}))
            row['calls']+=1;row['query_rows']+=inputs.x.shape[0];row['use_deep_gemm_prefill']=self.use_deep_gemm_prefill
            layer=str(inputs.layer_id);row['layers'][layer]=row['layers'].get(layer,0)+1
            return fn(self,inputs,*args,**kwargs)
        setattr(cls,name,checked)
    instrument(FullTopKIndexer,'topk_prefill')
    instrument(DenseBlocksBackend,'publish_prefill')
    instrument(DenseBlocksBackend,'consume_prefill')
    import deep_gemm
    native_scores=deep_gemm.fp8_fp4_mqa_logits
    state['deep_gemm_calls']=0
    @functools.wraps(native_scores)
    def dg_scores(*args,**kwargs):
        state['deep_gemm_calls']+=1
        return native_scores(*args,**kwargs)
    deep_gemm.fp8_fp4_mqa_logits=dg_scores
    model_forward=DeepseekV4Model.forward
    @functools.wraps(model_forward)
    def observed_forward(self,*args,**kwargs):
        value=model_forward(self,*args,**kwargs)
        cfg=json.loads(control.read_text())
        if cfg['epoch']!='timing':save()
        return value
    DeepseekV4Model.forward=observed_forward
    rm.ModelRunner.sample=sample;_installed=True;save()
    return lambda module,args,output:None
