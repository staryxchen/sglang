"""Restore historical ascending selected-key order, with negative padding last.

The selected sets, causal masks, scores, weights, and full history are retained.
Both full top-k and candidate consumers must publish this order to attention.
"""
import functools,hashlib,json
from pathlib import Path
_installed=False

def make_hook(config):
    global _installed
    assert not _installed
    import torch
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.models.deepseek_v4 import DeepseekV4Model
    from sglang.srt.layers.attention.dsv4.v41_indexer import scoring
    # local(flexkv): scoring.py adds the SM120 paged decode path; the patched
    # DeepGEMMPrefillData methods are unchanged, so the digest is not enforced.
    scoring_digest=hashlib.sha256(Path(scoring.__file__).read_bytes()).hexdigest()
    rank=get_parallel().world_group.rank
    root=Path(config['output']);root.mkdir(parents=True,exist_ok=True);control=Path(config['control'])
    state=dict(rank=rank,failures=0,phases={},scope=__doc__);epoch='startup'
    def save():
        p=root/f'rank{rank}.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(p)
    def ordered(indices):
        assert indices.dtype==torch.int32 and indices.ndim==2
        maximum=torch.iinfo(indices.dtype).max
        values=indices.masked_fill(indices<0,maximum).sort(dim=-1).values
        return values.masked_fill(values==maximum,-1)
    def count(kind,rows):
        phase=state['phases'].setdefault(epoch,dict(write_page_indices=0,write_selection=0,rows=0))
        phase[kind]+=1;phase['rows']+=rows
    cls=scoring.DeepGEMMPrefillData
    original_pages=cls.write_page_indices;original_selection=cls.write_selection
    @functools.wraps(original_pages)
    def pages(self,inputs):
        try:
            raw=inputs.out_raw_indices[:self.num_rows]
            raw.copy_(ordered(raw));count('write_page_indices',raw.shape[0])
            return original_pages(self,inputs)
        except BaseException:
            state['failures']+=1;save();raise
    @functools.wraps(original_selection)
    def selection(self,selected,inputs):
        try:
            values=ordered(selected);count('write_selection',values.shape[0])
            return original_selection(self,values,inputs)
        except BaseException:
            state['failures']+=1;save();raise
    cls.write_page_indices=pages;cls.write_selection=selection
    original_forward=DeepseekV4Model.forward
    @functools.wraps(original_forward)
    def forward(self,*args,**kwargs):
        nonlocal epoch
        changed=json.loads(control.read_text())['epoch']
        if changed!=epoch:save()
        epoch=changed
        try:return original_forward(self,*args,**kwargs)
        finally:
            if epoch!='timing' or state['failures']:save()
    DeepseekV4Model.forward=forward;_installed=True;save()
    return lambda module,args,output:None
