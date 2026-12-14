"""Qualify real8K cached batches with eight DISTINCT frozen fixture prompts.

Cases0/1 compare all retained complete logits to historical full-vocabulary gold.
The other six requests fill the batch with distinct inputs; their captured
vectors have finite-only checks, never claimed as gold-accuracy checks. Actual
prompt token IDs and raw responses are archived. Genuine8K hot forwards on
every rank are mandatory.
This diagnostic is never a throughput measurement.
"""
import argparse
import datetime
import gzip
import hashlib
import json
import math
import struct
import urllib.request
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--run', type=Path, required=True)
a = p.parse_args()
run = a.run
out = run/'batch_cosine'
out.mkdir()
fixture = json.loads((run/'fixture.json').read_text())
gold = {(v['isl'],v['case_id']):v for v in json.loads((run/'diagnostic/rdma_gold_manifest.json').read_text())['cases']}
report = dict(status='running', threshold=.97, required_hot_batch_tokens=8192,
    rows=[], auxiliary_rows=[], rounds=[], scope=__doc__)
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def write(path, value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n')
    tmp.replace(path)

def save():
    write(out/'probe.json',report)

def control(epoch, isl=None, batch=False):
    write(run/'logits_control.json',dict(mode='candidate',epoch=epoch,capture_isl=isl,batch_capture=batch))

def post(endpoint, body):
    request=urllib.request.Request('http://127.0.0.1:8010'+endpoint,
        data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with client.open(request,timeout=1200) as r:
        return r.read()

def generate(name, prompts):
    raw=post('/v1/completions',dict(model='DeepSeek-V4.1-Flash',prompt=prompts,
        max_tokens=1,temperature=0,ignore_eos=True,return_token_ids=True,logprobs=5))
    with gzip.open(out/(name+'.json.gz'),'wb') as f:
        f.write(raw)
    data=json.loads(raw)
    inputs=prompts if isinstance(prompts[0],list) else [prompts]
    assert data['usage']['prompt_tokens']==sum(map(len,inputs))
    assert data['usage']['completion_tokens']==len(inputs)
    assert len(data['choices'])==len(inputs)
    for choice in data['choices']:
        assert choice['prompt_token_ids']==inputs[choice['index']]
        assert len(choice['token_ids'])==1
    return dict(file=name+'.json.gz',response_sha256=hashlib.sha256(raw).hexdigest(),
        prompt_tokens=data['usage']['prompt_tokens'],requests=len(inputs),
        cached_tokens=(data['usage'].get('prompt_tokens_details') or {}).get('cached_tokens',0))

def vector(raw):
    assert len(raw)==517120
    values=struct.unpack('<129280f',raw)
    assert all(math.isfinite(v) for v in values)
    return values

def compare(x,y):
    dot=math.fsum(u*v for u,v in zip(x,y))
    xx=math.fsum(u*u for u in x)
    yy=math.fsum(v*v for v in y)
    cosine=max(-1.,min(1.,dot/math.sqrt(xx)/math.sqrt(yy)))
    return dict(cosine=cosine,passed=cosine>=.97,max_abs=max(abs(u-v) for u,v in zip(x,y)))

save()
try:
    groups={}
    for group in fixture['long_groups']:
        groups.setdefault(group['isl'],group)
    for isl,group in sorted(groups.items()):
        prompts=[group['prefix_ids']+case['suffix_ids'] for case in group['cases']]
        tails={tuple(ids[-64:]):i for i,ids in enumerate(prompts)}
        assert len(prompts)==len(tails)==8
        references={}
        for case_id in range(2):
            item=gold[isl,case_id]
            raw=(run/'gold_reference'/item['file']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==item['sha256']
            references[case_id]=(raw,vector(raw))
        for repeat in ['R1','R2']:
            epoch=f'batch_{isl}_{repeat}'
            control(epoch,isl,True)
            (out/(epoch+'_flush.response')).write_bytes(post('/flush_cache?timeout=30',{}))
            prefix=generate(epoch+'_prefix',group['prefix_ids'])
            assert prefix['cached_tokens']==0
            ordered=prompts
            response=generate(epoch,ordered)
            assert response['cached_tokens']>=8*(group['prefix_len']-256)
            assert response['cached_tokens']<=sum(map(len,ordered))
            state=json.loads((run/'final_logits/rank4.json').read_text())
            assert state['failures']==0
            captures=state['batch_captures'].get(epoch,[])
            counts={0:0,1:0}
            checks=[]
            auxiliary_count=0
            for capture in captures:
                assert capture['full_seq_len']==isl and capture['extend_len']>=64
                assert capture['control']['epoch']==epoch and capture['control']['batch_capture']
                case_id=tails[tuple(capture['tail_token_ids'])]
                raw=(run/'final_logits'/capture['file']).read_bytes()
                assert hashlib.sha256(raw).hexdigest()==capture['sha256'] and len(raw)==capture['bytes']
                actual_values=vector(raw)
                if case_id>=2:
                    report['auxiliary_rows'].append(dict(isl=isl,repeat=repeat,epoch=epoch,case_id=case_id,capture=capture,finite=True,scope='auxiliary finite-only, no gold claim'))
                    auxiliary_count+=1
                    continue
                reference,values=references[case_id]
                check=compare(actual_values,values)
                check['byte_exact']=raw==reference
                row=dict(isl=isl,repeat=repeat,epoch=epoch,case_id=case_id,capture=capture,gold_comparison=check)
                report['rows'].append(row)
                counts[case_id]+=1
                checks.append(check)
            attention=[json.loads((run/'historical_attention'/f'rank{i}.json').read_text()) for i in range(8)]
            peaks=[]
            for i,state in enumerate(attention):
                assert state['rank']==i and state['failures']==0
                phase=state['phases'][epoch]
                hot=[r for r in phase['batch_records'] if r['kind']=='hot' and r['candidate_calls']>0]
                peak=max([r['extend_tokens'] for r in hot],default=0)
                peaks.append(peak)
            shape_passed=(min(peaks)>=8192 and min(counts.values())>0 and
                          any(c['batch_extend_tokens']>=8192 for c in captures))
            passed=shape_passed and all(c['passed'] for c in checks)
            report['rounds'].append(dict(isl=isl,repeat=repeat,epoch=epoch,
                prefix=prefix,response=response,captured_rows=len(checks),auxiliary_captured_rows=auxiliary_count,total_captured_rows=len(captures),counts=counts,
                hot_batch_peaks_by_rank=peaks,shape_passed=shape_passed,passed=passed))
            save()
            print('BATCH_LOGITS',epoch,json.dumps(dict(passed=passed,rows=len(checks),
                min_cosine=min([c['cosine'] for c in checks],default=None),hot_peaks=peaks)),flush=True)
            if not passed:
                report['status']='rejected_batch_cosine' if shape_passed else 'rejected_batch_shape_coverage'
                break
        if report['status']!='running':
            break
    if report['status']=='running':
        assert len(report['rounds'])==12
        report['status']='passed_batch_cosine'
    control('batch_drained')
    write(out/'attention_audits.json',[json.loads((run/'historical_attention'/f'rank{i}.json').read_text()) for i in range(8)])
    write(out/'capture_audits.json',[json.loads((run/'final_logits'/f'rank{i}.json').read_text()) for i in range(8)])
    for file,folder in [('dense_audits.json','dense_audit'),('quantwire_audits.json','quantwire_audit'),('geometry_audits.json','geometry_audit')]:
        values=[json.loads((run/folder/f'rank{i}.json').read_text()) for i in range(8)]
        assert all(v['rank']==i and v['failures']==0 for i,v in enumerate(values))
        write(out/file,values)
    for state in json.loads((out/'attention_audits.json').read_text()):
        for r in report['rounds']:
            phase=state['phases'][r['epoch']]
            assert phase['head_tile_calls']+phase.get('flashinfer_calls',0)==phase['candidate_calls']
            assert phase['head_tile_calls']==phase['head_tile_checks']['calls']>0
            assert phase['flashinfer_calls']==phase['flashinfer_page_conversion_calls']==phase['flashinfer_checks']['calls']>0
            assert phase['flashinfer_checks']['min_cosine']>=.97
            assert phase['flashinfer_cache_classes']=={'hot':phase['flashinfer_calls']}
    epilogues=[json.loads((run/'epilogue_audit'/f'rank{i}.json').read_text()) for i in range(8)]
    for i,state in enumerate(epilogues):
        assert state['rank']==i and state['failures']==0
        for epoch in [r['epoch'] for r in report['rounds']]:
            phase=state['phases'][epoch]
            assert phase['changed']==phase['shadow_calls']>0 and phase['all_bytes_equal']
    write(out/'epilogue_audits.json',epilogues)
    dense=json.loads((out/'dense_audits.json').read_text())

    for state in dense:
     assert state['hardware_selection_sha256']
     assert state['weight_scale_contract_checks'] and state['hardware_binaries']
     assert any(v['exact_positive_normal_pow2'] for v in state['weight_scale_contract_checks'])
     for epoch in [r['epoch'] for r in report['rounds']]:
      phase=state['phases'][epoch]
      assert phase.get('hardware_calls',0)>0
      assert phase['hardware_scale_checks']==phase['hardware_shadow_calls']>0
      assert phase['hardware_shadow_calls']<=phase['shadow_calls']
      for shape in phase['shapes'].values():
       if shape.get('hardware_calls',0):
        assert shape['hardware_scale_checks']==shape['hardware_shadow_calls']>0
        assert shape['hardware_shadow_calls']<=shape['shadow_calls']
        assert shape['min_cosine']>=.99999
    report['finished_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    save()
except Exception as e:
    report.update(status='failed_infrastructure',error=repr(e))
    save()
    raise
