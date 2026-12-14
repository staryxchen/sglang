"""Functionality and actual-route check only; no cosine or task-accuracy gate."""
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
from verify_bounded_cp8_megamoe_trace_v99 import verify

p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
p.add_argument('--epoch',default='functional_51200');p.add_argument('--output',default='functional')
a=p.parse_args();out=a.run/a.output;out.mkdir(exist_ok=False)
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def post(path,body):
    req=urllib.request.Request('http://127.0.0.1:8010'+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with client.open(req,timeout=1200) as r:return r.read()
fixture=json.loads((a.run/'fixture.json').read_text())
group=next(g for g in fixture['long_groups'] if g['isl']==51200)
control=dict(mode='candidate',epoch=a.epoch,capture_isl=51200)
(a.run/'logits_control.json').write_text(json.dumps(control)+'\n')
(out/'flush.response').write_bytes(post('/flush_cache?timeout=30',{}))
requests=[]
for label,ids,cache in [('prefix',group['prefix_ids'],0),('full',group['prefix_ids']+group['cases'][0]['suffix_ids'],group['prefix_len'])]:
    raw=post('/v1/completions',dict(model='DeepSeek-V4.1-Flash',prompt=ids,max_tokens=1,temperature=0,ignore_eos=True,return_token_ids=True,logprobs=5))
    (out/(label+'.json')).write_bytes(raw);result=json.loads(raw);choice=result['choices'][0];usage=result['usage']
    assert choice['prompt_token_ids']==ids and len(choice['token_ids'])==1
    assert usage['prompt_tokens']==len(ids) and usage['completion_tokens']==1
    cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens',0)
    assert cache-256<=cached<=cache if cache else cached==0
    requests.append(dict(label=label,prompt_tokens=len(ids),cached_tokens=cached,response_sha256=hashlib.sha256(raw).hexdigest()))
trace=verify(a.run,[a.epoch]);(out/'trace.json').write_text(json.dumps(trace,indent=2)+'\n')
report=dict(status='passed_functionality_and_actual_replay_routes',requests=requests,
            cosine_evaluated=False,task_accuracy_evaluated=False,precision_acceptance_deferred_by_user=True,
            trace_rows=len(trace['rows']),scope=__doc__)
(out/'probe.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
