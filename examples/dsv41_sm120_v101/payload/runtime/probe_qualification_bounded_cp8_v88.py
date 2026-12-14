import argparse,datetime,gzip,hashlib,json,math,struct,time,urllib.request
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
run=a.run;out=run/'qualification';out.mkdir();fixture=json.loads((run/'fixture.json').read_text())
THRESHOLD=0.97
report=dict(status='running',threshold=THRESHOLD,cases=[],rows=[],scope='12 frozen long-input cases (two each at50K..100K), first generated-token full129280-vocabulary logits, prefix.92, two repeats against frozen current-best logits; flush and regenerate prefix each repeat. Final logits captured before sampling. Timing excluded.')
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def write(path,data):
 path.parent.mkdir(exist_ok=True,parents=True);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def save():write(out/'probe.json',report)
def post(endpoint,body):
 req=urllib.request.Request('http://127.0.0.1:8010'+endpoint,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
 with client.open(req,timeout=1200) as r:return r.read()
def control(mode,epoch,isl=None):
 write(run/'logits_control.json',dict(mode=mode,epoch=epoch,capture_isl=isl))
def generate(name,ids,expected_cache):
 raw=post('/v1/completions',dict(model='DeepSeek-V4.1-Flash',prompt=ids,max_tokens=1,temperature=0,ignore_eos=True,return_token_ids=True,logprobs=5))
 with gzip.open(out/(name+'.json.gz'),'wb') as f:f.write(raw)
 d=json.loads(raw);u=d['usage'];c=d['choices'][0]
 assert u['prompt_tokens']==len(ids) and c['prompt_token_ids']==ids and u['completion_tokens']==1
 cached=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0)
 assert expected_cache-256<=cached<=expected_cache if expected_cache else cached==0
 return dict(name=name,prompt_tokens=len(ids),cached_tokens=cached,prompt_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest(),response_sha256=hashlib.sha256(raw).hexdigest(),token_ids=c['token_ids'])
def read_vector(epoch):
 state=json.loads((run/'final_logits/rank0.json').read_text());assert state['failures']==0 and state['pp_rank']==0 and state['tp_rank']==0
 capture=state['captures'][epoch];raw=(run/'final_logits'/capture['file']).read_bytes()
 assert len(raw)==capture['bytes']==129280*4 and hashlib.sha256(raw).hexdigest()==capture['sha256']
 x=struct.unpack('<129280f',raw);assert all(math.isfinite(v) for v in x)
 return x,capture

def compare(x,y):
 dot=math.fsum(u*v for u,v in zip(x,y));xx=math.fsum(u*u for u in x);yy=math.fsum(v*v for v in y)
 c=max(-1.,min(1.,dot/math.sqrt(xx)/math.sqrt(yy)));return dict(cosine=c,passed=c>=THRESHOLD,max_abs=max(abs(u-v) for u,v in zip(x,y)),rms=(math.fsum((u-v)**2 for u,v in zip(x,y))/len(x))**.5)
save()
gold={ (x['isl'],x['case_id']):x for x in json.loads((run/'diagnostic/rdma_gold_manifest.json').read_text())['cases'] }

try:
 groups={}
 for group in fixture['long_groups']:groups.setdefault(group['isl'],group)
 for isl,group in sorted(groups.items()):
  assert group['prefix_len']==len(group['prefix_ids'])==math.floor(.92*isl)
  for case_id,case in enumerate(group['cases'][:2]):
   cap=gold[isl,case_id];raw=(run/'gold_reference'/cap['file']).read_bytes()
   assert len(raw)==cap['bytes']==517120 and hashlib.sha256(raw).hexdigest()==cap['sha256']
   reference=struct.unpack('<129280f',raw);ids=group['prefix_ids']+case['suffix_ids'];vectors=[];checks=[]
   for label in ['R1','R2']:
    epoch=f'{isl}_{case_id}_{label}';control('candidate',epoch,isl)
    (out/(epoch+'_flush.response')).write_bytes(post('/flush_cache?timeout=30',{}))
    prefix=generate(epoch+'_prefix',group['prefix_ids'],0)
    row=generate(epoch,ids,group['prefix_len']);row.update(label=label,mode='candidate',isl=isl,case_id=case_id,prefix=prefix)
    vector,capture=read_vector(epoch);row['capture']=capture;vectors.append(vector)
    check=compare(reference,vector);check['byte_exact']=capture['sha256']==cap['sha256'];checks.append(check)
    row['gold_comparison']=check;report['rows'].append(row);save();print('OFFICIAL_0522_LOGITS',epoch,json.dumps(check),flush=True)
   repeat=compare(*vectors)
   result=dict(isl=isl,case_id=case_id,reference=cap,comparisons=checks,repeat=repeat,passed=all(x['passed'] for x in checks) and repeat['passed'])
   report['cases'].append(result);save()
   if not result['passed']:report['status']='rejected_model_cosine';save();break
  if report['status']!='running':break
 if report['status']=='running':
  assert len(report['cases'])==12 and len(report['rows'])==24
  report['status']='passed_model_cosine';save()
 control('candidate','drained')
 from verify_bounded_cp8_trace_v88 import verify
 trace=verify(run,[r['name'] for r in report['rows']])
 write(out/'bounded_replay_trace.json',trace)
 captures=[json.loads((run/'final_logits'/f'rank{i}.json').read_text()) for i in range(8)]
 assert all(v['failures']==0 and v['deep_gemm_calls']>0 for v in captures)
 assert set(captures[0]['captures'])=={r['name'] for r in report['rows']}
 assert all(not v['captures'] for v in captures[1:])
 write(out/'indexer_route_audits.json',captures)
 report['decoder_replay_and_native_routes_verified']=True
 report['observer_audits_passed']=True
 report['finished_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
 save()
except Exception as e:
 report.update(status='failed_infrastructure',error=repr(e));save();raise
