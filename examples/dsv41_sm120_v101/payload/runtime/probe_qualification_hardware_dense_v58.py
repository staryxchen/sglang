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
 state=json.loads((run/'final_logits/rank4.json').read_text());assert state['failures']==0 and state['pp_rank']==1 and state['tp_rank']==0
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
 capture_audits=[json.loads((run/'final_logits'/f'rank{i}.json').read_text()) for i in range(8)]
 assert all(x['failures']==0 for x in capture_audits)
 assert all(not x['captures'] for x in capture_audits if x['rank']!=4)
 assert set(capture_audits[4]['captures'])=={x['name'] for x in report['rows']}
 for state in capture_audits:
  assert state['deep_gemm_calls']>0
  routes=state['indexer_routes'];assert routes
  assert all(v['calls']>0 and v['query_rows']>0 and v['use_deep_gemm_prefill']==True for v in routes.values())
  if state['pp_rank']==0:assert 'FullTopKIndexer.topk_prefill' in routes
  else:assert 'DenseBlocksBackend.publish_prefill' in routes and 'DenseBlocksBackend.consume_prefill' in routes
 write(out/'indexer_route_audits.json',capture_audits)
 report['verified_indexer']='deep_gemm'
 geometry=[json.loads((run/'geometry_audit'/f'rank{i}.json').read_text()) for i in range(8)]
 attention=[json.loads((run/'historical_attention'/f'rank{i}.json').read_text()) for i in range(8)]
 for i,(g,t) in enumerate(zip(geometry,attention)):
  assert g['rank']==t['rank']==i and g['failures']==t['failures']==0
  assert t['compiler_runtime']['sglang']=='0.5.22' and t['compiler_runtime']['triton']=='3.7.1'
  assert t['compiler_runtime']['ptxas_sha256']=='daba837a68265cae38c832d13399b61dab811891de9b8914defddef143b849f2'
  for row in report['rows']:
   gp=g['phases'][row['name']];ap=t['phases'][row['name']]
   assert gp['geometry']=='both' and gp['legacy_combine_calls']>0
   assert gp['reduce_scatter_calls']==gp['candidate_ffn_calls'] and gp['reduce_scatter_calls']>0
   assert ap['candidate_calls']>0
   classes=ap['cache_classes'];assert classes['hot']['candidate_calls']==ap['candidate_calls']
   assert classes['cold']['best_pv_calls']>0 and classes['cold']['candidate_calls']==0
   assert ap['cold_full_decode_calls']==ap['full_decode_calls']>0
   assert all(v['candidate_calls']==0 for k,v in classes.items() if k!='hot')
  assert t['head_tile_configuration']==dict(HM=32,TN=32,num_warps=8,num_stages=1)
  for row in report['rows']:
   hp=t['phases'][row['name']]
   assert hp['head_tile_calls']+hp.get('flashinfer_calls',0)==hp['candidate_calls']
   assert hp['head_tile_calls']==hp['head_tile_checks']['calls']>0
   expected_fi=row['isl']==102400
   assert (hp.get('flashinfer_calls',0)>0)==expected_fi
   if expected_fi:
    assert hp['flashinfer_calls']==hp['flashinfer_page_conversion_calls']==hp['flashinfer_checks']['calls']
    assert hp['flashinfer_checks']['min_cosine']>=.97 and hp['flashinfer_cache_classes']=={'hot':hp['flashinfer_calls']}
   assert hp['head_tile_checks']['min_cosine']>=.99999
  assert t['metadata_build_calls']>0 and t['metadata_preserved_calls']>0

 write(out/'geometry_audits.json',geometry);write(out/'attention_audits.json',attention)
 report['full_history_and_actual_routes_verified']=True
 order=[json.loads((run/'index_order_audit'/f'rank{i}.json').read_text()) for i in range(8)]
 for i,state in enumerate(order):
  assert state['rank']==i and state['failures']==0
  for row in report['rows']:
   phase=state['phases'][row['name']]
   assert phase['rows']>0 and phase['write_page_indices' if i<4 else 'write_selection']>0
 write(out/'index_order_audits.json',order)
 report['historical_index_order_routes_verified']=True
 quantwire=[json.loads((run/'quantwire_audit'/f'rank{i}.json').read_text()) for i in range(8)]
 for i,state in enumerate(quantwire):
  assert state['rank']==i and state['failures']==0
  assert state['payload_checks'] and all(x['passed'] and all(x['checks'].values()) for x in state['payload_checks'])
  assert all(x['bytes_per_token'] in (5328,5352) for x in state['payload_checks'])
  assert state['operator_checks'] and all(x['cosine']>=.99999 for x in state['operator_checks'])
  layers=set(range(0,20) if i<4 else range(20,40))
  for row in report['rows']:
   phase=state['phases'][row['name']]
   assert phase['quantized_calls']==phase['candidate_calls']>0
   assert layers.issubset({int(k) for k,v in phase['layers'].items() if v['candidate_calls']>0})
   assert 0<phase['local_payload_bytes']<phase['original_local_bf16_bytes']*.53
 write(out/'quantwire_audits.json',quantwire)
 report['quantized_moe_gather_operands_and_operator_outputs_verified']=True
 dense=[json.loads((run/'dense_audit'/f'rank{i}.json').read_text()) for i in range(8)]
 for i,state in enumerate(dense):
  assert state['rank']==i and state['failures']==0
  assert state['source_sha256']=='5acaab0445462335a9ef3673f15d5221aae7e6065d56b7ecdd38f882f92ca904'
  for row in report['rows']:
   phase=state['phases'][row['name']]
   assert phase['changed']>0 and phase['shadow_calls']>0 and phase['bytes_checked']>0 and phase['failures']==0
   assert all(v['min_cosine']>=.99999 for v in phase['shapes'].values() if v['shadow_calls'])
 write(out/'dense_audits.json',dense)
 report['dense_geometry_same_input_cosine_verified']=True
 epilogues=[json.loads((run/'epilogue_audit'/f'rank{i}.json').read_text()) for i in range(8)]
 for i,state in enumerate(epilogues):
     assert state['rank']==i and state['failures']==0
     for epoch in [r['name'] for r in report['rows']]:
         phase=state['phases'][epoch]
         assert phase['changed']==phase['shadow_calls']>0 and phase['all_bytes_equal']
 write(out/'epilogue_audits.json',epilogues)

 for state in dense:
  assert state['hardware_selection_sha256']
  assert state['weight_scale_contract_checks'] and state['hardware_binaries']
  assert any(v['exact_positive_normal_pow2'] for v in state['weight_scale_contract_checks'])
  for epoch in [r['name'] for r in report['rows']]:
   phase=state['phases'][epoch]
   assert phase.get('hardware_calls',0)>0
   assert phase['hardware_scale_checks']==phase['hardware_shadow_calls']>0
   assert phase['hardware_shadow_calls']<=phase['shadow_calls']
   for shape in phase['shapes'].values():
    if shape.get('hardware_calls',0):
     assert shape['hardware_scale_checks']==shape['hardware_shadow_calls']>0
     assert shape['hardware_shadow_calls']<=shape['shadow_calls']
     assert shape['min_cosine']>=.99999
 report['observer_audits_passed']=True
 report['finished_at_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
 save()

except Exception as e:
 report.update(status='failed_infrastructure',error=repr(e));save();raise
