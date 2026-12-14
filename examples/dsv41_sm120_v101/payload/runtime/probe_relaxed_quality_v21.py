"""Sequential objective-answer diagnostics with saved raw responses and cache audits."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import time
import urllib.request
from objective_quality_fixture_v2 import VERSION,digest,verify_gold

p=argparse.ArgumentParser();p.add_argument('--fixture',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--base-url',default='http://127.0.0.1:8010');p.add_argument('--pilot',action='store_true')
a=p.parse_args();fixture=json.loads(a.fixture.read_text());assert fixture['fixture_version']==VERSION
verify_gold(fixture)
assert not a.pilot
a.output_dir.mkdir(exist_ok=False);(a.output_dir/'responses').mkdir()
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
state=dict(status='running',fixture_sha256=hashlib.sha256(a.fixture.read_bytes()).hexdigest(),fixture_version=VERSION,
           rows=[],warmups=[],phases=[],pilot=a.pilot,scope='Two repeats of20 preselected tasks: eight short arithmetic/code/rules/word problems, twelve long multi-record-sum/suffix-revision cases covering50K..100K with92%prefix. Limited regression check, not general task quality certification.')
def save():
    path=a.output_dir/'quality.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n');temp.replace(path)
def post(endpoint,body):
    req=urllib.request.Request(a.base_url+endpoint,data=json.dumps(body,separators=(',',':')).encode(),headers={'Content-Type':'application/json'})
    with client.open(req,timeout=1200) as response:return response.read()
def generate(ids,count,name):
    start=time.monotonic()
    raw=post('/v1/completions',dict(model='DeepSeek-V4.1-Flash',prompt=ids,max_tokens=count,temperature=0,ignore_eos=False,
                                 stream=False,return_token_ids=True,logprobs=5))
    elapsed=time.monotonic()-start
    response=json.loads(raw);usage=response['usage'];choice=response['choices'][0]
    assert usage['prompt_tokens']==len(ids) and 0<usage['completion_tokens']<=count
    assert len(choice['token_ids'])==len(choice['logprobs']['token_logprobs'])==usage['completion_tokens']
    assert all(math.isfinite(v) for v in choice['logprobs']['token_logprobs'])
    if choice.get('prompt_token_ids') is not None:assert choice['prompt_token_ids']==ids
    path=a.output_dir/'responses'/f'{name}.json.gz'
    with gzip.open(path,'wb',compresslevel=3) as f:f.write(raw)
    return response,dict(response_file=str(path.relative_to(a.output_dir)),raw_response_sha256=hashlib.sha256(raw).hexdigest(),elapsed_s=elapsed)
def grade(case,text,finish_reason):
    if finish_reason=='length':return dict(answer_status='truncated',parsed_answer=None,correct=False)
    match=re.search(r'(?:^|\n)\s*FINAL:\s*([^\n]+?)\s*$',text.strip(),flags=re.IGNORECASE)
    if match is None:return dict(answer_status='format_error',parsed_answer=None,correct=False)
    value=match.group(1).strip()
    if case['answer_type']=='integer':
        if re.fullmatch(r'[+-]?\d+',value) is None:return dict(answer_status='format_error',parsed_answer=value,correct=False)
        correct=int(value)==int(case['expected'])
    else:correct=value==case['expected']
    return dict(answer_status='correct' if correct else 'incorrect',parsed_answer=value,correct=correct)
def cached_count(usage):
    # With --enable-cache-report, UsageProcessor._details_if_cached emits
    # explicit null for zero hits and a details object for positive hits.
    assert 'prompt_tokens_details' in usage
    details=usage['prompt_tokens_details']
    count=0 if details is None else details['cached_tokens']
    assert isinstance(count,int) and count>=0
    return count
def query(case,ids,repeat,prefix,group):
    assert digest(ids)==case['prompt_sha256']
    response,receipt=generate(ids,case['max_tokens'],case['id']+f'_r{repeat}')
    choice=response['choices'][0];usage=response['usage'];cached=cached_count(usage)
    assert prefix-256<=cached<=prefix if prefix else cached==0,(case['id'],prefix,cached)
    row=dict(case_id=case['id'],kind=case['kind'],group=group,repeat=repeat,prompt_sha256=case['prompt_sha256'],
             prompt_tokens=len(ids),prefix_tokens=prefix,cached_tokens=cached,expected=case['expected'],answer_type=case['answer_type'],
             answer=choice['text'],**grade(case,choice['text'],choice['finish_reason']),token_ids=choice['token_ids'],
             selected_token_logprobs=choice['logprobs']['token_logprobs'],completion_tokens=usage['completion_tokens'],
             finish_reason=choice['finish_reason'],**receipt)
    state['rows'].append(row);save()
    print(json.dumps(dict(case_id=row['case_id'],repeat=repeat,correct=row['correct'],answer_status=row['answer_status'],parsed_answer=row['parsed_answer'],cached_tokens=cached),ensure_ascii=False),flush=True)
save()
try:
    short=[c for kind in ['arithmetic','word_problem','code_trace','rule_following'] for c in [x for x in fixture['short_cases'] if x['kind']==kind][:2]]
    if a.pilot:short=[next(c for c in short if c['kind']==kind) for kind in ['arithmetic','word_problem','code_trace','rule_following']]
    for repeat in range(1 if a.pilot else 2):
        cases=short[::1 if repeat==0 else -1]
        for case in cases:
            post('/flush_cache',{})
            query(case,case['prompt_ids'],repeat,0,'short')
    groups={}
    for group in fixture['long_groups']:groups.setdefault(group['isl'],group)
    for group in [groups[n] for n in sorted(groups)]:
        for repeat in range(1 if a.pilot else 2):
            post('/flush_cache',{})
            response,receipt=generate(group['prefix_ids'],1,group['id']+f'_prefix_r{repeat}')
            assert cached_count(response['usage'])==0
            state['warmups'].append(dict(group=group['id'],repeat=repeat,prefix_tokens=group['prefix_len'],prefix_sha256=group['prefix_sha256'],**receipt));save()
            selected=[group['cases'][2],group['cases'][5]]
            cases=selected[::1 if repeat==0 else -1]
            for case in cases:query(case,group['prefix_ids']+case['suffix_ids'],repeat,group['prefix_len'],group['id'])
            state['phases'].append(dict(group=group['id'],repeat=repeat,complete=True));save()
    assert len(state['rows'])==40 and len(state['warmups'])==12
    state.update(status='complete',correct=sum(x['correct'] for x in state['rows']),total=len(state['rows']),answer_status_counts={k:sum(r['answer_status']==k for r in state['rows']) for k in ['correct','incorrect','format_error','truncated']})
except Exception as error:
    state.update(status='failed',error=repr(error));raise
finally:save()
