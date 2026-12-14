"""Optional post-benchmark profile; measurements here are not throughput evidence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import gzip
import hashlib
import json
from pathlib import Path
import time
import urllib.request

from objective_quality_fixture_v2 import VERSION, digest, verify_gold

p = argparse.ArgumentParser()
p.add_argument('--fixture', type=Path, required=True)
p.add_argument('--output-dir', type=Path, required=True)
a = p.parse_args()
fixture = json.loads(a.fixture.read_text())
assert fixture['fixture_version'] == VERSION
verify_gold(fixture)
group = next(g for g in fixture['long_groups'] if g['isl'] == 102400)
assert len(group['cases']) == 8 and group['prefix_len'] == 94208
a.output_dir.mkdir(exist_ok=False)
state = dict(status='running', scope='Optional diagnostic after all benchmark measurements; no profiled timing counts toward performance.',
             at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             fixture_sha256=hashlib.sha256(a.fixture.read_bytes()).hexdigest(),
             group=group['id'], rows=[])

def save():
    path = a.output_dir / 'summary.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2) + '\n')
    tmp.replace(path)

def post(endpoint, body):
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request('http://127.0.0.1:8010' + endpoint,
        data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with client.open(req, timeout=240) as r:
        return r.read()

def generate(ids, name):
    started = time.monotonic()
    raw = post('/v1/completions', dict(model='DeepSeek-V4.1-Flash', prompt=ids,
        max_tokens=1, temperature=0, stream=False, return_token_ids=True))
    elapsed = time.monotonic() - started
    response = json.loads(raw)
    assert response['usage']['prompt_tokens'] == len(ids)
    assert response['usage']['completion_tokens'] == 1
    assert 'prompt_tokens_details' in response['usage']
    details = response['usage']['prompt_tokens_details']
    cached = 0 if details is None else details['cached_tokens']
    with gzip.open(a.output_dir / (name + '.json.gz'), 'wb') as f:
        f.write(raw)
    return dict(name=name, prompt_tokens=len(ids), prompt_sha256=digest(ids),
        cached_tokens=cached, profiled_elapsed_s=elapsed,
        raw_response_sha256=hashlib.sha256(raw).hexdigest())

save()
started_profile = False
try:
    post('/flush_cache', {})
    state['warmup'] = generate(group['prefix_ids'], 'prefix_warmup')
    assert state['warmup']['cached_tokens'] == 0
    save()
    state['start_response'] = post('/start_profile', dict(output_dir=str(a.output_dir / 'traces'),
        activities=['CPU', 'GPU'], with_stack=False, record_shapes=False,
        profile_id='cached100k_v25', profile_prefix='post_benchmark', merge_profiles=False)).decode()
    started_profile = True
    with ThreadPoolExecutor(max_workers=8) as pool:
        jobs = [pool.submit(generate, group['prefix_ids'] + c['suffix_ids'], c['id'])
                for c in group['cases']]
        state['rows'] = [j.result() for j in jobs]
    assert len(state['rows']) == 8
    assert all(group['prefix_len'] - 256 <= r['cached_tokens'] <= group['prefix_len']
               for r in state['rows'])
    state['status'] = 'requests_complete'
    save()
finally:
    if started_profile:
        state['stop_response'] = post('/stop_profile', {}).decode()
    # PP2 stop may acknowledge the first stage before the second finishes export.
    deadline=time.monotonic()+45
    while started_profile and time.monotonic()<deadline:
        pending=sorted((a.output_dir/'traces').glob('*.trace.json.gz'))
        try:
            assert len(pending)==8
            for path in pending:
                with gzip.open(path,'rt') as f:assert isinstance(json.load(f).get('traceEvents'),list)
            break
        except (AssertionError,EOFError,OSError,json.JSONDecodeError):time.sleep(1)
    paths = sorted((a.output_dir / 'traces').glob('*.trace.json.gz'))
    state['traces'] = [dict(file=str(t.relative_to(a.output_dir)), bytes=t.stat().st_size,
        sha256=hashlib.sha256(t.read_bytes()).hexdigest()) for t in paths]
    if state['status'] == 'requests_complete' and len(paths) == 8:
        state['status'] = 'complete'
    save()
