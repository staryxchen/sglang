"""Recompute six-point performance acceptance from raw measurements.

Does not replace model identity/residency/quality inspection. All three inputs
must come from the same unchanged running service and experiment configuration.
"""
import argparse, json, math
from pathlib import Path

LENGTHS = [k*1024 for k in (50,60,70,80,90,100)]
RATIO = .92

def assess(batch, audit, single, page_size=256):
    errors=[]
    def check(ok, message):
        if not ok: errors.append(message)
    def finite(x):
        return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
    def cache_ok(usage, prefix):
        cached=(usage.get('prompt_tokens_details') or {}).get('cached_tokens')
        return type(cached) is int and prefix-page_size <= cached <= prefix
    meta=batch.get('metadata',{})
    smeta=single.get('metadata',{})
    dp=meta.get('dp_size')
    check(type(dp) is int and dp>=1, 'Invalid throughput DP size')
    check(meta.get('input_lengths')==LENGTHS, 'Throughput input lengths incomplete or different')
    check(meta.get('prefix_ratios')==[RATIO], 'Throughput prefix ratio mismatch')
    check(meta.get('chunk_size_k')==64, 'Customer request-pressure budget must be 64 Ki tokens')
    check(meta.get('per_case_warmup') is True, 'Missing per-case warmup metadata')
    check(meta.get('stream_success_validation') is True, 'Missing stream validation metadata')
    check(meta.get('model')=='DeepSeek-V4.1-Flash' and smeta.get('model')==meta.get('model'), 'Model name mismatch')
    check(smeta.get('prefix_ratio')==RATIO, 'Single TTFT prefix ratio mismatch')
    check(smeta.get('page_size')==page_size, 'Single TTFT cache page mismatch')
    check(single.get('status')=='complete' and single.get('sequential') is True, 'Single TTFT run incomplete or not sequential')
    repeats=smeta.get('repeats',0)
    check(type(repeats) is int and repeats>=5, 'Need at least five serial TTFT trials per point')
    block=batch.get('concurrency',{}).get(str(RATIO),{})
    lengths=block.get('prompt_len_list',[])
    tps=block.get('throughput_list',[])
    stats=block.get('ttft_stats_list',[])
    check(lengths==LENGTHS and len(tps)==6 and len(stats)==6, 'Missing/duplicate throughput cases or batch timing')
    cases=single.get('cases',[])
    check([c.get('isl') for c in cases]==LENGTHS, 'Missing/duplicate single TTFT cases')
    rows=[]
    for i, length in enumerate(LENGTHS):
        before=len(errors)
        prefix=int(length*RATIO);suffix=length-prefix
        request_count=math.ceil(65536/(length*(1-RATIO)))*5*(dp if type(dp) is int else 0)
        samples=[s for s in audit if s.get('prompt_len')==length]
        check(len(samples)==request_count, f'{length}: throughput request count mismatch')
        for j,s in enumerate(samples):
            u=s.get('usage',{})
            valid=(u.get('prompt_tokens')==length and u.get('completion_tokens')==1
                   and s.get('output_len')==1 and s.get('sse_done') is True
                   and len(s.get('generated_token_ids',[]))==1 and cache_ok(u,prefix))
            check(valid,f'{length}: throughput request {j} lacks valid output/cache evidence')
        throughput=None
        if i<len(tps) and i<len(stats):
            st=stats[i];duration=st.get('wall_time_s')
            check(finite(duration) and duration>0,f'{length}: invalid batch duration')
            check(st.get('num_requests')==request_count and st.get('suffix_tokens_per_request')==suffix,
                  f'{length}: batch accounting mismatch')
            if finite(duration) and duration>0:
                throughput=suffix*request_count/duration
                check(finite(tps[i]) and math.isclose(throughput,tps[i],rel_tol=1e-9),f'{length}: reported throughput does not recompute')
        trials=cases[i].get('trials',[]) if i<len(cases) else []
        check(len(trials)==repeats and len(trials)>=5,f'{length}: missing serial trials')
        latencies=[]
        for j,t in enumerate(trials):
            u=t.get('usage',{});latency=t.get('ttft_s')
            check(u.get('prompt_tokens')==length and u.get('completion_tokens')==1 and cache_ok(u,prefix),
                  f'{length}: TTFT trial {j} lacks valid token counts/cache')
            events=t.get('events',[])
            output_ids=[token for e in events for c in e.get('event',{}).get('choices',[]) for token in (c.get('token_ids') or [])]
            check(len(output_ids)==1,f'{length}: TTFT trial {j} lacks exactly one output token')
            check(finite(latency) and latency>0,f'{length}: invalid TTFT value')
            if finite(latency) and latency>0:latencies.append(latency)
        worst=max(latencies) if latencies else None
        rows.append({'isl':length,'suffix_tokens':suffix,'requests':request_count,
                     'throughput_tokens_s':throughput,'single_ttft_max_s':worst,
                     'measurement_checks_passed':len(errors)==before,
                     'throughput_target_met':throughput is not None and throughput>=24000,
                     'single_ttft_target_met':worst is not None and worst<3})
    valid=not errors
    return {'valid_measurements':valid,'performance_targets_met':valid and all(
        r['throughput_target_met'] and r['single_ttft_target_met'] for r in rows),
        'rows':rows,'errors':errors,
        'remaining_manual_checks':'same unchanged model/configuration, true weight residency, full-model correctness, and repeatability'}

def main():
    p=argparse.ArgumentParser()
    for name in ['throughput','audit','single','output']:
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    result=assess(*(json.loads(getattr(a,n).read_text()) for n in ['throughput','audit','single']))
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
    if not result['valid_measurements']:raise SystemExit(2)
    if not result['performance_targets_met']:raise SystemExit(1)

if __name__=='__main__':main()
