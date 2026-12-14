"""Owned, locked, fresh-image smoke/quality/performance run with terminal cleanup."""
import datetime
import fcntl
import hashlib
import importlib.util
import json
import shutil
import subprocess
import time
import traceback
import urllib.request
from pathlib import Path

B=Path('/raid/dsv41_upstream_20261021')
ROOT=Path('/raid/dsv41_quality24k_20260927')
OLD=B/'qk_predecoded_model_abba/B2'
RUN=B/'official_0522_fi_bf16split_decoder_replay_megamoe_cumem_cp8_v101'
NAME='dsv41_official_0522_fi_bf16split_decoder_replay_megamoe_cumem_cp8_v101'
plan=json.loads((B/'official_0522_fi_bf16split_decoder_replay_megamoe_cumem_cp8_v101_plan.json').read_text())
IMAGE=plan['image']
def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,value):
    p=RUN/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def inspect(): return json.loads(subprocess.check_output(['docker','inspect',NAME]))[0]
def gpu(): return subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
def request(path,data=None,timeout=1200):
    req=urllib.request.Request('http://127.0.0.1:8010'+path,
        data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with client.open(req,timeout=timeout) as r: return r.read()
def execute(script,args,log,timeout=3600):
    with (RUN/log).open('w') as f:
        result=subprocess.run(['docker','exec',NAME,'python3','/results/diagnostic/'+script]+args,
            stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    (RUN/(log+'.rc')).write_text(str(result.returncode)+'\n')
    assert result.returncode==0,(script,result.returncode)

with (ROOT/'model_experiment.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not RUN.exists() and not gpu().strip()
    assert subprocess.run(['docker','inspect',NAME],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode!=0
    assert all(sha(B/n)==h for n,h in plan['source_sha256'].items())
    assert all(sha(Path(plan['upstream_source'])/n)==h for n,h in plan['upstream_source_sha256'].items())
    assert (OLD/'driver.rc').read_text().strip()=='0'
    assert not json.loads(subprocess.check_output(['docker','inspect','dsv41_upstream_20261021_qk_predecoded_model_abba_B2']))[0]['State']['Running']
    RUN.mkdir();(RUN/'diagnostic').mkdir();(RUN/'gold_reference').mkdir()
    shutil.copy2(B/'official_0522_fi_bf16split_decoder_replay_megamoe_cumem_cp8_v101_plan.json',RUN/'plan.json')
    shutil.copy2(__file__,RUN/Path(__file__).name)
    for n in plan['source_sha256']: shutil.copy2(B/n,RUN/'diagnostic'/n)
    for n in ['rdma_gold_manifest.json','benchmark_single_ttft.py','prefill_throughput.py','validate_benchmark_result.py']:
        shutil.copy2(OLD/'diagnostic'/n,RUN/'diagnostic'/n)
    shutil.copy2(OLD/'fixture.json',RUN/'fixture.json')
    gold=json.loads((RUN/'diagnostic/rdma_gold_manifest.json').read_text())
    assert len(gold['cases'])==12
    for x in gold['cases']:
        p=OLD/'gold_reference'/x['file'];assert sha(p)==x['sha256'] and p.stat().st_size==x['bytes']
        shutil.copy2(p,RUN/'gold_reference'/x['file'])
    frozen={p.name:sha(p) for p in (RUN/'diagnostic').iterdir() if p.is_file()}
    write('source_manifest.json',frozen)
    write('logits_control.json',dict(mode='candidate',epoch='startup',capture_isl=None))
    summary=dict(status='preflight',at_utc=now(),base_image=plan['base_image'],version='0.5.22',
                 adopted=False,goal_met=False,performance_measured=False)
    write('summary.json',summary)
    rc=1;launched=False
    try:
        check="""import hashlib,importlib.metadata,json
from pathlib import Path
expected=EXPECTED
root=Path('/sgl-workspace/sglang')
actual={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in expected}
assert actual==expected,(actual,expected)
v=importlib.metadata.version('sglang');assert v=='0.5.22',v
import triton
import sglang.srt.models.deepseek_v4
from triton.backends.nvidia.compiler import get_ptxas
assert triton.__version__=='3.7.1'
ptxas=Path(get_ptxas(120).path);digest=hashlib.sha256(ptxas.read_bytes()).hexdigest()
assert digest=='daba837a68265cae38c832d13399b61dab811891de9b8914defddef143b849f2'
print(json.dumps(dict(version=v,source_sha256=actual,triton=triton.__version__,ptxas_sha256=digest)))
""".replace('EXPECTED',repr(plan['image_source_sha256']))
        result=subprocess.run(['docker','run','--rm','--runtime','runc','-e','CUDA_VISIBLE_DEVICES=','-v',str(RUN/'diagnostic/model_bounded_cp8_v88.py')+':/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py:ro','--network','none','-e','TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas','-e','PYTHONPATH=/opt/dsv41-triton371:/sgl-workspace/sglang/python','--entrypoint','python3',IMAGE,'-c',check],capture_output=True,text=True,timeout=120)
        (RUN/'preflight.log').write_text(result.stdout+result.stderr)
        assert result.returncode==0,result.stderr[-2000:]
        write('preflight.json',json.loads(result.stdout))
        env=dict(TRITON_PTXAS_BLACKWELL_PATH='/usr/local/cuda/bin/ptxas',SGLANG_DSV41_TORCH_PREFILL_INDEXER='0',SGLANG_DSV41_PP2_CP4='0',SGLANG_DSV41_PP1_CP8='1',SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE='1',
            SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT='per_rank',SGLANG_SM120_FLASHMLA_BACKEND='triton',
            SGLANG_FLASHINFER_MOE_FUSED_FINALIZE='0',NCCL_GIN_ENABLE='1',NCCL_CUMEM_ENABLE='1',FLASHINFER_CUDA_ARCH_LIST='12.0a',FLASHINFER_WORKSPACE_BASE='/results/flashinfer_workspace',SGLANG_OPT_USE_MULTI_STREAM_OVERLAP='0',
            NCCL_SHM_DISABLE='1',NCCL_DEBUG='INFO',NCCL_DEBUG_SUBSYS='INIT,GRAPH,NET',
            PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',PYTHONPATH='/opt/dsv41-triton371:/results/diagnostic:/sgl-workspace/sglang/python')
        hooks=[dict(name='final_logits_capture_0522',target_modules=[''],hook_factory='final_logits_capture_0522_cp8_dense_quantwire_epilogue_v39:make_hook',
                    config=dict(control='/results/logits_control.json',output='/results/final_logits'))]
        hooks.append(dict(name='historical_attention',target_modules=[''],hook_factory='cached_flashinfer_bounded_c32_v92:make_hook',config=dict(control='/results/logits_control.json',output='/results/historical_attention',selection='/results/diagnostic/tc_head_tiles_v32_selection.json',selection_sha256='11b6ea8612d85cbefee19fd1b2d68793ed4368a976dd4e2710680c5191183009',guard_exponent=20,pv_dimension_block=128,pv_num_warps=4,flashinfer_selection='/results/diagnostic/flashinfer_bounded_c32_selection_v92.json',flashinfer_manifest='/results/diagnostic/flashinfer071_native_v44_cpu_manifest.json')))
        hooks.append(dict(name='fixed_reduce_mhc',target_modules=[''],hook_factory='reduce_mhc_bounded_cp8_v88:make_hook',config=dict(control='/results/logits_control.json',output='/results/geometry_audit',source_sha256={'sglang.kernels.ops.attention.flash_mla_sm120_triton': '37e6dd6dcab87a812b20a2ea2d35ae01a32cdb2e8dd67fa0ebbf799873c1e4a7', 'sglang.srt.models.deepseek_v4_mhc': 'bf2d1eeacaf864f7df1f554bd897834b31b01a76641b0d33684517203d557734'})))
        hooks.append(dict(name='historical_index_order',target_modules=[''],hook_factory='index_order_runtime_0522_v23:make_hook',config=dict(control='/results/logits_control.json',output='/results/index_order_audit')))
        hooks.append(dict(name='cake_megamoe',target_modules=[''],hook_factory='megamoe_model_runtime_v99:make_hook',config=dict(control='/results/logits_control.json',output='/results/megamoe_audit',model_sha256='94ad7541a3a7bc9a13c8d0b4ef57ea82de71a6281166c851d028281569cac968',adapter_sha256='f7ee3c529d417398c0f924eaa54c6fae0a7c3d02d82fb46253321c53a22d8cb8')))
        hooks.append(dict(name='dense_schedule',target_modules=[''],hook_factory='dense_schedule_0522_c32_v34:make_hook',config=dict(table='/results/diagnostic/dense_choices_0522_v29.json',control='/results/logits_control.json',output='/results/dense_audit')))
        hooks.append(dict(name='attention_epilogue',target_modules=[''],hook_factory='attention_epilogue_runtime_0522_cp8_v39:make_hook',config=dict(control='/results/logits_control.json',output='/results/epilogue_audit',table='/results/diagnostic/attention_epilogue_v49_choices.json')))
        hooks.append(dict(name='bounded_replay_observer',target_modules=[''],hook_factory='bounded_cp8_megamoe_observer_v99:make_hook',config=dict(control='/results/logits_control.json',output='/results/bounded_replay_audit',model_sha256='94ad7541a3a7bc9a13c8d0b4ef57ea82de71a6281166c851d028281569cac968')))
        cmd=['-m','sglang.launch_server','--model-path','/models/DeepSeek-V4.1-Flash','--served-model-name','DeepSeek-V4.1-Flash',
            '--trust-remote-code','--host','0.0.0.0','--port','8010','--tp-size','8','--pp-size','1','--attn-cp-size','8','--ep-size','8',
            '--enable-decoder-swa-bounded-replay','--enable-prefill-cp','--cp-strategy','interleave','--moe-runner-backend','flashinfer_mxfp4','--moe-a2a-backend','none',
            '--cpu-offload-gb','0','--offload-group-size','0','--cuda-graph-backend-prefill','disabled','--cuda-graph-backend-decode','disabled',
            '--disable-overlap-schedule','--skip-server-warmup','--context-length','106496','--max-total-tokens','131072',
            '--chunked-prefill-size','32768','--max-prefill-tokens','32768','--max-running-requests','16','--mem-fraction-static','.91',
            '--enable-cache-report','--watchdog-timeout','1200','--forward-hooks',json.dumps(hooks)]
        write('configuration.json',dict(image=IMAGE,base_image=plan['base_image'],environment=env,cmd=cmd,hooks=hooks))
        args=['docker','run','-d','--name',NAME,'--init','--gpus','all','--network','host','--ipc','host',
            '--ulimit','memlock=-1','--ulimit','stack=67108864','--cap-add','SYS_NICE','--security-opt','seccomp=unconfined',
            '--device','/dev/infiniband','-v','/raid/models/DeepSeek-V4.1-Flash:/models/DeepSeek-V4.1-Flash:ro','-v',str(RUN)+':/results']
        for k,v in env.items(): args+=['-e',k+'='+v]
        args+=['-v',str(RUN/'diagnostic/model_bounded_cp8_v88.py')+':/sgl-workspace/sglang/python/sglang/srt/models/deepseek_v4.py:ro']
        source=Path(plan['upstream_source'])
        for rel,target in plan['megamoe_mounts'].items():
            args+=['-v',str(source/rel)+':'+target+':ro']
        args+=['-v',str(RUN/'diagnostic/mega_layer_staged_v95.py')+':/opt/sglang/lib/python3.12/site-packages/flashinfer/moe_ep/modes/mega_layer.py:ro']
        args+=['--entrypoint','python3',IMAGE]+cmd
        assert not gpu().strip()
        cid=subprocess.check_output(args,text=True).strip();launched=True
        write('container_inspect.json',[inspect()]);print('STARTED',cid,flush=True)
        summary['status']='loading';write('summary.json',summary)
        deadline=time.monotonic()+1800
        while True:
            assert inspect()['State']['Running'],'container exited during startup'
            try:
                request('/health',timeout=3);break
            except Exception: pass
            assert time.monotonic()<deadline,'startup readiness deadline exceeded'
            time.sleep(5)
        info=json.loads(request('/server_info',timeout=20));write('server_info.json',info)
        expected=dict(enable_decoder_swa_bounded_replay=True,enable_encoder_swa_bounded_replay=False,tp_size=8,pp_size=1,attn_cp_size=8,ep_size=8,enable_prefill_cp=True,cp_strategy='interleave',
            disable_overlap_schedule=True,chunked_prefill_size=32768,max_prefill_tokens=32768,max_total_tokens=131072,max_running_requests=16)
        assert {k:info[k] for k in expected}==expected
        write('ready.json',dict(at_utc=now(),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used','--format=csv,noheader'],text=True)))
        summary['status']='smoke';write('summary.json',summary);print('READY',flush=True)
        execute('verify_smoke_0522_cp8_v26.py',['--output','/results/smoke.json'],'smoke.log')
        assert json.loads((RUN/'smoke.json').read_text())['passed']
        summary.update(status='functional',precision_acceptance_deferred_by_user=True,quality_qualified=False)
        write('summary.json',summary)
        execute('probe_functional_bounded_cp8_megamoe_v99.py',['--run','/results'],'functional.log')
        assert json.loads((RUN/'functional/probe.json').read_text())['status']=='passed_functionality_and_actual_replay_routes'
        summary.update(status='performance',functional_routes_verified=True)
        write('summary.json',summary)
        write('logits_control.json',dict(mode='candidate',epoch='timing',capture_isl=None))
        (RUN/'flush_before_ttft.txt').write_bytes(request('/flush_cache?timeout=30',{}))
        execute('benchmark_single_ttft.py',['--lengths-k','50','60','70','80','90','100','--prefix-ratio','.92','--repeats','5','--seed','20260924','--target-ttft','1','--output','/results/single_ttft.json'],'single_ttft.log')
        (RUN/'benchmark').mkdir();(RUN/'flush_before_throughput.txt').write_bytes(request('/flush_cache?timeout=30',{}))
        execute('prefill_throughput.py',['--base-url','http://127.0.0.1:8010','--model','DeepSeek-V4.1-Flash','--input-lengths-k','50','60','70','80','90','100','--prefix-ratios','.92','--chunk-size-k','64','--dp-size','1','--prefix-cache','--no-plot','--seed','20260924','--save-path','/results/benchmark'],'benchmark.log')
        spec=importlib.util.spec_from_file_location('validator',RUN/'diagnostic/validate_benchmark_result.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        paths=[next((RUN/'benchmark').glob('*_prefill_throughput_results.json')),next((RUN/'benchmark').glob('*_request_audit.json')),RUN/'single_ttft.json']
        result=mod.assess(*[json.loads(p.read_text()) for p in paths]);write('validation.json',result)
        assert result['valid_measurements']
        summary.update(status='performance_only_complete_pending_independent_audit',performance_measured=True)
        write('summary.json',summary)
        execute('probe_functional_bounded_cp8_megamoe_v99.py',['--run','/results','--epoch','post_benchmark_51200','--output','functional_post'],'functional_post.log')
        assert json.loads((RUN/'functional_post/probe.json').read_text())['status']=='passed_functionality_and_actual_replay_routes'
        summary['post_benchmark_routes_verified']=True
        write('summary.json',summary)
        # These profiled timings never enter the throughput/TTFT result files.
        write('logits_control.json',dict(mode='candidate',epoch='post_benchmark_profile',capture_isl=None))
        try:
            execute('profile_cached_prefill_v28.py',['--fixture','/results/fixture.json','--output-dir','/results/profile'],'optional_profile.log',timeout=480)
            summary['optional_profile_status']=json.loads((RUN/'profile/summary.json').read_text())['status']
        except Exception as profile_error:
            summary['optional_profile_status']='unavailable'
            write('optional_profile_failure.json',dict(at_utc=now(),error=repr(profile_error),traceback=traceback.format_exc()))
        assert summary['optional_profile_status']=='complete'
        write('summary.json',summary)
        assert all(sha(RUN/'diagnostic'/n)==h for n,h in frozen.items())
        rc=0
    except BaseException as e:
        summary.update(status='failed_infrastructure',error=repr(e));write('failure.json',dict(at_utc=now(),error=repr(e),traceback=traceback.format_exc()))
        traceback.print_exc()
    finally:
        if launched:
            write('stop_requested.json',dict(at_utc=now(),driver_rc=rc))
            with (RUN/'server.log').open('w') as f:subprocess.run(['docker','logs',NAME],stdout=f,stderr=subprocess.STDOUT)
            stop=subprocess.run(['docker','stop','--time','30',NAME],capture_output=True,text=True,timeout=60)
            write('stopped_inspect.json',[inspect()]);summary['docker_stop_rc']=stop.returncode
        summary['finished_at_utc']=now();write('summary.json',summary)
        (RUN/'driver.rc').write_text(str(rc)+'\n')
        write('stop_receipt.json',dict(at_utc=now(),driver_rc=rc,gpu_compute_processes=gpu()))
        print('STOPPED',rc,json.dumps(summary),flush=True)
