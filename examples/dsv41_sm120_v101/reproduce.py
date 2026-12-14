#!/usr/bin/env python3
"""Portable launcher and unchanged benchmark workload for DS V4.1 Flash V101."""
import argparse
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.request

PACKAGE = Path(__file__).resolve().parent
MODEL_NAME = 'DeepSeek-V4.1-Flash'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_package():
    for line in (PACKAGE / 'FILES.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        path = PACKAGE / name
        if not path.is_file() or sha(path) != digest:
            raise RuntimeError('Package integrity check failed: ' + name)


def request(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request('http://127.0.0.1:8010' + path, data=body,
                                 headers={'Content-Type': 'application/json'})
    with OPENER.open(req, timeout=1200) as response:
        return response.read()


def inspect_image(image):
    item = json.loads(subprocess.check_output(['docker', 'image', 'inspect', image]))[0]
    labels = item['Config'].get('Labels') or {}
    if (labels.get('com.dsv41.release') != 'V101'
            or labels.get('com.dsv41.source_base') != 'baa9befa381511cd4d56f83980951e5a45fffc6d'):
        raise RuntimeError('Expected the documented V101 standalone source build')
    subprocess.run(['docker', 'run', '--rm', '--runtime', 'runc', '--network', 'none',
                    '-e', 'CUDA_VISIBLE_DEVICES=', '--entrypoint', 'python3', image,
                    '/opt/dsv41-v101/verify_sources.py', '--installed'], check=True)
    return item['Id']


def check_image(image):
    inspect_image(image)
    code = """import hashlib,importlib.metadata,json
from pathlib import Path
import triton
from triton.backends.nvidia.compiler import get_ptxas
root=Path('/opt/dsv41-v101')
runtime=json.loads((root/'runtime_manifest.json').read_text())
assert all(hashlib.sha256((root/'runtime'/n).read_bytes()).hexdigest()==h for n,h in runtime.items())
expected=json.loads((root/'image_source_expected.json').read_text())
sg=Path('/sgl-workspace/sglang')
assert all(hashlib.sha256((sg/n).read_bytes()).hexdigest()==h for n,h in expected.items())
assert importlib.metadata.version('sglang')=='0.5.22'
assert triton.__version__=='3.7.1'
assert hashlib.sha256(Path(get_ptxas(120).path).read_bytes()).hexdigest()=='daba837a68265cae38c832d13399b61dab811891de9b8914defddef143b849f2'
overlays=OVERLAY_EXPECTED
assert all(hashlib.sha256(Path(n).read_bytes()).hexdigest()==h for n,h in overlays.items())
print(json.dumps(dict(status='passed',release='V101',runtime_files=len(runtime),installed_overlay_files=len(overlays),sglang='0.5.22',triton=triton.__version__)))
"""
    code = code.replace('OVERLAY_EXPECTED', repr(json.loads((PACKAGE / 'payload/installed_overlay_manifest.json').read_text())))
    cmd = ['docker', 'run', '--rm', '--runtime', 'runc', '--network', 'none',
           '-e', 'CUDA_VISIBLE_DEVICES=', '-e', 'TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas',
           '-e', 'PYTHONPATH=/opt/dsv41-triton371:/sgl-workspace/sglang/python',
           '--entrypoint', 'python3', image, '-c', code]
    subprocess.run(cmd, check=True)


def model_mount(path, validate):
    path = path.expanduser().resolve()
    if path.parent.name == 'snapshots' and (path.parent.parent / 'blobs').is_dir():
        source, target = path.parent.parent, '/models/hf_repo'
        inside = target + '/snapshots/' + path.name
    else:
        source, target, inside = path, '/models/DeepSeek-V4.1-Flash', '/models/DeepSeek-V4.1-Flash'
    if validate:
        expected = json.loads((PACKAGE / 'MODEL.json').read_text())
        for name, digest in expected['files_sha256'].items():
            if sha(path / name) != digest:
                raise RuntimeError('Checkpoint metadata does not match: ' + name)
        index = json.loads((path / 'model.safetensors.index.json').read_text())
        for name in sorted(set(index['weight_map'].values())):
            file = path / name
            if not file.is_file():
                raise RuntimeError('Missing checkpoint shard: ' + name)
            if not file.resolve().is_relative_to(source):
                raise RuntimeError('Checkpoint symlink escapes the mounted directory; use its complete HF snapshots/blobs repository: ' + name)
    return source, target, inside


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--run-id')
    parser.add_argument('--mode', choices=['benchmark', 'serve'], default='benchmark')
    parser.add_argument('--image', default='dsv41-flash-sm120:v101-standalone-20261027')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--check-image', action='store_true')
    args = parser.parse_args()
    verify_package()
    if args.check_image:
        check_image(args.image)
        return
    if not all([args.model_path, args.scratch, args.run_id]):
        parser.error('--model-path, --scratch and --run-id are required')
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}', args.run_id):
        parser.error('--run-id must contain 1–64 letters, digits, dots, underscores or hyphens')
    run = args.scratch.expanduser().resolve() / args.run_id
    if run.exists():
        raise RuntimeError('Choose a new --run-id; refusing to overwrite: ' + str(run))
    source, target, inside = model_mount(args.model_path, not args.dry_run)
    name = 'dsv41_v101_' + args.run_id
    config = json.loads((PACKAGE / 'payload/original_configuration.json').read_text())
    command = list(config['cmd'])
    command[command.index('--model-path') + 1] = inside
    env = config['environment']
    docker = ['docker', 'run', '-d', '--name', name, '--label', 'com.dsv41.release=V101',
              '--init', '--gpus', 'all', '--network', 'host', '--ipc', 'host',
              '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864', '--cap-add', 'SYS_NICE',
              '--security-opt', 'seccomp=unconfined', '--device', '/dev/infiniband',
              '-v', str(source) + ':' + target + ':ro', '-v', str(run) + ':/results']
    for key, value in env.items():
        docker += ['-e', key + '=' + value]
    docker += ['--entrypoint', 'python3', args.image] + command
    if args.dry_run:
        print(json.dumps(dict(release='V101',mode=args.mode,container=name,run_directory=str(run),docker_argv=docker),ensure_ascii=False,indent=2))
        return
    image_id = inspect_image(args.image)
    devices = subprocess.check_output(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], text=True).strip().splitlines()
    if len(devices) != 8:
        raise RuntimeError('This reproduction requires an exclusive eight-GPU node')
    if subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip():
        raise RuntimeError('GPU compute processes are active; choose an idle exclusive node')
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 8010))
    run.mkdir(parents=True)
    shutil.copytree(PACKAGE / 'payload/runtime', run / 'diagnostic')
    shutil.copy2(PACKAGE / 'payload/fixture.json', run / 'fixture.json')
    save(run / 'logits_control.json', dict(mode='candidate',epoch='startup',capture_isl=None))
    save(run / 'configuration.json', dict(release='V101',image_id=image_id,environment=env,cmd=command))
    (run / 'container_name.txt').write_text(name + '\n')
    launched, keep = False, False

    def execute(script, extra, log_name):
        with (run / log_name).open('w') as log:
            subprocess.run(['docker','exec',name,'python3','/results/diagnostic/' + script] + extra,
                           stdout=log,stderr=subprocess.STDOUT,check=True)

    try:
        container = subprocess.check_output(docker, text=True).strip()
        launched = True
        print('Started V101 container:', name, flush=True)
        save(run / 'container.json', dict(name=name,id=container,image_id=image_id))
        deadline = time.monotonic() + 2400
        next_update = time.monotonic() + 60
        while True:
            if subprocess.check_output(['docker','inspect',name,'--format','{{.State.Running}}'],text=True).strip() != 'true':
                raise RuntimeError('Server exited during startup; inspect server.log')
            try:
                request('/health')
                break
            except Exception:
                if time.monotonic() > deadline:
                    raise RuntimeError('Server readiness timeout')
                if time.monotonic() > next_update:
                    print('Waiting for model loading and V101 initialization...',flush=True)
                    next_update = time.monotonic() + 60
                time.sleep(5)
        info = json.loads(request('/server_info'))
        expected = dict(tp_size=8,pp_size=1,attn_cp_size=8,ep_size=8,enable_decoder_swa_bounded_replay=True,
                        chunked_prefill_size=32768,max_total_tokens=131072,max_running_requests=16)
        assert {key: info[key] for key in expected} == expected
        save(run / 'server_info.json', info)
        print('Running startup/cache and actual-route checks...',flush=True)
        execute('verify_smoke_0522_cp8_v26.py',['--output','/results/smoke.json'],'smoke.log')
        execute('probe_functional_bounded_cp8_megamoe_v99.py',['--run','/results'],'functional.log')
        save(run / 'logits_control.json', dict(mode='candidate',epoch='timing',capture_isl=None))
        if args.mode == 'serve':
            keep = True
            save(run / 'summary.json',dict(status='serving',release='V101',container=name,whole_model_task_accuracy_evaluated=False))
            print('V101 is ready at http://127.0.0.1:8010 ; results:',run,flush=True)
            return
        print('Measuring 30 sequential TTFT requests...',flush=True)
        (run / 'flush_before_ttft.txt').write_bytes(request('/flush_cache?timeout=30',{}))
        execute('benchmark_single_ttft.py',['--lengths-k','50','60','70','80','90','100','--prefix-ratio','.92',
                '--repeats','5','--seed','20260924','--target-ttft','1','--output','/results/single_ttft.json'],'single_ttft.log')
        print('Measuring one six-length throughput round (360 requests)...',flush=True)
        (run / 'benchmark').mkdir()
        (run / 'flush_before_throughput.txt').write_bytes(request('/flush_cache?timeout=30',{}))
        execute('prefill_throughput.py',['--base-url','http://127.0.0.1:8010','--model',MODEL_NAME,
                '--input-lengths-k','50','60','70','80','90','100','--prefix-ratios','.92','--chunk-size-k','64',
                '--dp-size','1','--prefix-cache','--no-plot','--seed','20260924','--save-path','/results/benchmark'],'benchmark.log')
        spec = importlib.util.spec_from_file_location('v101_validator',run / 'diagnostic/validate_benchmark_result.py')
        validator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(validator)
        files = [next((run/'benchmark').glob('*_prefill_throughput_results.json')),
                 next((run/'benchmark').glob('*_request_audit.json')), run/'single_ttft.json']
        assessment = validator.assess(*[json.loads(path.read_text()) for path in files])
        save(run / 'measurement_audit.json',assessment)
        assert assessment['valid_measurements'], assessment
        execute('probe_functional_bounded_cp8_megamoe_v99.py',['--run','/results','--epoch','post_benchmark_51200',
                '--output','functional_post'],'functional_post.log')
        save(run / 'summary.json',dict(status='complete',release='V101',rows=assessment['rows'],
             functional_checks_passed=True,measurement_checks_passed=True,whole_model_task_accuracy_evaluated=False,
             finished_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        print(json.dumps(dict(status='complete',results=str(run),rows=assessment['rows']),ensure_ascii=False,indent=2),flush=True)
    except BaseException as error:
        save(run / 'failure.json',dict(error=repr(error),release='V101'))
        raise
    finally:
        if launched:
            with (run / 'server.log').open('w') as log:
                subprocess.run(['docker','logs',name],stdout=log,stderr=subprocess.STDOUT)
            if not keep:
                subprocess.run(['docker','stop','-t','30',name],stdout=subprocess.DEVNULL,check=False)


if __name__ == '__main__':
    main()
