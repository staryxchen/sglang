#!/usr/bin/env python3
import argparse,json,subprocess
from pathlib import Path
p=argparse.ArgumentParser(description='Stop only a container started by this V101 package')
p.add_argument('run_directory',type=Path);a=p.parse_args()
name=(a.run_directory/'container_name.txt').read_text().strip()
if not name.startswith('dsv41_v101_'):raise SystemExit('Unexpected container name')
state=json.loads(subprocess.check_output(['docker','inspect',name]))[0]
if state['Config']['Labels'].get('com.dsv41.release')!='V101':raise SystemExit('Container release label mismatch')
subprocess.run(['docker','stop','-t','30',name],check=True)
