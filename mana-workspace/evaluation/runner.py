"""Serial, timed subprocess runner. Existing experiment directories are immutable."""
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from mana.layout import PROJECT_ROOT
from mana_engine.layout import project_path as engine_path
from .protocol import load_protocol,write_json
from .provenance import environment,source_manifest,weight_manifest,system_snapshot


def cleanup(proc, owner):
    if proc.poll() is None:
        if os.name=='nt':
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],capture_output=True,timeout=20,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        else:
            import signal
            os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()
    if os.name=='nt' and owner.is_file():
        info=json.loads(owner.read_text(encoding='utf-8'))
        if type(info.get('pid')) is int and info['pid']>1 and str(info.get('start','')).isdigit():
            script="import os,sys;from pathlib import Path;p=int(sys.argv[1]);s=Path('/proc')/str(p)/'stat';v=s.read_text().split(') ',1)[1].split()[19] if s.exists() else '';os.kill(p,15) if v==sys.argv[2] else None"
            subprocess.run(['wsl.exe','-d',info['distribution'],'--','python3','-c',script,
                            str(info['pid']),str(info['start'])],capture_output=True,timeout=20,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def run(config_path,output):
    config=load_protocol(config_path)
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'resolved.json',config)
    write_json(output/'source.json',source_manifest())
    write_json(output/'weights.json',weight_manifest(config['model']))
    write_json(output/'environment.json',environment())
    command=[sys.executable,'-u','-X','utf8','-m','mana.evaluation.worker',str(output/'resolved.json'),str(output)]
    cap=config['measurement']['process_limit_gib']
    linux_cap = cap is not None and sys.platform.startswith('linux')
    if cap is not None and not linux_cap:
        command=[sys.executable,str(engine_path('scripts/limit_ram.py')),'--mib',str(cap*1024),
                 '--job-mib',str(cap*1024),'--',*command]
    state=dict(status='running',command=command,started_at=time.time(),timeout_seconds=config['measurement']['timeout_seconds'],
               telemetry_scope='host-wide GPU, not model-only; worker process memory recorded per request')
    write_json(output/'supervisor.json',state)
    proc=None
    try:
        with (output/'console.log').open('w',encoding='utf-8') as log, (output/'telemetry.jsonl').open('w',encoding='utf-8') as telemetry:
            if linux_cap:
                from mana_engine.api import LinuxBoundedProcess
                proc = LinuxBoundedProcess(command, os.environ.copy(), PROJECT_ROOT, output/'console.log',
                                           cap << 30, cap << 30, combined_output=True)
                state['limits'] = proc.query_limits()
            else:
                proc=subprocess.Popen(command,cwd=PROJECT_ROOT,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),start_new_session=os.name!='nt')
            state['pid']=proc.pid
            deadline=time.monotonic()+config['measurement']['timeout_seconds']
            while proc.poll() is None:
                if time.monotonic()>=deadline:
                    state['status']='timeout'
                    break
                snapshot=system_snapshot()
                snapshot.pop('process',None)
                telemetry.write(json.dumps(dict(time=time.time(),**snapshot))+'\n');telemetry.flush()
                try:proc.wait(timeout=min(2,max(.01,deadline-time.monotonic())))
                except subprocess.TimeoutExpired:pass
            if state['status']=='running':
                state['status']='completed' if proc.returncode==0 else 'failed'
    except KeyboardInterrupt:
        state['status']='cancelled'
    except Exception as exc:
        state.update(status='failed',error=repr(exc))
        raise
    finally:
        if proc:
            if linux_cap:
                proc.close()
            else:
                cleanup(proc,output/'ownership.json')
            state['exit_code']=proc.returncode
        state['finished_at']=time.time()
        write_json(output/'supervisor.json',state)
    from .report import render_run
    render_run(output)
    print('result: '+str(output/'report.md'),flush=True)
    return 0 if state['status']=='completed' else 2
