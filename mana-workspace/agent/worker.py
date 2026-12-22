"""Owned CLI worker; session history is independent of transient model/KV state."""
import contextlib,json,sys,traceback
from pathlib import Path
from .storage import write_json
from mana.serving.engines import with_engine
from .runtime import run_task
from .extended_tools import AgentTools
from .adapters import AgentEngine
from .control import Control


def main():
    config=json.loads(sys.stdin.buffer.readline())
    directory=Path(config['output']);control=Control(directory)
    tools=AgentTools(config,directory,control.interact);tools.check_cancel=control.check
    spec=dict(config['model'],ownership_path=str(directory/'ownership.json'))
    write_json(directory/'result.json',dict(schema_version=2,status='loading'))
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result=with_engine(spec,lambda engine:run_task(
                AgentEngine(engine,spec['family'],config.get('protocol','auto')),config,tools,directory,control=control))
        return 0 if result['status'] in ('completed','verified') else 2
    except Exception as exc:
        traceback.print_exc()
        write_json(directory/'result.json',dict(schema_version=2,status='failed',error=repr(exc)))
        return 2
if __name__=='__main__':raise SystemExit(main())
