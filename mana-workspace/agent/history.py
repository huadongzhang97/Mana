"""Inspect and reverse recorded file-tool changes without overwriting later edits."""
import json
from pathlib import Path
from .tools import WorkspaceTools,sha
from .storage import write_json


def change_receipts(directory):
    directory=Path(directory)
    return list((directory/'changes').glob('*/receipt.json'))+list((directory/'subagents').glob('*/changes/*/receipt.json'))

def rollback(directory):
    directory=Path(directory).resolve(strict=True)
    config=json.loads((directory/'resolved.json').read_text(encoding='utf-8'))
    tools=WorkspaceTools(config['workspace'],directory,protected=config.get('protected',[]))
    receipts=[]
    for path in change_receipts(directory):
        value=json.loads(path.read_text(encoding='utf-8'))
        if value.get('status')=='applied':receipts.append((path,value))
    # Directory mtime establishes actual mutation order, independent of UUID names.
    receipts.sort(key=lambda pair:pair[0].stat().st_mtime_ns,reverse=True)
    expected={};operations=[]
    for path,r in receipts:
        target=tools.path(r['path'])
        before=(path.parent/'before').read_bytes() if (path.parent/'before').exists() else None
        if (sha(before) if before is not None else None)!=r['before_sha256']:
            raise ValueError('backup hash mismatch')
        current=expected.get(str(target),'unread')
        if current=='unread':current=target.read_bytes() if target.exists() else None
        if (sha(current) if current is not None else None)!=r['after_sha256']:
            raise ValueError('file changed since agent edit; rollback refused: '+r['path'])
        expected[str(target)]=before
        operations.append((path,r,target,before))
    for path,r,target,before in operations:
        current=target.read_bytes() if target.exists() else None
        if (sha(current) if current is not None else None)!=r['after_sha256']:
            raise ValueError('file changed during rollback: '+r['path'])
        if before is None:target.unlink()
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(before)
        r['status']='rolled_back';write_json(path,r)
    return dict(restored=len(operations),paths=sorted(expected))
