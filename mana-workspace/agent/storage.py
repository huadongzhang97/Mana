"""Atomic state writes with bounded retry for Windows readers holding rename locks."""
import json
import os
from pathlib import Path
import time
import uuid


def write_json(path,value,exclusive=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        for attempt in range(100):
            try:
                if exclusive:os.link(temporary,path)
                else:os.replace(temporary,path)
                break
            except FileExistsError:raise
            except PermissionError:
                if attempt==99:raise
                time.sleep(.01)
    finally:
        if temporary.exists():temporary.unlink()


def read_json(path):
    # Windows can transiently deny a new reader while atomic replace is pending.
    path=Path(path)
    for attempt in range(50):
        try:return json.loads(path.read_text(encoding='utf-8'))
        except PermissionError:
            if attempt==49:raise
            time.sleep(.01)
