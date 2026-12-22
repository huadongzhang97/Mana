"""Document parsers run in an owned process with a caller-controlled deadline."""
import json
import os
import sys
from .documents import read_document,search_documents


def main():
    body=json.loads(sys.stdin.buffer.readline())
    try:
        if os.name != 'nt':
            import resource
            limit=body['memory_limit_bytes']
            resource.setrlimit(resource.RLIMIT_AS,(limit,limit))
        if body['operation']=='read':result=read_document(body['path'],body.get('start',1),body.get('count',5))
        else:result=search_documents(body['paths'],body['query'],body.get('limit',8))
        print(json.dumps(dict(ok=True,**result),ensure_ascii=False));return 0
    except Exception as exc:
        print(json.dumps(dict(ok=False,error=type(exc).__name__+': '+(str(exc) or 'document exceeded parser resources')),ensure_ascii=False));return 1


if __name__=='__main__':raise SystemExit(main())
