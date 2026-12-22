"""Persistent CPU auxiliary worker; killed with its owning Agent task."""
import contextlib
import json
import os
from pathlib import Path
import sys

def main():
    config=json.loads(sys.stdin.buffer.readline());ocr=None;vision=None;indexes={}
    os.environ['CUDA_VISIBLE_DEVICES']=''
    if os.name!='nt':
        import resource
        resource.setrlimit(resource.RLIMIT_AS,(8*1024**3,8*1024**3))
    # Native imports and model logs must not corrupt the RPC pipe.
    stream=sys.stdout
    from .perception import OCR,Vision
    from .semantic import SemanticIndex
    def get_ocr():
        nonlocal ocr
        if ocr is None:ocr=OCR(config['ocr']['threads'])
        return ocr
    for line in sys.stdin.buffer:
        try:
            request=json.loads(line);method=request['method'];args=request.get('params',{})
            with contextlib.redirect_stdout(sys.stderr):
                if method=='ocr':result=get_ocr().read(**args)
                elif method=='vision':
                    if vision is None:vision=Vision(config['vision']['model_path'],config['vision']['threads'])
                    result=vision.describe(**args)
                elif method=='semantic':
                    cache=args.pop('cache')
                    if cache not in indexes:indexes[cache]=SemanticIndex(config['semantic']['model_path'],config['semantic']['threads'],cache)
                    result=indexes[cache].search(**args,ocr=get_ocr() if config.get('ocr') else None)
                else:raise ValueError('unknown perception method')
            response=dict(jsonrpc='2.0',id=request['id'],result=result)
        except Exception as exc:response=dict(jsonrpc='2.0',id=request.get('id'),error=dict(code=-32000,message=str(exc)[:1000]))
        stream.write(json.dumps(response,ensure_ascii=False)+'\n');stream.flush()
if __name__=='__main__':main()
