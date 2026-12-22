"""Launch the configured server only after the supervisor assigns process ownership."""
import json
import os
import subprocess
import sys


def main():
    # Do not prefetch the subsequent JSON-RPC messages from the same pipe.
    body=bytearray()
    while not body.endswith(b'\n'):
        part=os.read(sys.stdin.fileno(),1)
        if not part:return 1
        body.extend(part)
        if len(body)>65536:raise ValueError('MCP launch payload too large')
    config=json.loads(body)
    names={'PATH','SystemRoot','WINDIR','TEMP','TMP','HOME','USERPROFILE','APPDATA','LOCALAPPDATA','PROGRAMFILES','PROGRAMFILES(X86)'}
    names.update(config.get('env_keys',[]))
    env={k:v for k,v in os.environ.items() if k.upper() in {n.upper() for n in names}}
    env.update(PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1')
    proc=subprocess.Popen(config['argv'],cwd=config['cwd'],stdin=sys.stdin.buffer,
        env=env,shell=False,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return proc.wait()


if __name__=='__main__':raise SystemExit(main())
