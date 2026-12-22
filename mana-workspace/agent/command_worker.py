"""Private command launcher; waits for ownership setup before executing trusted argv."""
import json
import os
import subprocess
import sys


def main():
    body = json.loads(sys.stdin.buffer.readline())
    env = os.environ.copy()
    env.update(PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
    proc = subprocess.Popen(body['argv'], cwd=body['cwd'], stdin=subprocess.DEVNULL,
                            env=env, shell=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return proc.wait()


if __name__ == '__main__':
    raise SystemExit(main())
