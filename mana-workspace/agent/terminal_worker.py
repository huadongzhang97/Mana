"""Owned interactive PTY; lifetime never exceeds its Agent attempt."""
import json
import os
import sys
import threading
import time
import uuid

class Terminal:
    def __init__(self,argv,cwd):
        self.lock=threading.Lock();self.buffer='';self.offset=0;self.closed=False
        if os.name=='nt':
            from winpty import PtyProcess
            # Pass argv directly: PyWinPTY quotes lists itself. Re-parsing a
            # list2cmdline string would turn Python -c code into a string literal.
            self.proc=PtyProcess.spawn(argv,cwd=cwd,dimensions=(30,120))
        else:
            import pty,subprocess
            master,slave=pty.openpty();self.fd=master
            self.proc=subprocess.Popen(argv,cwd=cwd,stdin=slave,stdout=slave,stderr=slave,start_new_session=True)
            os.close(slave)
        self.reader=threading.Thread(target=self.drain,daemon=True);self.reader.start()
    def drain(self):
        try:
            while not self.closed:
                text=self.proc.read(4096) if os.name=='nt' else os.read(self.fd,4096).decode('utf-8','replace')
                if not text:break
                with self.lock:
                    self.buffer+=text
                    if len(self.buffer)>65536:
                        extra=len(self.buffer)-65536;self.buffer=self.buffer[extra:];self.offset+=extra
        except (EOFError,OSError):pass
    def alive(self):
        return self.proc.isalive() if os.name=='nt' else self.proc.poll() is None
    def read(self,cursor=0):
        if type(cursor) is not int or cursor<0:raise ValueError('cursor must be nonnegative')
        with self.lock:
            start=max(0,cursor-self.offset);content=self.buffer[start:start+16000]
            running=self.alive()
            status=None if running else (self.proc.exitstatus if os.name=='nt' else self.proc.poll())
            return dict(output=content,cursor=self.offset+start+len(content),
                        truncated=cursor<self.offset,running=running,exit_code=status)
    def write(self,text):
        if not isinstance(text,str) or len(text)>16000:raise ValueError('terminal input too large')
        if os.name=='nt':self.proc.write(text)
        else:os.write(self.fd,text.encode('utf-8'))
    def close(self):
        self.closed=True
        if os.name=='nt':self.proc.close(force=True)
        else:
            import signal
            try:os.killpg(self.proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            self.proc.wait(timeout=5);os.close(self.fd)
        self.reader.join(timeout=2)

def main():
    json.loads(sys.stdin.buffer.readline());sessions={}
    try:
        for line in sys.stdin.buffer:
            request=json.loads(line);args=request.get('params',{});method=request['method']
            try:
                if method=='start':
                    if len(sessions)>=4:raise ValueError('At most four terminals per attempt')
                    ident=uuid.uuid4().hex
                    sessions[ident]=Terminal(args['argv'],args['cwd'])
                    result=dict(terminal_id=ident,**sessions[ident].read())
                else:
                    ident=args['terminal_id']
                    if ident not in sessions:raise ValueError('Unknown terminal in this attempt')
                    term=sessions[ident]
                    if method=='stop':term.close();del sessions[ident];result=dict(stopped=True)
                    else:
                        if method=='write':term.write(args['text'])
                        elif method!='read':raise ValueError('Unknown terminal operation')
                        result=dict(terminal_id=ident,**term.read(args.get('cursor',0)))
                response=dict(result=result)
            except Exception as exc:response=dict(error=dict(code=-32000,message=str(exc)[:1000]))
            print(json.dumps(dict(jsonrpc='2.0',id=request['id'],**response),ensure_ascii=False),flush=True)
    finally:
        for term in sessions.values():term.close()
if __name__=='__main__':main()
