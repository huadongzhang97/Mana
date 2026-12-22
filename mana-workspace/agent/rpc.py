"""Bounded JSON-line RPC over an owned subprocess tree."""
import json
import queue
import subprocess
import threading
import time
from .processes import ProcessTree


class RPCError(ValueError):
    def __init__(self,error):
        self.error=error
        super().__init__(str(error.get('message','RPC error')))


class LineRPC:
    def __init__(self,module,payload,log,check=None,memory_limit_bytes=None):
        self.check=check or (lambda:None);self.counter=0;self.closed=False;self.writer=None
        self.log=log.open('wb');self.queue=queue.Queue(maxsize=256)
        try:self.tree=ProcessTree(module,payload,subprocess.PIPE,self.log,keep_stdin=True,memory_limit_bytes=memory_limit_bytes)
        except BaseException:self.log.close();raise
        self.reader=threading.Thread(target=self._read,daemon=True);self.reader.start()

    def _read(self):
        try:
            while True:
                line=self.tree.proc.stdout.readline(2*1024*1024+1)
                if not line:raise ValueError('tool server closed its output')
                if len(line)>2*1024*1024 or not line.endswith(b'\n'):raise ValueError('RPC message exceeds 2 MiB')
                value=json.loads(line)
                if not isinstance(value,dict) or value.get('jsonrpc')!='2.0':raise ValueError('invalid JSON-RPC message')
                self.queue.put(value,timeout=1)
        except Exception as exc:
            try:self.queue.put(exc,timeout=1)
            except queue.Full:pass

    def send(self,message,timeout=60):
        if self.closed:raise ValueError('tool server is closed')
        data=(json.dumps(message,ensure_ascii=False)+'\n').encode('utf-8')
        if len(data)>2*1024*1024:raise ValueError('RPC request exceeds 2 MiB')
        done=threading.Event();errors=[]
        def write():
            try:
                offset=0
                while offset<len(data):
                    count=self.tree.proc.stdin.write(data[offset:])
                    if not count:raise BrokenPipeError('tool input closed')
                    offset+=count
                self.tree.proc.stdin.flush()
            except Exception as exc:errors.append(exc)
            finally:done.set()
        self.writer=threading.Thread(target=write,daemon=True);self.writer.start()
        deadline=time.monotonic()+timeout
        try:
            while not done.wait(.05):
                self.check()
                if time.monotonic()>=deadline:raise TimeoutError('tool input write timed out')
            if errors:raise BrokenPipeError(str(errors[0]))
        except BaseException:
            self.close(force=True)
            raise
        finally:
            if done.is_set():self.writer.join(timeout=1)


    def notify(self,method,params=None,timeout=60):
        self.send(dict(jsonrpc='2.0',method=method,params=params or {}),timeout)

    def request(self,method,params=None,timeout=60):
        self.check();self.counter+=1;ident=self.counter
        deadline=time.monotonic()+timeout
        self.send(dict(jsonrpc='2.0',id=ident,method=method,params=params or {}),timeout)
        while True:
            self.check()
            remaining=deadline-time.monotonic()
            if remaining<=0:raise TimeoutError('tool request timed out: '+method)
            try:value=self.queue.get(timeout=min(.2,remaining))
            except queue.Empty:continue
            if isinstance(value,Exception):raise BrokenPipeError(str(value))
            if 'method' in value:
                # Sampling, elicitation and server-initiated execution are not advertised.
                if 'id' in value:
                    response=dict(jsonrpc='2.0',id=value['id'])
                    if value['method']=='ping':response['result']={}
                    else:response['error']=dict(code=-32601,message='client method not supported')
                    self.send(response,remaining)
                continue
            if value.get('id')!=ident:continue  # Late response to a timed-out discovery.
            if 'error' in value:raise RPCError(value['error'])
            if not isinstance(value.get('result'),dict):raise ValueError('RPC result must be an object')
            return value['result']

    def close(self,force=False):
        if self.closed:return
        self.closed=True
        try:
            # A stalled server may not read stdin. Kill its owned tree before
            # closing a pipe with an outstanding write, so cancellation cannot
            # block behind the pipe writer.
            if force or (self.writer and self.writer.is_alive()):
                self.tree.close()
            else:
                if not self.tree.proc.stdin.closed:self.tree.proc.stdin.close()
                try:self.tree.proc.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
        finally:
            self.tree.close()
            if self.writer:self.writer.join(timeout=2)
            self.reader.join(timeout=2)
            self.tree.proc.stdout.close();self.log.close()
