"""Windows native-process quotas, assigned before the child can allocate.

Working-set bounds do not bound system standby cache or physical-machine RAM.
"""
import ctypes as C
import json
import os
import subprocess
import time
from ctypes import wintypes as W

SZ=C.c_size_t
class Basic(C.Structure):
    _fields_=[('process_time',C.c_longlong),('job_time',C.c_longlong),('flags',W.DWORD),('ws_min',SZ),('ws_max',SZ),('active',W.DWORD),('affinity',SZ),('priority',W.DWORD),('scheduling',W.DWORD)]
class IO(C.Structure):
    _fields_=[(n,C.c_ulonglong) for n in ('read_ops','write_ops','other_ops','read_bytes','write_bytes','other_bytes')]
class Limits(C.Structure):
    _fields_=[('basic',Basic),('io',IO),('process_limit',SZ),('job_limit',SZ),('peak_process',SZ),('peak_job',SZ)]
class Startup(C.Structure):
    _fields_=[('cb',W.DWORD),('reserved',W.LPWSTR),('desktop',W.LPWSTR),('title',W.LPWSTR),*[(n,W.DWORD) for n in ('x','y','xs','ys','xc','yc','fill','flags')],('show',W.WORD),('reserved2',W.WORD),('p_reserved2',C.c_void_p),('stdin',W.HANDLE),('stdout',W.HANDLE),('stderr',W.HANDLE)]
class Proc(C.Structure):
    _fields_=[('process',W.HANDLE),('thread',W.HANDLE),('pid',W.DWORD),('tid',W.DWORD)]
class Mem(C.Structure):
    _fields_=[('cb',W.DWORD),('page_faults',W.DWORD),*[(n,SZ) for n in ('peak_ws','ws','peak_paged_pool','paged_pool','peak_nonpaged_pool','nonpaged_pool','pagefile','peak_pagefile','private')]]

k=C.WinDLL('kernel32',use_last_error=True);ps=C.WinDLL('psapi',use_last_error=True)
k.CreateJobObjectW.argtypes=[C.c_void_p,W.LPCWSTR];k.CreateJobObjectW.restype=W.HANDLE
k.SetInformationJobObject.argtypes=[W.HANDLE,C.c_int,C.c_void_p,W.DWORD]
k.QueryInformationJobObject.argtypes=[W.HANDLE,C.c_int,C.c_void_p,W.DWORD,C.c_void_p]
k.CreateProcessW.argtypes=[W.LPCWSTR,W.LPWSTR,C.c_void_p,C.c_void_p,W.BOOL,W.DWORD,C.c_void_p,W.LPCWSTR,C.POINTER(Startup),C.POINTER(Proc)]
k.AssignProcessToJobObject.argtypes=[W.HANDLE,W.HANDLE]
k.SetProcessWorkingSetSizeEx.argtypes=[W.HANDLE,SZ,SZ,W.DWORD]
k.GetProcessWorkingSetSizeEx.argtypes=[W.HANDLE,C.POINTER(SZ),C.POINTER(SZ),C.POINTER(W.DWORD)]
k.ResumeThread.argtypes=[W.HANDLE];k.ResumeThread.restype=W.DWORD
k.GetExitCodeProcess.argtypes=[W.HANDLE,C.POINTER(W.DWORD)]
k.TerminateJobObject.argtypes=[W.HANDLE,W.UINT]
k.TerminateProcess.argtypes=[W.HANDLE,W.UINT]
k.WaitForSingleObject.argtypes=[W.HANDLE,W.DWORD];k.WaitForSingleObject.restype=W.DWORD
k.CloseHandle.argtypes=[W.HANDLE]
k.GetProcessIoCounters.argtypes=[W.HANDLE,C.POINTER(IO)]
ps.GetProcessMemoryInfo.argtypes=[W.HANDLE,C.c_void_p,W.DWORD]

def checked(ok):
    if not ok:raise C.WinError(C.get_last_error())
    return ok

class BoundedNativeProcess:
    """One native inference process, attached suspended, without an in-job Python worker."""
    def __init__(self,command,env,cwd,stderr_path,commit_bytes,ws_bytes=None):
        import msvcrt
        if type(commit_bytes) is not int or commit_bytes<=0 or (ws_bytes is not None and (type(ws_bytes) is not int or ws_bytes<204800)):raise ValueError('invalid native process quota')
        self.closed=False;self.returncode=None;self.args=list(command)
        self.info=Proc();self.job=None;self.stdin=self.stdout=None
        self.stderr=open(stderr_path,'wb');self.job=checked(k.CreateJobObjectW(None,None))
        self.limit=Limits();self.limit.basic.flags=0x100|0x200|0x2000|0x8
        self.limit.basic.active=1;self.limit.process_limit=self.limit.job_limit=commit_bytes
        # JOB_OBJECT_LIMIT_WORKINGSET requires a privilege absent from the current
        # standard-user token. One native process is allowed in this job, so use
        # its explicit HARDWS_MAX_ENABLE quota and verify the setting throughout.
        checked(k.SetInformationJobObject(self.job,9,C.byref(self.limit),C.sizeof(self.limit)))
        ir,iw=os.pipe();orr,ow=os.pipe()
        for fd in (ir,ow,self.stderr.fileno()):os.set_handle_inheritable(msvcrt.get_osfhandle(fd),True)
        si=Startup();si.cb=C.sizeof(si);si.flags=0x100|1;si.show=0
        si.stdin=msvcrt.get_osfhandle(ir);si.stdout=msvcrt.get_osfhandle(ow);si.stderr=msvcrt.get_osfhandle(self.stderr.fileno())
        block=C.create_unicode_buffer('\0'.join(f'{key}={value}' for key,value in sorted(env.items(),key=lambda x:x[0].lower()))+'\0')
        try:
            checked(k.CreateProcessW(None,C.create_unicode_buffer(subprocess.list2cmdline(command)),None,None,True,4|0x400|0x08000000,block,str(cwd),C.byref(si),C.byref(self.info)))
            checked(k.AssignProcessToJobObject(self.job,self.info.process))
            if ws_bytes:checked(k.SetProcessWorkingSetSizeEx(self.info.process,204800,ws_bytes,0x2|0x4))
            self.initial=self.snapshot();self.initial['limits']=self.query_limits()
            if ws_bytes:assert self.initial['ws_limit']['maximum']==ws_bytes and self.initial['ws_limit']['flags']&4
            checked(k.ResumeThread(self.info.thread)!=0xffffffff)
        except BaseException:
            self.close();os.close(iw);os.close(orr);raise
        finally:
            os.close(ir);os.close(ow)
            if not self.stderr.closed:os.set_handle_inheritable(msvcrt.get_osfhandle(self.stderr.fileno()),False)
        self.stdin=os.fdopen(iw,'w',encoding='utf8',buffering=1)
        self.stdout=os.fdopen(orr,'r',encoding='utf8',errors='strict')
    @property
    def pid(self):return self.info.pid
    def query_limits(self):
        x=Limits();checked(k.QueryInformationJobObject(self.job,9,C.byref(x),C.sizeof(x),None))
        return dict(flags=x.basic.flags,process_limit=x.process_limit,job_limit=x.job_limit,job_ws_max=x.basic.ws_max,peak_process_commit=x.peak_process,peak_job_commit=x.peak_job)
    def snapshot(self):
        m=Mem();m.cb=C.sizeof(m);checked(ps.GetProcessMemoryInfo(self.info.process,C.byref(m),C.sizeof(m)))
        lo,hi,flags=SZ(),SZ(),W.DWORD();checked(k.GetProcessWorkingSetSizeEx(self.info.process,C.byref(lo),C.byref(hi),C.byref(flags)))
        io=IO();checked(k.GetProcessIoCounters(self.info.process,C.byref(io)))
        buf=C.create_string_buffer(4096);checked(k.QueryInformationJobObject(self.job,3,buf,len(buf),None))
        assigned,count=C.cast(buf,C.POINTER(W.DWORD))[:2]
        ids=list((SZ*count).from_buffer(buf,8))
        return dict(unix=time.time(),pid=self.pid,working_set_bytes=m.ws,peak_working_set_bytes=m.peak_ws,private_commit_bytes=m.private,peak_pagefile_bytes=m.peak_pagefile,page_fault_count=m.page_faults,paged_pool_bytes=m.paged_pool,nonpaged_pool_bytes=m.nonpaged_pool,ws_limit=dict(minimum=lo.value,maximum=hi.value,flags=flags.value),process_io={n:getattr(io,n) for n,_ in IO._fields_},job_pids=ids,job_assigned=assigned)
    def poll(self):
        if self.closed:return self.returncode
        code=W.DWORD();checked(k.GetExitCodeProcess(self.info.process,C.byref(code)))
        if code.value!=259:self.returncode=code.value
        return self.returncode
    def wait(self,timeout=None):
        if self.closed:return self.returncode
        milliseconds=0xffffffff if timeout is None else max(0,int(timeout*1000))
        status=k.WaitForSingleObject(self.info.process,milliseconds)
        if status==258:raise subprocess.TimeoutExpired(self.args,timeout)
        if status!=0:raise C.WinError(C.get_last_error())
        return self.poll()
    def terminate(self):
        if not self.closed and self.job:checked(k.TerminateJobObject(self.job,130))
    kill=terminate
    def close(self):
        if self.closed:return
        if self.info.process:
            try:
                if self.poll() is None:
                    if self.job:k.TerminateJobObject(self.job,130)
                    k.TerminateProcess(self.info.process,130)
                    self.wait(timeout=10)
            except (OSError,subprocess.TimeoutExpired):pass
        for f in (self.stdin,self.stdout,self.stderr):
            if f:
                try:f.close()
                except Exception:pass
        for h in (self.info.thread,self.info.process,self.job):
            if h:k.CloseHandle(h)
        self.job=None;self.closed=True
