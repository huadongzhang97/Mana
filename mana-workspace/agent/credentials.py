"""Private credential store. Windows DPAPI binds secrets to this OS user."""
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import tempfile

def key_for(spec):
    material=dict(url=spec['url'],oauth=spec.get('oauth'))
    return hashlib.sha256(json.dumps(material,sort_keys=True).encode()).hexdigest()

def default_store():
    from mana.layout import PROJECT_ROOT
    return CredentialStore(project_path('.agent-private/oauth'))

def _crypt(data,decrypt=False):
    class Blob(ctypes.Structure):
        _fields_=[('size',wintypes.DWORD),('data',ctypes.POINTER(ctypes.c_ubyte))]
    backing=ctypes.create_string_buffer(data);source=Blob(len(data),ctypes.cast(backing,ctypes.POINTER(ctypes.c_ubyte)));out=Blob()
    crypt=ctypes.WinDLL('crypt32',use_last_error=True);kernel=ctypes.WinDLL('kernel32')
    kernel.LocalFree.argtypes=[ctypes.c_void_p];kernel.LocalFree.restype=ctypes.c_void_p
    fn=crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    fn.argtypes=[ctypes.POINTER(Blob),ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(Blob)]
    if not fn(ctypes.byref(source),None,None,None,None,1,ctypes.byref(out)):raise ValueError('OS credential encryption failed')
    try:return ctypes.string_at(out.data,out.size)
    finally:kernel.LocalFree(out.data)

class CredentialStore:
    def __init__(self,root):self.root=Path(root)
    def path(self,spec):return self.root/(key_for(spec)+'.secret')
    def read(self,spec):
        path=self.path(spec)
        if not path.exists():return None
        if path.is_symlink() or path.stat().st_size>1024*1024:raise ValueError('invalid credential file')
        data=path.read_bytes()
        if data.startswith(b'DPAPI\0'):
            if os.name!='nt':raise ValueError('credentials belong to another OS')
            data=_crypt(data[6:],True)
        elif os.name=='nt':raise ValueError('unencrypted Windows credential file rejected')
        elif path.stat().st_mode&0o077:raise ValueError('credential file must be mode 0600')
        return json.loads(data)
    def write(self,spec,value):
        self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        if self.root.is_symlink():raise ValueError('credential folder cannot be a link')
        data=json.dumps(value).encode()
        if os.name=='nt':data=b'DPAPI\0'+_crypt(data)
        fd,tmp=tempfile.mkstemp(dir=self.root,suffix='.tmp')
        try:
            with os.fdopen(fd,'wb') as f:f.write(data)
            os.replace(tmp,self.path(spec))
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    def delete(self,spec):self.path(spec).unlink(missing_ok=True)
