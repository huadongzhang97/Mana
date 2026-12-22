"""Public-network requests pinned to validated global IP addresses."""
import http.client
import ipaddress
import os
import socket
import ssl
from functools import lru_cache
from urllib.parse import urlsplit,urljoin
from .network import Text

@lru_cache(maxsize=1)
def tls_context():
    context = ssl.create_default_context()
    if os.name == 'nt' and not (os.getenv('SSL_CERT_FILE') or os.getenv('SSL_CERT_DIR')):
        # Windows may populate its root store on demand. Python's OpenSSL client
        # can also use the Mozilla roots bundled with the workspace HTTP client.
        try:
            import certifi
        except ImportError:
            return context
        context.load_verify_locations(cafile=certifi.where())
    return context

def address(url):
    p=urlsplit(url);host=p.hostname
    port=p.port or (443 if p.scheme=='https' else 80)
    if p.scheme not in ('http','https') or not host or p.username or p.password or port not in (80,443):
        raise ValueError('Only public HTTP/HTTPS on standard ports is allowed')
    host=host.encode('idna').decode().lower()
    addresses=socket.getaddrinfo(host,port,type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(row[4][0]).is_global for row in addresses):
        raise ValueError('Private, loopback and reserved addresses are not public web destinations')
    return p,host,addresses[0]

def request(url,method='GET',body=None,headers=None,limit=2*1024**2):
    p,host,entry=address(url);family,kind,proto,_,remote=entry
    raw=socket.socket(family,kind,proto);raw.settimeout(25)
    conn=http.client.HTTPConnection(host,port=p.port or (443 if p.scheme=='https' else 80),timeout=25)
    try:
        raw.connect(remote)
        conn.sock=tls_context().wrap_socket(raw,server_hostname=host) if p.scheme=='https' else raw
        clean={k:v for k,v in (headers or {}).items() if k.lower() not in ('host','content-length','connection','accept-encoding')}
        clean.update({'Accept-Encoding':'identity'})
        clean.setdefault('User-Agent','Mozilla/5.0 Mana/1.0')
        conn.request(method,(p.path or '/')+('?'+p.query if p.query else ''),body=body,headers=clean)
        r=conn.getresponse();data=r.read(limit+1)
        if len(data)>limit:raise ValueError('Web response exceeds byte budget')
        return dict(status=r.status,headers=dict(r.getheaders()),body=data)
    finally:conn.close();raw.close()

def get(url,limit=2*1024**2):
    for _ in range(6):
        r=request(url,limit=limit)
        if r['status'] in (301,302,303,307,308):
            location=next((v for k,v in r['headers'].items() if k.lower()=='location'),None)
            if not location:raise ValueError('Redirect without location')
            url=urljoin(url,location);continue
        if r['status']!=200:raise ValueError('HTTP '+str(r['status']))
        return dict(url=url,**r)
    raise ValueError('Too many redirects')

def read(url):
    r=get(url,1024**2);mime=next((v for k,v in r['headers'].items() if k.lower()=='content-type'),'')
    if not ('text/' in mime or 'json' in mime or 'xml' in mime):raise ValueError('Use browser_download for binary files')
    text=r['body'].decode('utf-8','replace')
    if 'html' in mime:
        parser=Text();parser.feed(text);text=''.join(parser.parts)
    return dict(url=r['url'],content=text[:24000],truncated=len(text)>24000)
