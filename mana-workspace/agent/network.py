"""Bounded public HTTPS reads; connections use the IP addresses just validated."""
import http.client
import ipaddress
import socket
import ssl
from urllib.parse import urlsplit,urljoin
from html.parser import HTMLParser


class Text(HTMLParser):
    def __init__(self):super().__init__();self.parts=[];self.skip=0
    def handle_starttag(self,tag,attrs):
        if tag in ('script','style'):self.skip+=1
        elif tag in ('p','div','br','li','h1','h2','h3'):self.parts.append('\n')
    def handle_endtag(self,tag):
        if tag in ('script','style'):self.skip=max(0,self.skip-1)
    def handle_data(self,data):
        if not self.skip:self.parts.append(data)


def fetch(url,domains):
    for _ in range(5):
        parsed=urlsplit(url)
        host=parsed.hostname
        if parsed.scheme!='https' or not host or parsed.username or parsed.password or parsed.port not in (None,443):
            raise ValueError('only public HTTPS on port 443 is supported')
        host=host.encode('idna').decode().lower()
        if host not in domains:raise ValueError('domain is not enabled: '+host)
        addresses=socket.getaddrinfo(host,443,type=socket.SOCK_STREAM)
        if not addresses or any(not ipaddress.ip_address(row[4][0]).is_global for row in addresses):
            raise ValueError('private, loopback and reserved addresses are not permitted')
        family,kind,proto,_,address=addresses[0]
        raw=socket.socket(family,kind,proto);raw.settimeout(15)
        conn=http.client.HTTPSConnection(host,timeout=15)
        try:
            raw.connect(address)
            conn.sock=ssl.create_default_context().wrap_socket(raw,server_hostname=host)
            path=parsed.path or '/'
            if parsed.query:path+='?'+parsed.query
            conn.request('GET',path,headers={'User-Agent':'MANA-Agent/2','Accept':'text/html,text/plain,application/json','Accept-Encoding':'identity'})
            response=conn.getresponse()
            if response.status in (301,302,303,307,308):
                target=response.getheader('Location')
                if not target:raise ValueError('redirect without location')
                url=urljoin(url,target);continue
            if response.status!=200:raise ValueError('HTTP '+str(response.status))
            content_type=response.getheader('Content-Type','')
            if not any(t in content_type for t in ('text/','application/json')):
                raise ValueError('only text responses are supported')
            body=response.read(1024*1024+1)
            if len(body)>1024*1024:raise ValueError('response exceeds 1 MiB')
            text=body.decode('utf-8','replace')
            if 'text/html' in content_type:
                parser=Text();parser.feed(text);text=''.join(parser.parts)
            return dict(url=url,content=text[:16000],truncated=len(text)>16000)
        finally:
            conn.close();raw.close()
    raise ValueError('too many redirects')
