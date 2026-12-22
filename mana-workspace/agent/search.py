"""Pluggable search: public Bing HTML, SearXNG JSON or Brave Search API."""
import html
import json
import os
import re
from html.parser import HTMLParser
from urllib.parse import urlencode,urlsplit,urljoin,unquote,parse_qs
from .http_support import open_http
import base64

class BingResults(HTMLParser):
    def __init__(self):super().__init__();self.depth=0;self.row=None;self.heading=0;self.paragraph=0;self.rows=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='li' and 'b_algo' in a.get('class','').split() and not self.row:self.row=dict(title='',url='',snippet='');self.depth=1
        elif self.row and tag=='li':self.depth+=1
        if self.row:
            if tag=='h2':self.heading+=1
            if tag=='p':self.paragraph+=1
            if tag=='a' and self.heading and not self.row['url']:self.row['url']=a.get('href','')
    def handle_endtag(self,tag):
        if not self.row:return
        if tag=='h2':self.heading=max(0,self.heading-1)
        if tag=='p':self.paragraph=max(0,self.paragraph-1)
        if tag=='li':
            self.depth-=1
            if self.depth==0:
                if self.row['url'] and self.row['title']:self.rows.append(self.row)
                self.row=None;self.heading=0;self.paragraph=0
    def handle_data(self,data):
        if self.row:
            if self.heading:self.row['title']+=data
            elif self.paragraph:self.row['snippet']+=data

def search(config,query,limit=5):
    if not isinstance(query,str) or not query.strip() or len(query)>2000:raise ValueError('Search query must be 1..2000 characters')
    if type(limit) is not int or not 1<=limit<=10:raise ValueError('Search limit must be 1..10')
    provider=config['provider'];headers={'User-Agent':'Mozilla/5.0 Mana/1.0','Accept-Encoding':'identity'}
    if provider=='bing':url='https://www.bing.com/search?'+urlencode(dict(q=query,count=limit))
    elif provider=='brave':
        token=os.environ.get(config.get('api_key_env','BRAVE_SEARCH_API_KEY'))
        if not token:raise ValueError('Configure the Brave Search API key environment variable')
        url='https://api.search.brave.com/res/v1/web/search?'+urlencode(dict(q=query,count=limit));headers['X-Subscription-Token']=token
    else:url=config['url'].rstrip('/')+'/search?'+urlencode(dict(q=query,format='json'))
    try:
        with open_http(url,headers=headers,timeout=25) as response:
            body=response.read(2*1024**2+1)
            if len(body)>2*1024**2:raise ValueError('Search response too large')
    except Exception as exc:raise ValueError('Search service unavailable ('+type(exc).__name__+'); configure another provider or retry later') from None
    if provider=='bing':
        parser=BingResults();parser.feed(body.decode('utf-8','replace'));rows=parser.rows
    else:
        data=json.loads(body)
        values=data.get('web',{}).get('results',[]) if provider=='brave' else data.get('results',[])
        rows=[dict(title=x.get('title',''),url=x.get('url',''),snippet=x.get('description',x.get('content',''))) for x in values]
    clean=[]
    for r in rows:
        link=r['url']
        if urlsplit(link).hostname in ('www.bing.com','bing.com') and '/ck/' in link:
            encoded=parse_qs(urlsplit(link).query).get('u',[''])[0]
            if encoded.startswith('a1'):
                try:link=base64.urlsafe_b64decode(encoded[2:]+'='*(-len(encoded[2:])%4)).decode()
                except Exception:continue
        if urlsplit(link).scheme not in ('http','https'):continue
        clean.append(dict(title=html.unescape(r['title']).strip()[:400],url=link,snippet=html.unescape(r['snippet']).strip()[:1200]))
    if not clean:raise ValueError('No parseable search results; the provider may have changed or blocked automated requests. No CAPTCHA is bypassed.')
    return dict(query=query,provider=provider,results=clean[:limit],source_url=url)
