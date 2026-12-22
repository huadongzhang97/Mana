"""Owned multi-tab browser, bounded transfers and public-network policy."""
import json
import os
from pathlib import Path
import sys
from .extensions_config import DEFAULT_BROWSER_CHANNEL
import uuid
from urllib.parse import urlsplit,urljoin
from .dependencies import optional_module
from .browser_pointer import HOST, paint, point
from .extensions_config import origin
from .artifacts import reserve,register,valid_name,MAX_BYTES
from .public_web import address,request as public_request

# Some applications use ordinary HTML elements as controls. Preserve native and
# ARIA controls first; only spend a bounded DOM scan on unlabelled click targets.
CONTROL_SELECTOR = ('a[href],button,input:not([type=hidden]),textarea,select,summary,'
                    '[role=button],[role=link],[role=checkbox],[role=radio],[role=tab],'
                    '[role=menuitem],[role=option],[role=switch],[role=textbox],'
                    '[contenteditable=true],[tabindex]:not([tabindex="-1"])')
CUSTOM_CONTROLS = """{
    query(root, selector) { return this.queryAll(root, selector)[0] || null; },
    queryAll(root, selector) {
        const controls = [], roots = [root];
        let budget = 2400;
        while (roots.length && budget > 0 && controls.length < 200) {
            const tree = document.createTreeWalker(roots.pop(), NodeFilter.SHOW_ELEMENT);
            let e;
            while (budget > 0 && controls.length < 200 && (e = tree.nextNode())) {
                budget--;
                if (e.shadowRoot) roots.push(e.shadowRoot);
                if (!(e instanceof HTMLElement) || e.closest(selector)) continue;
                if (typeof e.onclick === 'function' ||
                    (getComputedStyle(e).cursor === 'pointer' && e.parentElement &&
                     getComputedStyle(e.parentElement).cursor !== 'pointer')) controls.push(e);
            }
        }
        return controls;
    }
}"""

# Bind a compound action to the observed controls, document, form and submit
# destination. Recheck after filling because input handlers can replace them.
SUBMIT_TARGET = """(button, input) => {
    if (!input.isConnected || !button.isConnected || button.disabled ||
        button.ownerDocument !== input.ownerDocument || button.form !== input.form ||
        !button.matches('button:not([type=reset]),input[type=submit]')) return null;
    const dest = new URL(button.getAttribute('formaction') || button.form?.action || location.href,
                         document.baseURI);
    if (dest.origin !== location.origin || (button.formTarget || button.form?.target || '_self') !== '_self')
        return null;
    return [location.href, dest.href, button.formMethod, button.form?.method,
            button.innerText, button.value, button.getAttribute('aria-label')];
}"""

class Browser:
    def __init__(self,config):
        api=optional_module('playwright.sync_api')
        self.playwright_error=api.Error
        self.playwright=api.sync_playwright().start()
        self.playwright.selectors.register('manaclick', CUSTOM_CONTROLS, content_script=False)
        self.directory=Path(config['artifacts']).parent
        self.artifacts=Path(config['artifacts']);self.artifacts.mkdir(parents=True,exist_ok=True)
        self.visible=bool(config.get('visible') and (os.name=='nt' or os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')))
        try:self.browser=self.playwright.chromium.launch(headless=not self.visible,channel=config.get('channel', DEFAULT_BROWSER_CHANNEL),
            args=['--disable-gpu','--disable-background-networking'])
        except BaseException:self.playwright.stop();raise
        self.context=self.browser.new_context(service_workers='block',accept_downloads=True,no_viewport=self.visible)
        self.origins=set(config['origins']);self.public=config.get('allow_public',False)
        self.readonly=config.get('read_only',False);self.timeout=config.get('timeout_seconds',30)*1000
        self.context.set_default_timeout(self.timeout)
        self.context.route('**/*',self.route)
        if hasattr(self.context,'route_web_socket'):self.context.route_web_socket('**/*',lambda ws:ws.close())
        self.tabs={};self.refs={};self.sequence=0;self.downloads=[];self.uploads={}
        self.form_responses=[]
        self.form_requests=set()
        self.form_page=None
        self.form_target=None
        self.last_snapshot=None
        self.context.on('page',self.track)
        self.page=self.context.new_page()

    def track(self,page):
        if len(self.tabs)>=8:page.close();return
        self.tabs[uuid.uuid4().hex[:12]]=page
        page.on('dialog',lambda d:d.dismiss())
        page.on('download',self.download_event)
        page.on('request',lambda request:self.form_request(page,request))
        page.on('response',lambda response:self.form_response(page,response))

    def form_request(self,page,request):
        if page != self.form_page or not self.form_target or len(self.form_requests)+len(self.form_responses)>=16:
            return
        method,destination=self.form_target
        if request.method != method or request.frame != self.form_frame:
            return
        url=request.url.split('#',1)[0]
        if method=='GET':
            if not request.is_navigation_request():
                return
            url=url.split('?',1)[0]
            destination=destination.split('?',1)[0]
        if url==destination:
            self.form_requests.add(request)

    def form_response(self,page,response):
        if page == self.form_page and response.request in self.form_requests:
            self.form_requests.discard(response.request)
            self.form_responses.append(response.status)

    def begin_form_action(self,element):
        self.form_page=self.page
        self.form_frame=element.owner_frame()
        self.form_responses.clear()
        self.form_requests.clear()
        self.form_target=element.evaluate("""e => {
            const f=e.form;
            if (!f) return null;
            return [(e.getAttribute('formmethod') || f.method).toUpperCase(),
                    (e.getAttribute('formaction') ? e.formAction : f.action).split('#')[0]];
        }""")

    def explicit(self,url):
        try:return origin(url) in self.origins
        except ValueError:return False

    def allowed(self,url):
        if self.explicit(url):return True
        if not self.public:return False
        try:address(url);return True
        except (ValueError,OSError):return False

    def upload_body(self,req):
        body=req.post_data_buffer
        content_type=req.headers.get('content-type','')
        if not body or 'multipart/form-data' not in content_type or not self.uploads:return body
        import re
        match=re.search(r'boundary=(?:"([^"]+)"|([^; ]+))',content_type)
        if not match:return body
        boundary=(match.group(1) or match.group(2)).encode()
        chunks=body.split(b'--'+boundary)
        for i,part in enumerate(chunks):
            header,separator,payload=part.partition(b'\r\n\r\n')
            if not separator or payload not in (b'',b'\r\n'):continue
            field=re.search(br'name="([^"]*)"',header);filename=re.search(br'filename="([^"]*)"',header)
            if field and filename:
                key=(field.group(1).decode('utf-8','replace'),filename.group(1).decode('utf-8','replace'))
                if key in self.uploads:chunks[i]=header+separator+self.uploads[key]+b'\r\n'
        return (b'--'+boundary).join(chunks)

    def route(self,route):
        req=route.request
        if not self.allowed(req.url) or (self.readonly and req.method not in ('GET','HEAD')):
            route.abort();return
        try:
            if self.explicit(req.url):
                response=route.fetch(max_redirects=0,timeout=self.timeout,post_data=self.upload_body(req))
                if 300<=response.status<400:
                    location=response.headers.get('location')
                    if location and not self.allowed(urljoin(req.url,location)):route.abort();return
                route.fulfill(response=response)
            else:
                response=public_request(req.url,req.method,self.upload_body(req),req.all_headers(),limit=MAX_BYTES)
                headers={k:v for k,v in response['headers'].items() if k.lower() not in ('transfer-encoding','content-length','connection')}
                route.fulfill(status=response['status'],headers=headers,body=response['body'])
        except Exception:route.abort()

    def download_event(self,download):
        try:
            name=download.suggested_filename;valid_name(name)
            source=download.path()
            if source.stat().st_size>MAX_BYTES:raise ValueError('Download exceeds 32 MiB')
            target=reserve(self.directory,name);download.save_as(target)
            row=register(self.directory,target,name)
            self.downloads.append(dict(artifact=row))
        except Exception as exc:self.downloads.append(dict(error=str(exc)[:500]))
        finally:download.delete()

    def clear_refs(self):
        for handle in self.refs.values():
            try:handle.dispose()
            except Exception:pass
        self.refs={};self.sequence+=1

    def tab_rows(self):
        self.tabs={k:p for k,p in self.tabs.items() if not p.is_closed()}
        return [dict(tab_id=k,url=p.url,active=p==self.page) for k,p in self.tabs.items()]

    def snapshot(self,query='',limit=80,after_action=False):
        if not isinstance(query,str) or len(query)>150 or type(limit) is not int or not 1<=limit<=200:
            raise ValueError('Use a query of up to 150 characters and a limit from 1 to 200')
        if self.page.url!='about:blank' and not self.allowed(self.page.url):raise ValueError('Page left permitted network')
        if self.visible:
            paint(self.page)
        self.clear_refs();rows=[]
        focused=None
        elements=self.page.query_selector_all(CONTROL_SELECTOR)
        if len(elements)<200:
            elements.extend(self.page.query_selector_all('manaclick='+CONTROL_SELECTOR))
        for element in elements[:200]:
            if not element.is_visible():element.dispose();continue
            meta=element.evaluate("""e=>({tag:e.tagName.toLowerCase(),type:e.getAttribute('type')||'',
                text:(e.getAttribute('aria-label')||e.labels?.[0]?.innerText||e.innerText||
                    e.getAttribute('placeholder')||e.getAttribute('name')||'').slice(0,200),
                ...(e.tagName==='SELECT' ? {
                    multiple:e.multiple, selected:Array.from(e.selectedOptions).slice(0,8).map(o=>o.label.slice(0,100)),
                    options:Array.from(e.options).filter(o=>!o.matches(':disabled') && !o.closest('[hidden]'))
                        .slice(0,24).map(o=>o.label.slice(0,100)),
                    options_limited:e.options.length>24
                } : {}),
                focused:e===document.activeElement,
                href:e.tagName==='A'?e.href:undefined})""")
            is_focused=meta.pop('focused')
            if is_focused:focused=meta.copy()
            if len(rows)>=limit or query.casefold() not in ' '.join(str(v) for v in meta.values()).casefold():
                element.dispose()
                continue
            ref='e%d_%d'%(self.sequence,len(rows));self.refs[ref]=element;rows.append(dict(ref=ref,**meta))
            if is_focused:focused['ref']=ref
        for element in elements[200:]:
            element.dispose()
        text=self.page.locator('body').inner_text(timeout=self.timeout)
        downloads=self.downloads;self.downloads=[]
        receipt = {}
        if self.page == self.form_page and self.form_responses:
            receipt['form_submission'] = all(200<=status<400 for status in self.form_responses)
            receipt['form_http_statuses'] = self.form_responses.copy()
            self.form_responses.clear()
            self.form_page=None
        if focused:receipt['focused_element']=focused
        signature=dict(url=self.page.url, text=text, focused=focused and {k:v for k,v in focused.items() if k!='ref'},
                       selections=[row['selected'] for row in rows if 'selected' in row])
        if after_action:
            previous=self.last_snapshot
            receipt['changed_fields']=[key for key in signature if previous is not None and signature[key]!=previous[key]]
            receipt['inspection']='Inspect the page, form response or attachment for the requested effect.'
        self.last_snapshot=signature
        return dict(url=self.page.url,title=self.page.title(),visible=self.visible,text=text[:16000],truncated=len(text)>16000,
                    elements_limited=len(elements)>limit,elements=rows,tabs=self.tab_rows(),downloads=downloads,**receipt)

    def transfer(self,url,name):
        valid_name(name)
        for _ in range(6):
            if not self.allowed(url):raise ValueError('Download URL is not allowed')
            if self.explicit(url):
                from urllib.request import Request,build_opener
                from .http_support import NoRedirect
                from urllib.error import HTTPError
                try:response=build_opener(NoRedirect).open(Request(url),timeout=30)
                except HTTPError as exc:response=exc
                with response:
                    status=response.status;headers=dict(response.headers);body=response.read(MAX_BYTES+1)
            else:
                response=public_request(url,limit=MAX_BYTES);status=response['status'];headers=response['headers'];body=response['body']
            if status in (301,302,303,307,308):
                location=next((v for k,v in headers.items() if k.lower()=='location'),None)
                if not location:raise ValueError('Download redirect missing location')
                url=urljoin(url,location);continue
            if status!=200:raise ValueError('Download HTTP '+str(status))
            if not 0<len(body)<=MAX_BYTES:raise ValueError('Download must be 1 byte..32 MiB')
            target=reserve(self.directory,name)
            with target.open('xb') as f:f.write(body)
            return dict(url=url,artifact=register(self.directory,target,name))
        raise ValueError('Too many download redirects')

    def run(self,method,args):
        if not self.visible:
            return self._run(method,args)
        page = self.page
        try:
            if method not in ('select_tab','close_tab','new_tab','download'):
                paint(page)
            return self._run(method,args)
        finally:
            # An old tab can remain open after selection. Clear only Mana's decoration there.
            for target in dict.fromkeys((page,self.page)):
                if not target.is_closed():
                    try:
                        if target != self.page:
                            target.locator(HOST).evaluate_all('els => els.forEach(el => el.remove())')
                        else:
                            paint(target,finish=True)
                    except self.playwright_error:
                        # Navigation or browser shutdown can dispose the overlay with the document.
                        pass

    def _run(self,method,args):
        if method=='tabs':return dict(tabs=self.tab_rows())
        if method=='new_tab':
            if len(self.tab_rows())>=8:raise ValueError('At most eight browser tabs')
            if not self.allowed(args['url']):raise ValueError('Browser URL not allowed')
            self.clear_refs();self.page=self.context.new_page()
            return self.navigate(args['url'])
        if method in ('select_tab','close_tab'):
            self.tab_rows();page=self.tabs.get(args['tab_id'])
            if page is None:raise ValueError('Unknown tab ID')
            self.clear_refs()
            if method=='close_tab':
                if len(self.tabs)==1:raise ValueError('Keep at least one tab')
                page.close();self.tabs.pop(args['tab_id'])
                if page==self.page:self.page=next(iter(self.tabs.values()))
            else:self.page=page
            if self.visible:self.page.bring_to_front()
            return self.snapshot(after_action=True)
        if method=='scroll':
            pixels=args.get('pixels',650)
            if type(pixels) is not int or not -5000<=pixels<=5000:raise ValueError('Scroll range is -5000..5000')
            self.page.mouse.move(*point(self.page,visible=self.visible))
            self.page.mouse.wheel(0,pixels);return self.snapshot(after_action=True)
        if method=='download':return self.transfer(args['url'],args['name'])
        if method=='snapshot':return self.snapshot(**args)
        if method=='navigate':
            if not self.allowed(args['url']):raise ValueError('Browser URL is not enabled')
            return self.navigate(args['url'])
        if method=='screenshot':
            name='browser-'+uuid.uuid4().hex+'.png'
            self.page.screenshot(path=str(self.artifacts/name),full_page=False,
                                 style=HOST+'::part(feedback){visibility:hidden!important}')
            return dict(url=self.page.url,artifact=dict(name=name,mime_type='image/png',display_name='browser.png',preview_name=name))
        if self.readonly:raise ValueError('Browser interactions are disabled in read-only mode')
        element=self.refs.get(args.get('ref'))
        if element is None:raise ValueError('Stale or unknown element ref; get a new snapshot')
        feedback = {}
        if self.visible and method in ('click','fill','press','upload') and element.is_visible():
            point(self.page,element)
        if method=='click':
            href=element.get_attribute('href')
            if href and not self.allowed(urljoin(self.page.url,href)):raise ValueError('Link destination not allowed')
            self.begin_form_action(element)
            try:
                if element.get_attribute('download') is not None:
                    with self.page.expect_download(timeout=self.timeout):element.click(timeout=self.timeout)
                else:element.click(timeout=self.timeout)
            except Exception:
                if not self.downloads:raise
        elif method=='fill':
            kind=element.evaluate("e=>e.tagName==='SELECT'?'select':(e.type||'').toLowerCase()")
            if kind in ('password','file'):raise ValueError('Use browser_upload for files; password filling is unsupported')
            submit = self.refs.get(args['submit_ref']) if 'submit_ref' in args else None
            if 'submit_ref' in args:
                if submit is None or not submit.is_visible():
                    raise ValueError('Observe the submit button in the current snapshot')
                target = submit.evaluate(SUBMIT_TARGET, element)
                if not target:
                    raise ValueError('Use a visible submit button belonging to the same form and origin')
            if kind=='select':
                # An option's visible label often differs from its submitted value.
                # Bind the exact observed node, never a fallback index or first match.
                option=element.evaluate_handle("""(e,label)=>{
                    if (e.multiple || e.matches(':disabled')) return null;
                    const matches=Array.from(e.options).filter(o=>o.label===label &&
                        !o.matches(':disabled') && !o.closest('[hidden]'));
                    return matches.length===1 ? matches[0] : null;
                }""",args['text'])
                try:
                    if option.as_element() is None:
                        raise ValueError('Use one exact, unique enabled option label from a single-select dropdown. No option selected.')
                    element.select_option(element=option.as_element(),timeout=self.timeout)
                    feedback['value_verified']=element.evaluate("""(e,[o,label])=>e.isConnected &&
                        e.selectedOptions.length===1 && e.selectedOptions[0]===o && o.label===label""",
                        [option,args['text']])
                finally:
                    option.dispose()
                if not feedback['value_verified']:
                    raise ValueError('The dropdown changed after selection. Inspect the page before continuing.')
            else:
                element.fill(args['text'],timeout=self.timeout)
                try:
                    feedback['value_verified']=element.input_value(timeout=min(1500,self.timeout))==args['text']
                except Exception:
                    feedback['value_verified']=None
            if submit is not None:
                if self.visible:
                    point(self.page,submit)
                if not feedback['value_verified'] or submit.evaluate(SUBMIT_TARGET, element) != target:
                    raise ValueError('Field changed or submit target became stale after filling; inspect before continuing')
                self.begin_form_action(submit)
                submit.click(timeout=self.timeout)
                feedback['submit_clicked'] = True
        elif method=='upload':
            if element.get_attribute('type')!='file':raise ValueError('Choose a file-input ref')
            source=Path(args['path'])
            if source.stat().st_size>8*1024**2:raise ValueError('Upload exceeds 8 MiB')
            key=(element.get_attribute('name') or '',source.name)
            if sum(len(data) for k,data in self.uploads.items() if k!=key)+source.stat().st_size>32*1024**2:
                raise ValueError('Browser upload buffer budget is 32 MiB per attempt')
            self.uploads[key]=source.read_bytes()
            element.set_input_files(args['path'],timeout=self.timeout)
        elif method=='press':
            if args['key'] not in ('Enter','Tab','Escape','ArrowDown','ArrowUp','ArrowLeft','ArrowRight','Space'):raise ValueError('Unsupported key')
            if args['key'] in ('Enter','Space'):
                self.begin_form_action(element)
            element.press(args['key'],timeout=self.timeout)
        else:raise ValueError('Unknown browser operation')
        return dict(self.snapshot(after_action=True),**feedback)

    def navigate(self,url):
        if self.visible:self.page.bring_to_front()
        self.page.goto(url,wait_until='domcontentloaded',timeout=self.timeout)
        return self.snapshot(after_action=True)

    def close(self):
        try:self.browser.close()
        finally:self.playwright.stop()

def main():
    config=json.loads(sys.stdin.buffer.readline());browser=None
    try:
        for line in sys.stdin.buffer:
            request=json.loads(line)
            try:
                if browser is None:browser=Browser(config)
                response=dict(result=browser.run(request['method'],request.get('params',{})))
            except Exception as exc:response=dict(error=dict(code=-32000,message=str(exc)[:1000]))
            print(json.dumps(dict(jsonrpc='2.0',id=request['id'],**response),ensure_ascii=False),flush=True)
    finally:
        if browser:browser.close()
if __name__=='__main__':main()
