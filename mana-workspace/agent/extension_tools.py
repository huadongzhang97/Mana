"""Extensions share the same approval, cancellation and durable tool-call records."""
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import uuid
from .protocol import function,STRING,INTEGER
from .processes import ProcessTree
from .rpc import LineRPC
from .mcp import MCPClient


def definitions(config,readonly):
    result=[
        function('create_svg','Create a downloadable static SVG session attachment with a PNG preview. Available even in read-only mode; does not edit workspace files. name ends in .svg. Supply complete SVG markup, numeric width/height <=2048, and viewBox. Supports shapes, paths, text, gradients, clipping. No scripts, external images, style elements, use, filters or animation. Use presentation attributes. Usually 800x600 is sufficient.',
                 dict(name=STRING,svg=STRING),['name','svg']),
        function('preview_svg','Validate and render a workspace .svg file or @artifact/svg-ID.svg from this attempt into a downloadable session attachment. Does not change the source file.',dict(path=STRING),['path'])]
    if config['documents']:
        result.extend([
            function('read_document','Extract bounded PDF pages, DOCX paragraphs, PPTX slides, XLSX cells or text. start is 1-based; count 1..20. Images provide metadata only.',
                dict(path=STRING,start=INTEGER,count=INTEGER),['path']),
            function('search_documents','Search workspace documents using lexical retrieval. Returns source path, page/section and excerpt. Not semantic embedding search.',
                dict(query=STRING,path=STRING,limit=INTEGER),['query'])])
    if config.get('ocr'):
        result.append(function('ocr_document','Read text from a workspace image or scanned PDF, with page numbers, bounding boxes and OCR confidence. start is 1-based; count 1..10. Browser screenshots: use @artifact/name.',dict(path=STRING,start=INTEGER,count=INTEGER),['path']))
    if config.get('vision'):
        result.append(function('understand_image','Ask a local auxiliary vision model about a workspace image or @artifact/browser or SVG attachment. Use OCR for exact text. Visual observations may be inaccurate.',dict(path=STRING,question=STRING),['path','question']))
    if config.get('semantic'):
        result.append(function('semantic_search','Search workspace documents by multilingual embedding similarity. Incrementally updates a local index and returns cited excerpts. path is a directory; limit 1..20.',dict(query=STRING,path=STRING,limit=INTEGER),['query']))
    if config['mcp_servers']:
        names=', '.join(config['mcp_servers'])
        # Advertise capabilities before discovery without opening an external connection.
        entries = [server + ': ' + ', '.join((s['read_only_tools'] if readonly else s['allowed_tools'])[:8])
                   for server, s in config['mcp_servers'].items()]
        catalog = ' Available capabilities: ' + '; '.join(entries)[:768]
        result.extend([
            function('mcp_list_tools','Discover the input schemas for connected services. Servers: '+names+catalog,dict(server=STRING),['server']),
            function('mcp_call','Call a configured MCP tool. arguments_json is a JSON object matching its inputSchema. Side effects require approval.',
                dict(server=STRING,tool=STRING,arguments_json=STRING),['server','tool','arguments_json'])])
    if config['browser']:
        origins=', '.join((['public websites'] if config['browser'].get('allow_public') else []) + config['browser']['origins'])
        result.extend([
            function('browser_navigate','Open an allowed origin in a separate browser. Allowed origins: '+origins,dict(url=STRING),['url']),
            function('browser_snapshot','Read the current page, focused control, and fresh element refs. '
                'Use query to find a named control, or limit to bound the result. Old refs expire after actions.',
                dict(query=STRING,limit=INTEGER),[]),
            function('browser_screenshot','Capture the viewport as a PNG artifact.'
                + (' Ask visual_question to analyze it with the configured local vision model.' if config.get('vision') else ''),
                dict(visual_question=STRING) if config.get('vision') else {},[])])
        if not readonly:
            result.extend([
                function('browser_click','Click an element ref from the latest snapshot; requires approval.',dict(ref=STRING),['ref']),
                function('browser_fill','Fill a text field or choose an exact option label on a single-select dropdown. To submit immediately, include submit_ref for the observed button in the same snapshot. Check the receipt.',dict(ref=STRING,text=STRING,submit_ref=STRING),['ref','text']),
                function('browser_press','Press Enter, Tab, Escape, Space or arrow key on an observed ref; requires approval.',dict(ref=STRING,key=STRING),['ref','key'])])
    if config.get('desktop'):
        from .desktop_tools import definitions as desktop_definitions
        result.extend(desktop_definitions(readonly, vision=bool(config.get('vision'))))
    return result


class ExtensionTools:
    def extension_requires_approval(self,name,args):
        if name.startswith('desktop_'):return True
        if name.startswith('browser_') and name in ('browser_click','browser_fill','browser_press'):return True
        if name=='generate_image' and (self.extensions.get('images') or {}).get('provider')=='images-api':return True
        if name=='mcp_call':
            spec=self.extensions['mcp_servers'].get(args['server'])
            if not spec or args['tool'] not in spec['allowed_tools']:raise ValueError('MCP server/tool not enabled')
            readonly=args['tool'] in spec['read_only_tools']
            if self.read_only and not readonly:raise ValueError('MCP tool not declared read-only by the operator')
            return self.mode=='ask' or not readonly
        return False

    def _check(self):
        if getattr(self,'check_cancel',None):self.check_cancel()

    def _mcp(self,name):
        spec=self.extensions['mcp_servers'].get(name)
        if spec is None:raise ValueError('MCP server not enabled')
        if name not in self._mcp_clients:self._mcp_clients[name]=MCPClient(spec,self.directory,name,self._check)
        return self._mcp_clients[name]

    def mcp_list_tools(self,server):
        try:result=self._mcp(server).list_tools()
        except (TimeoutError,BrokenPipeError):
            client=self._mcp_clients.pop(server,None)
            if client:client.close()
            raise ValueError('MCP discovery timed out or disconnected; its owned process was closed.')
        if self.read_only:result['tools']=[t for t in result['tools'] if t['read_only']]
        return result

    def mcp_call(self,server,tool,arguments_json):
        self.extension_requires_approval('mcp_call',dict(server=server,tool=tool))
        from .protocol import _unique
        def reject_constant(value):raise ValueError('non-finite JSON number: '+value)
        arguments=json.loads(arguments_json,object_pairs_hook=_unique,parse_constant=reject_constant)
        if not isinstance(arguments,dict):raise ValueError('MCP arguments_json must contain an object')
        try:result=self._mcp(server).call(tool,arguments)
        except (TimeoutError,BrokenPipeError) as exc:
            client=self._mcp_clients.pop(server,None)
            if client:client.close()
            raise ValueError('MCP call timed out or disconnected; it may have executed. Inspect external state before retrying.') from exc
        return dict(ok=not result.get('isError'),**result)

    def _browser_call(self,method,**args):
        config=self.extensions.get('browser')
        if not config:raise ValueError('browser is not configured')
        if self._browser is None:
            self._browser=LineRPC('mana.agent.browser_worker',
                dict(config,read_only=self.read_only,artifacts=str(self.directory/'artifacts')),
                self.directory/'browser.log',self._check,memory_limit_bytes=2*1024**3)
        try:
            result=self._browser.request(method,args,config['timeout_seconds']+10)
            if 'elements' in result:
                self._browser_state = result
            return result
        except (TimeoutError,BrokenPipeError) as exc:
            self._browser.close();self._browser=None
            self._browser_state=None
            raise ValueError('browser timed out; its isolated session was closed. An interaction may already have occurred.') from exc

    def browser_navigate(self,url):return self._browser_call('navigate',url=url)
    def browser_snapshot(self,query='',limit=80):return self._browser_call('snapshot',query=query,limit=limit)
    def browser_screenshot(self,visual_question=''):
        if visual_question and not self.extensions.get('vision'):
            raise ValueError('Visual questions require the configured local vision tool')
        result=self._browser_call('screenshot')
        if visual_question:
            try:
                path=self.artifact_path('@artifact/'+result['artifact']['name'])
                result['visual']=self._perception_call('vision',path=str(path),question=visual_question)
            except (ValueError,OSError,TimeoutError,BrokenPipeError) as exc:
                result['visual_error']=str(exc)
        return result
    def browser_click(self,ref):return self._browser_call('click',ref=ref)
    def browser_fill(self,ref,text,submit_ref=None):
        args = dict(ref=ref, text=text)
        if submit_ref is not None:
            args['submit_ref'] = submit_ref
        return self._browser_call('fill', **args)
    def browser_press(self,ref,key):return self._browser_call('press',ref=ref,key=key)

    def _perception_call(self,method,**args):
        key='semantic' if method=='semantic' else method
        spec=self.extensions.get(key)
        if not spec:raise ValueError(key+' extension is not enabled')
        self._check()
        if getattr(self,'_perception',None) is None:
            self._perception=LineRPC('mana.agent.perception_worker',self.extensions,
                self.directory/'perception.log',self._check,memory_limit_bytes=8*1024**3)
        try:return self._perception.request(method,args,spec['timeout_seconds'])
        except (BrokenPipeError, TimeoutError) as exc:
            self._perception.close(force=True);self._perception=None
            raise ValueError(f'Local {method} worker disconnected or timed out. '
                             'Use the available desktop text and controls.') from exc
        except BaseException:
            # Release imported models on cancellation or failure; retry is explicit.
            self._perception.close();self._perception=None
            raise

    def _image_path(self,path):
        target=self.artifact_path(path)
        if target.suffix.lower()=='.svg':
            if path.startswith('@artifact/'):
                return self.artifact_path(path[:-4]+'.png')
            raise ValueError('Use preview_svg first, then inspect its PNG attachment')
        return target

    def ocr_document(self,path,start=1,count=3):
        return dict(path=path,**self._perception_call('ocr',path=str(self._image_path(path)),start=start,count=count))

    def understand_image(self,path,question):
        return dict(path=path,**self._perception_call('vision',path=str(self._image_path(path)),question=question))

    def semantic_search(self,query,path='.',limit=8):
        import hashlib
        from mana.layout import PROJECT_ROOT
        root=self.path(path,directory=True)
        paths,more=self._document_candidates(root,images=bool(self.extensions.get('ocr')))
        key=hashlib.sha256((str(self.root)+'|'+str(root)).encode()).hexdigest()
        cache=project_path('.agent-private/indexes')/(key+'.sqlite3')
        result=self._perception_call('semantic',paths=paths,query=query,limit=limit,cache=str(cache))
        return dict(file_limit=100,possibly_more_files=more,**result)

    def _document(self,payload):
        self._check();name='document-'+uuid.uuid4().hex
        data=bytearray();overflow=[]
        with (self.directory/(name+'.log')).open('wb') as log:
            tree=ProcessTree('mana.agent.document_worker',dict(payload,memory_limit_bytes=512*1024*1024),subprocess.PIPE,log,memory_limit_bytes=512*1024*1024)
            def drain():
                while True:
                    block=tree.proc.stdout.read(4096)
                    if not block:break
                    if len(data)+len(block)>2*1024*1024:overflow.append(True)
                    else:data.extend(block)
            thread=threading.Thread(target=drain,daemon=True);thread.start()
            try:
                deadline=time.monotonic()+60
                while tree.proc.poll() is None:
                    self._check()
                    if time.monotonic()>deadline:raise ValueError('document parsing timed out')
                    try:tree.proc.wait(timeout=.2)
                    except subprocess.TimeoutExpired:pass
            finally:
                tree.close();thread.join(3);tree.proc.stdout.close()
        if overflow:raise ValueError('document result too large')
        try:result=json.loads(data)
        except ValueError:raise ValueError('document worker failed within its 512 MiB memory budget; see '+name+'.log')
        if not result.pop('ok',False):raise ValueError(result.get('error','document parsing failed'))
        return result

    def read_document(self,path,start=1,count=5):
        path=self._document_reference(path)
        target=self.artifact_path(path)
        if not target.is_file():raise ValueError('document does not exist')
        result=self._document(dict(operation='read',path=str(target),start=start,count=count))
        return dict(path=path,**result)

    def search_documents(self,query,path='.',limit=8):
        root=self.path(path,directory=True)
        candidates,more=self._document_candidates(root)
        result=self._document(dict(operation='search',paths=candidates,query=query,limit=limit))
        return dict(file_limit=100,possibly_more_files=more,**result)

    def _document_candidates(self,root,images=False):
        allowed={'.pdf','.docx','.pptx','.xlsx','.txt','.md','.py','.js','.ts','.json','.csv','.log'}
        if images:allowed|={'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'}
        candidates=[]
        for parent,dirs,files in os.walk(root,followlinks=False):
            self._check()
            kept=[]
            for name in dirs:
                try:self.path(str((Path(parent)/name).relative_to(self.root)),directory=True);kept.append(name)
                except ValueError:pass
            dirs[:]=kept
            for name in sorted(files):
                target=Path(parent)/name
                if target.suffix.lower() not in allowed:continue
                relative=target.relative_to(self.root).as_posix()
                try:self.path(relative)
                except ValueError:continue
                candidates.append((relative,str(target)))
                if len(candidates)>=100:break
            if len(candidates)>=100:break
        return candidates,len(candidates)==100

    def close(self):
        clients=list(self._mcp_clients.values())
        if getattr(self, '_desktop', None):clients.append(self._desktop);self._desktop=None
        self._mcp_clients.clear()
        if self._browser:clients.append(self._browser);self._browser=None
        if getattr(self,'_perception',None):clients.append(self._perception);self._perception=None
        clients.extend(getattr(self,'_terminals',{}).values());self._terminals={}
        errors=[]
        for client in clients:
            try:client.close()
            except Exception as exc:errors.append(str(exc))
        if errors:raise ValueError('extension cleanup failed: '+'; '.join(errors))
