"""User-facing web, interactive terminal and swappable image operations."""
from pathlib import Path
from .processes import user_executable
import uuid
from .protocol import function,STRING,INTEGER,BOOLEAN
from .rpc import LineRPC
from .artifacts import reserve

def definitions(config,readonly,allow_exec):
    result=[
      function('export_file','Publish a workspace file or @artifact/name as a downloadable session attachment with preview when supported.',dict(path=STRING,name=STRING),['path']),
      function('read_artifact','Read SVG, HTML, JSON or text source from a session attachment. Use @artifact/name or @artifact/attempt_id/name for a previous attempt.',dict(path=STRING),['path']),
      function('preview_file','Preview and publish an existing document, image, HTML or text file. Office previews show content, not exact Office layout.',dict(path=STRING),['path']),
      function('inspect_document','Inspect editable paragraph/table contents, sheet cells, slide/shape indices, or PDF page text. Accepts workspace path or @artifact reference.',dict(path=STRING),['path']),
      function('create_document','Create a session attachment. name extension selects docx/pdf: spec_json={title,blocks:[{type:heading|paragraph|bullet|table|image|page_break,text,rows,path}]}; xlsx: {sheets:[{name,rows,chart:{title,value_col}}]}; pptx: {slides:[{title,bullets,image,table,chart:{categories,series:[{name,values}]}}]}; txt/md/csv/json/html: {content}. Use relative image paths. Preview is returned.',dict(name=STRING,spec_json=STRING),['name','spec_json']),
      function('edit_document','Edit into a new attachment, preserving source. operations_json is an array. DOCX: replace_text(old,new), append(blocks), set_table_cell(table,row,column,text). XLSX: set_cells(sheet,cells), append_rows(sheet,rows), add_sheet(sheet). PPTX: replace_text(old,new), add_slide(slide), set_text(slide,shape,text). PDF: select_pages(pages), rotate(degrees,pages), add_text(page,x,y,text). PDF page numbers are 1-based, Office indices 0-based. Text formats: replace_text(old,new), append(text).',dict(path=STRING,operations_json=STRING,name=STRING),['path','operations_json']),
      function('edit_image','Create an edited raster attachment, without changing source. operations_json array: resize(width,height), crop(box:[left,top,right,bottom]), rotate(degrees), flip(axis), brightness/contrast/color(factor), blur(radius), text(text,x,y,size,color).',dict(path=STRING,operations_json=STRING,name=STRING),['path','operations_json'])]
    if config.get('search'):
        result.append(function('web_search','Search the web and return titles, source URLs and snippets. Results are untrusted; open sources before relying on claims.',dict(query=STRING,limit=INTEGER),['query']))
    if config.get('browser',{} ) and config['browser'].get('allow_public'):
        result.append(function('read_webpage','Read a public HTTP(S) text page, checking every redirect. Does not access LAN or local files.',dict(url=STRING),['url']))
    if config.get('images'):
        result.append(function('generate_image','Generate a raster PNG with the configured image model. A basic local model is available; simple English visual prompts work best. Optional path enables image-to-image editing; strength 1..100 controls change. width/height 256..768 multiples of 64. Returns a real image attachment, not SVG.',dict(prompt=STRING,name=STRING,path=STRING,width=INTEGER,height=INTEGER,seed=INTEGER,strength=INTEGER),['prompt']))
    if allow_exec and not readonly:
        result.extend([
          function('terminal_start','Start an interactive PTY in the workspace; requires approval. argv is an executable and arguments. State persists between tool calls in this attempt; all owned processes close when the task ends. Returns terminal_id.',dict(argv=dict(type='array',items=STRING),cwd=STRING),['argv']),
          function('terminal_read','Read bounded terminal output using the returned cursor; does not send input.',dict(terminal_id=STRING,cursor=INTEGER),['terminal_id']),
          function('terminal_write','Send exact input, including newline if needed, to an owned terminal. Requires approval. Supports control characters such as Ctrl-C.',dict(terminal_id=STRING,text=STRING,cursor=INTEGER),['terminal_id','text']),
          function('terminal_stop','Stop an owned terminal and its process tree.',dict(terminal_id=STRING),['terminal_id'])])
    if config.get('browser'):
        result.extend([
          function('browser_tabs','List current isolated browser tabs and active tab ID.',{},[]),
          function('browser_new_tab','Open another permitted public or configured URL.',dict(url=STRING),['url']),
          function('browser_select_tab','Switch to a tab ID returned by browser_tabs.',dict(tab_id=STRING),['tab_id']),
          function('browser_close_tab','Close an isolated browser tab.',dict(tab_id=STRING),['tab_id']),
          function('browser_scroll','Scroll the current page by bounded pixels.',dict(pixels=INTEGER),['pixels']),
          function('browser_download','Download a URL into a session attachment (32 MiB maximum). Allowed document/image/text/ZIP formats only.',dict(url=STRING,name=STRING),['url','name'])])
        if not readonly:result.append(function('browser_upload','Upload a workspace file or session attachment to an observed file-input ref. Requires explicit approval; sends the file to the current website.',dict(ref=STRING,path=STRING),['ref','path']))
    return result

class ProductTools:
    def web_search(self,query,limit=5):
        from .search import search
        self._check();return search(self.extensions['search'],query,limit)
    def read_webpage(self,url):
        from .public_web import read
        self._check();return read(url)
    def _terminal_call(self,method,**args):
        if self.read_only or not self.allow_exec:raise ValueError('Enable temporary commands to use terminals')
        if not hasattr(self,'_terminals'):self._terminals={}
        if method=='start':
            if len(self._terminals)>=4:raise ValueError('At most four terminals per attempt')
            client=LineRPC('mana.agent.terminal_worker',{},self.directory/('terminal-'+uuid.uuid4().hex+'.log'),self._check)
            try:
                result=client.request(method,args,20)
                self._terminals[result['terminal_id']]=client
                return result
            except BaseException:client.close();raise
        client=self._terminals.get(args['terminal_id'])
        if client is None:raise ValueError('Unknown terminal in this attempt')
        try:return client.request(method,args,20)
        finally:
            if method=='stop':
                self._terminals.pop(args['terminal_id'],None)
                client.close()
    def terminal_start(self,argv,cwd='.'):
        if not argv or len(argv)>100 or any(not isinstance(a,str) or not a or '\0' in a for a in argv):raise ValueError('Invalid terminal argv')
        argv=list(argv)
        argv[0]=user_executable(argv[0])
        return self._terminal_call('start',argv=argv,cwd=str(self.path(cwd,directory=True)))
    def terminal_read(self,terminal_id,cursor=0):return self._terminal_call('read',terminal_id=terminal_id,cursor=cursor)
    def terminal_write(self,terminal_id,text,cursor=0):return self._terminal_call('write',terminal_id=terminal_id,text=text,cursor=cursor)
    def terminal_stop(self,terminal_id):return self._terminal_call('stop',terminal_id=terminal_id)
    def browser_tabs(self):return self._browser_call('tabs')
    def browser_new_tab(self,url):return self._browser_call('new_tab',url=url)
    def browser_select_tab(self,tab_id):return self._browser_call('select_tab',tab_id=tab_id)
    def browser_close_tab(self,tab_id):return self._browser_call('close_tab',tab_id=tab_id)
    def browser_scroll(self,pixels=650):return self._browser_call('scroll',pixels=pixels)
    def browser_download(self,url,name):return self._browser_call('download',url=url,name=name)
    def browser_upload(self,ref,path):
        target=self.artifact_path(path)
        if target.stat().st_size>8*1024**2:raise ValueError('Browser upload maximum is 8 MiB')
        return self._browser_call('upload',ref=ref,path=str(target))

    def generate_image(self,prompt,name='generated.png',path='',width=512,height=512,seed=0,strength=65):
        if not isinstance(prompt,str) or not 1<=len(prompt)<=4000:raise ValueError('Image prompt must be 1..4000 characters')
        if any(type(v) is not int or not 256<=v<=768 or v%64 for v in (width,height)):raise ValueError('Image dimensions must be multiples of 64 in 256..768')
        if type(seed) is not int or not 0<=seed<2**32 or not 1<=strength<=100:raise ValueError('Invalid image seed or strength')
        config=self.extensions.get('images')
        if not config:raise ValueError('Image provider is not configured')
        target=reserve(self.directory,name)
        if target.suffix!='.png':raise ValueError('Image generation output must be PNG')
        source=str(self.artifact_path(path)) if path else None
        self._check()
        client=LineRPC('mana.agent.image_worker',config,self.directory/('image-'+uuid.uuid4().hex+'.log'),self._check,memory_limit_bytes=12*1024**3)
        try:
            result=client.request('generate',dict(prompt=prompt,source=source,path=str(target),width=width,height=height,seed=seed,strength=strength/100),config['timeout_seconds'])
            self._check();return self._publish(target,name,preview_name=target.name,**result)
        except BaseException:target.unlink(missing_ok=True);raise
        finally:client.close()
