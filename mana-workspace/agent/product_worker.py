"""Isolated authoring, raster image transforms and offline previews."""
import html
import json
from pathlib import Path
import sys
from .extensions_config import DEFAULT_BROWSER_CHANNEL
from . import authoring
from .artifacts import register,reserve

def render_html(content,path):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        browser=p.chromium.launch(channel=DEFAULT_BROWSER_CHANNEL,headless=True,args=['--disable-gpu','--disable-background-networking'])
        try:
            context=browser.new_context(viewport=dict(width=1100,height=850),java_script_enabled=False,service_workers='block',accept_downloads=False)
            context.route('**/*',lambda r:r.abort())
            page=context.new_page()
            # No network, scripts or user profiles; source HTML is never served inline.
            page.set_content('<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'">'+content,wait_until='load',timeout=20000)
            page.screenshot(path=str(path),full_page=False)
        finally:browser.close()

def preview(path,directory):
    path=Path(path);suffix=path.suffix.lower();images=[]
    if suffix=='.pdf':
        import pypdfium2
        document=pypdfium2.PdfDocument(path)
        try:
            total=len(document)
            for i in range(min(3,total)):
                page=document[i];scale=min(1.5,1400/max(page.get_size()))
                bitmap=page.render(scale=scale)
                target=reserve(directory,'page.png')
                try:bitmap.to_pil().save(target)
                finally:bitmap.close();page.close()
                register(directory,target,'page-%d.png'%(i+1));images.append(target.name)
        finally:document.close()
        return dict(preview_name=images[0] if images else None,previews=images,preview_kind='rendered PDF',pages=total,preview_pages=min(3,total))
    target=reserve(directory,'preview.png')
    if suffix=='.html':
        content=path.read_text(encoding='utf-8-sig')
        kind='offline HTML viewport; scripts and network disabled'
    else:
        value=authoring.inspect(path)
        def esc(v):return html.escape(str(v))
        def table(rows):return '<table>'+''.join('<tr>'+''.join('<td>'+esc(c if c is not None else '')+'</td>' for c in r)+'</tr>' for r in rows)+'</table>'
        body=''
        if suffix=='.docx':
            body=''.join('<p>'+esc(p)+'</p>' for p in value['paragraphs'])+''.join(table(t) for t in value['tables'])
        elif suffix=='.xlsx':
            body=''.join('<h2>'+esc(s['name'])+'</h2>'+table(s['rows'][:30]) for s in value['sheets'])
        elif suffix=='.pptx':
            body=''.join('<section><h2>Slide '+str(s['number'])+'</h2>'+''.join('<p>'+esc(sh['text'])+'</p>' for sh in s['shapes'])+'</section>' for s in value['slides'][:5])
        else:body='<pre>'+esc(value.get('content',json.dumps(value,ensure_ascii=False,default=str)))+'</pre>'
        kind='content preview; Office layout and formula calculation are not emulated' if suffix in ('.docx','.xlsx','.pptx') else 'text preview'
        content='<style>body{font:18px Segoe UI,sans-serif;color:#23352c;background:white;padding:32px}h1{font-size:26px}table{border-collapse:collapse}td{border:1px solid #ddd;padding:8px}section{border-bottom:2px solid #ddd}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>'+esc(path.suffix[1:].upper())+'</h1>'+body
    render_html(content,target);register(directory,target,'preview.png')
    return dict(preview_name=target.name,preview_kind=kind)

def edit_image(source,path,operations):
    from PIL import Image,ImageEnhance,ImageOps,ImageFilter,ImageDraw,ImageFont
    Image.MAX_IMAGE_PIXELS=16000000
    if not isinstance(operations,list) or not 1<=len(operations)<=30:raise ValueError('Use 1..30 image operations')
    with Image.open(source) as original:im=ImageOps.exif_transpose(original).convert('RGBA')
    for op in operations:
        name=op['op']
        if name=='resize':
            w,h=int(op['width']),int(op['height'])
            if not 1<=w<=4096 or not 1<=h<=4096:raise ValueError('Resize dimensions must be 1..4096')
            im=im.resize((w,h),Image.Resampling.LANCZOS)
        elif name=='crop':
            box=op['box']
            if len(box)!=4 or not (0<=box[0]<box[2]<=im.width and 0<=box[1]<box[3]<=im.height):raise ValueError('Crop box is outside the image')
            im=im.crop(box)
        elif name=='rotate':im=im.rotate(float(op['degrees']),expand=True)
        elif name=='flip':im=ImageOps.mirror(im) if op.get('axis','horizontal')=='horizontal' else ImageOps.flip(im)
        elif name in ('brightness','contrast','color'):
            factor=float(op.get('factor',1))
            if not 0<=factor<=4:raise ValueError('Enhancement factor must be 0..4')
            im={'brightness':ImageEnhance.Brightness,'contrast':ImageEnhance.Contrast,'color':ImageEnhance.Color}[name](im).enhance(factor)
        elif name=='blur':
            radius=float(op.get('radius',2))
            if not 0<=radius<=30:raise ValueError('Blur radius must be 0..30')
            im=im.filter(ImageFilter.GaussianBlur(radius))
        elif name=='text':
            fontfile=Path('C:/Windows/Fonts/msyh.ttc')
            font=ImageFont.truetype(str(fontfile),size=max(8,min(200,int(op.get('size',24))))) if fontfile.exists() else ImageFont.load_default()
            ImageDraw.Draw(im).text((int(op.get('x',10)),int(op.get('y',10))),str(op['text'])[:1000],font=font,fill=op.get('color','#222222'))
        else:raise ValueError('Unknown image operation '+name)
        if im.width*im.height>16000000:raise ValueError('Output exceeds 16M pixels')
    if Path(path).suffix.lower() in ('.jpg','.jpeg'):im=im.convert('RGB')
    im.save(path)
    return dict(width=im.width,height=im.height,source_preserved=True)

def dispatch(method,args):
    if method=='preview':return preview(**args)
    if method=='inspect_document':return authoring.inspect(args['path'])
    if method=='edit_image':return edit_image(**args)
    directory=args.pop('directory')
    if method=='create_document':result=authoring.create(**args)
    elif method=='edit_document':result=authoring.edit(**args)
    else:raise ValueError('Unknown product operation')
    return dict(result,**preview(args['path'],directory))

def main():
    json.loads(sys.stdin.buffer.readline())
    for line in sys.stdin.buffer:
        request=json.loads(line)
        try:response=dict(result=dispatch(request['method'],request.get('params',{})))
        except Exception as exc:response=dict(error=dict(code=-32000,message=str(exc)[:1000]))
        print(json.dumps(dict(jsonrpc='2.0',id=request['id'],**response),ensure_ascii=False,default=str),flush=True)
if __name__=='__main__':main()
