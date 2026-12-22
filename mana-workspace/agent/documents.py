"""Bounded text extraction and source-grounded lexical retrieval. No macros execute."""
import math
from pathlib import Path
import re
import zipfile
import xml.etree.ElementTree as ET
from .dependencies import optional_module

MAX_BYTES=32*1024*1024
MAX_TEXT=2*1024*1024


def _xml(archive,name):
    return ET.fromstring(archive.read(name))


def _texts(node):
    return ' '.join(n.text or '' for n in node.iter() if n.tag.rsplit('}',1)[-1]=='t')


def units(path):
    path=Path(path)
    if path.stat().st_size>MAX_BYTES:raise ValueError('document exceeds 32 MiB')
    suffix=path.suffix.lower()
    if suffix=='.pdf':
        pdf=optional_module('pypdf').PdfReader(str(path))
        if pdf.is_encrypted:raise ValueError('encrypted PDF is unsupported')
        if len(pdf.pages)>10000:raise ValueError('PDF has too many pages')
        return 'page',[(i+1,lambda page=page:(page.extract_text() or '')) for i,page in enumerate(pdf.pages)]
    if suffix in ('.docx','.pptx','.xlsx'):
        with zipfile.ZipFile(path) as z:
            infos=z.infolist()
            if len(infos)>4096 or sum(i.file_size for i in infos)>64*1024*1024 or any(i.file_size>20*1024*1024 for i in infos):
                raise ValueError('expanded document exceeds limits')
            if suffix=='.docx':
                root=_xml(z,'word/document.xml')
                text=[_texts(n) for n in root.iter() if n.tag.rsplit('}',1)[-1]=='p']
                rows=[(i//40+1,'\n'.join(text[i:i+40])) for i in range(0,len(text),40)]
                kind='paragraph-group'
            elif suffix=='.pptx':
                names=sorted((n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)),
                             key=lambda n:int(re.search(r'(\d+)\.xml',n)[1]))
                rows=[(i+1,_texts(_xml(z,n))) for i,n in enumerate(names)];kind='slide'
            else:
                shared=[]
                if 'xl/sharedStrings.xml' in z.namelist():
                    shared=[_texts(n) for n in _xml(z,'xl/sharedStrings.xml')]
                rows=[]
                names=sorted((n for n in z.namelist() if re.fullmatch(r'xl/worksheets/sheet\d+\.xml',n)),key=lambda n:int(re.search(r'(\d+)\.xml',n)[1]))
                for number,name in enumerate(names,1):
                    cells=[]
                    for node in _xml(z,name).iter():
                        if node.tag.rsplit('}',1)[-1]!='c':continue
                        values=[n.text or '' for n in node if n.tag.rsplit('}',1)[-1]=='v']
                        value=values[0] if values else _texts(node)
                        if node.get('t')=='s':
                            index=int(value)
                            if not 0<=index<len(shared):raise ValueError('invalid shared string')
                            value=shared[index]
                        formulas=[n.text or '' for n in node if n.tag.rsplit('}',1)[-1]=='f']
                        cells.append(node.get('r','')+': '+value+(' [formula: '+formulas[0]+']' if formulas else ''))
                    rows.append((number,'\n'.join(cells)))
                kind='sheet'
        if sum(len(text) for _,text in rows)>MAX_TEXT:raise ValueError('document text exceeds 2 MiB')
        return kind,[(i,lambda text=text:text) for i,text in rows]
    if suffix in ('.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'):
        Image=optional_module('PIL.Image')
        with Image.open(path) as im:
            text='Image %s, %d x %d pixels. This text-only engine cannot interpret image pixels; provide OCR text or an image-capable MCP tool.'%(im.format,*im.size)
        return 'image-metadata',[(1,lambda:text)]
    text=path.read_text(encoding='utf-8-sig')
    if len(text)>MAX_TEXT:raise ValueError('document text exceeds 2 MiB')
    rows=[text[i:i+4000] for i in range(0,len(text),4000)] or ['']
    return 'text-block',[(i+1,lambda text=text:text) for i,text in enumerate(rows)]


def read_document(path,start=1,count=5):
    if type(start) is not int or start<1 or type(count) is not int or not 1<=count<=20:raise ValueError('start >= 1; count must be 1..20')
    kind,rows=units(path);out=[];remaining=24000
    for index,get in rows[start-1:start-1+count]:
        text=get()
        original=len(text);text=text[:remaining];remaining-=len(text)
        out.append(dict(unit=index,text=text,truncated=len(text)<original))
        if not remaining:break
    return dict(unit_kind=kind,total_units=len(rows),units=out,
                next_start=start+len(out) if start+len(out)<=len(rows) else None,
                note='Extracted text only. Scanned PDFs need OCR. Layout, charts and images are not interpreted.')


def terms(text):
    return re.findall(r'[a-z0-9_]+|[\u3400-\u9fff]{1,2}',text.lower())


def search_documents(paths,query,limit=8):
    if not query.strip() or type(limit) is not int or not 1<=limit<=20:raise ValueError('query required; limit must be 1..20')
    wanted=set(terms(query));candidates=[];errors=[];scanned=0
    for display,path in paths:
        try:
            kind,rows=units(path)
            for index,get in rows[:100]:
                text=get()[:MAX_TEXT]
                for offset in range(0,len(text),1000):
                    chunk=text[max(0,offset-150):offset+1000];tokens=terms(chunk)
                    hits=sum(min(3,tokens.count(t)) for t in wanted)
                    if hits:candidates.append(dict(path=display,unit_kind=kind,unit=index,excerpt=chunk,
                        score=round(hits/math.sqrt(max(1,len(tokens))),5)))
            scanned+=1
        except (ValueError,OSError,UnicodeError,zipfile.BadZipFile,ET.ParseError) as exc:
            errors.append(dict(path=display,error=str(exc)[:200]))
    return dict(method='lexical-source-retrieval',scanned_files=scanned,
                matches=sorted(candidates,key=lambda r:(-r['score'],r['path'],r['unit']))[:limit],errors=errors[:20])
