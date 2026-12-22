"""Static SVG attachments: validated source, isolated rendering, immutable receipts."""
import math
import re
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

NS = 'http://www.w3.org/2000/svg'
MAX_BYTES = 256 * 1024
TAGS = set('svg g defs title desc path rect circle ellipse line polyline polygon text tspan linearGradient radialGradient stop clipPath mask pattern'.split())
ATTRS = set('id x y x1 y1 x2 y2 cx cy r rx ry dx dy width height viewBox preserveAspectRatio d points transform fill fill-opacity fill-rule stroke stroke-width stroke-opacity stroke-linecap stroke-linejoin stroke-miterlimit stroke-dasharray stroke-dashoffset opacity font-family font-size font-weight font-style text-anchor dominant-baseline alignment-baseline letter-spacing word-spacing textLength lengthAdjust gradientUnits gradientTransform spreadMethod offset stop-color stop-opacity fx fy fr clip-path clip-rule clipPathUnits mask maskUnits maskContentUnits patternUnits patternContentUnits patternTransform vector-effect paint-order role aria-label'.split())
STYLE = set('fill fill-opacity fill-rule stroke stroke-width stroke-opacity stroke-linecap stroke-linejoin stroke-miterlimit stroke-dasharray stroke-dashoffset opacity font-family font-size font-weight font-style text-anchor dominant-baseline letter-spacing word-spacing stop-color stop-opacity'.split())


def validate_svg(source):
    if not isinstance(source, str) or not 0 < len(source.encode('utf-8')) <= MAX_BYTES:
        raise ValueError('SVG must contain 1 byte..256 KiB')
    if re.search(r'<!DOCTYPE|<!ENTITY', source, re.I):
        raise ValueError('SVG DTDs and entities are not supported')
    try:root = ET.fromstring(source)
    except ET.ParseError as exc:raise ValueError('Invalid SVG XML: ' + str(exc))
    if root.tag not in ('svg', '{'+NS+'}svg'):raise ValueError('Root must be svg')
    ids = set();refs = set();edges = {};count = 0
    def walk(element, depth, ancestors):
        nonlocal count
        count += 1
        if count > 2000 or depth > 32:raise ValueError('SVG exceeds 2000 elements or 32 levels')
        tag = element.tag
        if tag.startswith('{'+NS+'}'):tag = tag[len(NS)+2:]
        if tag not in TAGS:raise ValueError('Unsupported SVG element: ' + tag)
        element.tag = tag
        ident = element.get('id')
        if ident:
            if not re.fullmatch(r'[A-Za-z_][\w.-]{0,79}', ident) or ident in ids:
                raise ValueError('SVG IDs must be unique simple identifiers')
            ids.add(ident);ancestors = ancestors + [ident]
        for key, value in element.attrib.items():
            if key == 'style':
                for declaration in value.split(';'):
                    if not declaration.strip():continue
                    if ':' not in declaration or declaration.split(':',1)[0].strip() not in STYLE:
                        raise ValueError('Use simple SVG presentation attributes instead of this style')
            elif key not in ATTRS:raise ValueError('Unsupported SVG attribute: ' + key)
            if re.search(r'[\\<>@]|/\*|expression\s*\(|(?:https?|data|file|javascript):', value, re.I):
                raise ValueError('External or active SVG content is not supported')
            for match in re.finditer(r'url\s*\(([^)]*)\)', value, re.I):
                target = match.group(1).strip().strip('\'"')
                if not re.fullmatch(r'#[A-Za-z_][\w.-]{0,79}',target):
                    raise ValueError('SVG references must be local IDs')
                target=target[1:];refs.add(target)
                for owner in ancestors:edges.setdefault(owner,set()).add(target)
            if re.search(r'url\s*\(', re.sub(r'url\s*\([^)]*\)','',value,flags=re.I), re.I):
                raise ValueError('Malformed SVG reference')
        for child in element:walk(child,depth+1,ancestors)
    walk(root,0,[])
    if refs - ids:raise ValueError('SVG references missing IDs')
    seen=set();visiting=set()
    def visit(key):
        if key in visiting:raise ValueError('Cyclic SVG references are not supported')
        if len(visiting)>=32:raise ValueError('SVG reference chains may contain at most 32 elements')
        if key in seen:return
        visiting.add(key)
        for target in edges.get(key,()):visit(target)
        visiting.remove(key);seen.add(key)
    for key in ids:visit(key)
    box=root.get('viewBox')
    if box:
        try:values=[float(x) for x in re.split(r'[\s,]+',box.strip())]
        except ValueError:raise ValueError('Invalid SVG viewBox')
        if len(values)!=4 or not all(math.isfinite(v) for v in values) or min(values[2:])<=0:
            raise ValueError('Invalid SVG viewBox')
    else:values=[0,0,800,600]
    def dimension(key,default):
        raw=root.get(key,str(default))
        if not re.fullmatch(r'\d+(?:\.\d+)?(?:px)?',raw):raise ValueError('SVG dimensions must be numeric pixels; use a viewBox for scaling')
        value=float(raw.removesuffix('px'))
        if not 1<=value<=2048:raise ValueError('SVG dimensions must be 1..2048 pixels')
        return int(math.ceil(value))
    width=dimension('width',values[2]);height=dimension('height',values[3])
    root.set('width',str(width));root.set('height',str(height));root.set('xmlns',NS)
    # Re-serialization discards processing instructions and comments.
    return ET.tostring(root,encoding='unicode'),width,height


class SVGTools:
    def create_svg(self,name,svg):
        if not isinstance(name,str) or not re.fullmatch(r'[^<>:"/\\|?*\x00-\x1f]{1,100}\.svg',name,re.I):
            raise ValueError('name must be a simple filename ending in .svg')
        source,width,height=validate_svg(svg)
        from .tools import WorkspaceTools
        from .rpc import LineRPC
        guard=WorkspaceTools(self.directory,self.directory/'__guard__')
        folder=guard.path('artifacts',directory=True);folder.mkdir(exist_ok=True)
        if sum(p.stat().st_size for p in folder.iterdir() if p.is_file())>64*1024*1024:
            raise ValueError('This attempt has reached its 64 MiB artifact budget')
        base='svg-'+uuid.uuid4().hex
        target=guard.path('artifacts/'+base+'.svg');preview=guard.path('artifacts/'+base+'.png')
        self._check()
        try:
            with target.open('x',encoding='utf-8') as stream:stream.write(source)
            # Every render has its own process tree, deadline and memory ceiling.
            with_renderer=LineRPC('mana.agent.svg_worker',{},self.directory/(base+'.log'),
                                  self._check,memory_limit_bytes=2*1024**3)
            try:with_renderer.request('render',dict(source=source,path=str(preview)),40)
            except TimeoutError:raise ValueError('SVG preview timed out; simplify the drawing and retry')
            finally:with_renderer.close()
            self._check()
        except BaseException:
            target.unlink(missing_ok=True);preview.unlink(missing_ok=True)
            raise
        artifact=dict(name=target.name,preview_name=preview.name,mime_type='image/svg+xml',
                      display_name=name,width=width,height=height,bytes=target.stat().st_size)
        if not hasattr(self,'artifacts'):self.artifacts=[]
        self.artifacts.append(artifact)
        return dict(artifact=artifact,validated=True,rendered=True,
                    note='Saved as a downloadable session attachment; workspace unchanged. A rendered preview confirms rendering, not artistic quality.')

    def preview_svg(self,path):
        from .tools import WorkspaceTools
        if path.startswith('@artifact/'):
            name=path[len('@artifact/'):]
            if not re.fullmatch(r'svg-[0-9a-f]{32}\.svg',name):raise ValueError('Unknown SVG artifact')
            guard=WorkspaceTools(self.directory,self.directory/'__guard__')
            target=guard.path('artifacts/'+name)
            if target.stat().st_size>MAX_BYTES:raise ValueError('SVG too large')
            validate_svg(target.read_text(encoding='utf-8-sig'))
            preview=guard.path('artifacts/'+name[:-4]+'.png')
            if preview.is_file():
                with preview.open('rb') as stream:magic=stream.read(8)
                if magic!=b'\x89PNG\r\n\x1a\n':raise ValueError('Invalid SVG preview')
                artifact=next((a for a in getattr(self,'artifacts',[]) if a['name']==name),None)
                if artifact:return dict(artifact=artifact,validated=True,rendered=True,reused=True)
        else:target=self.path(path)
        if target.suffix.lower()!='.svg' or target.stat().st_size>MAX_BYTES:
            raise ValueError('Expected an SVG file of at most 256 KiB')
        return self.create_svg(target.name,target.read_text(encoding='utf-8-sig'))
