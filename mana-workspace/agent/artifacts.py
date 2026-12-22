"""Session outputs with a bounded, typed manifest and workspace-safe input resolution."""
import json
import mimetypes
import re
import shutil
import uuid
from pathlib import Path
from .storage import write_json,read_json
from .tools import WorkspaceTools

MIMES={'.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg','.webp':'image/webp',
 '.svg':'image/svg+xml','.pdf':'application/pdf','.docx':'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
 '.xlsx':'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
 '.pptx':'application/vnd.openxmlformats-officedocument.presentationml.presentation',
 '.txt':'text/plain','.md':'text/markdown','.csv':'text/csv','.json':'application/json','.html':'text/html','.zip':'application/zip'}
MAX_BYTES=32*1024**2

def valid_name(name):
    if not isinstance(name,str) or not re.fullmatch(r'[^<>:"/\\|?*\x00-\x1f]{1,180}',name) or Path(name).suffix.lower() not in MIMES:
        raise ValueError('Use a simple filename with a supported document/image/text extension')
    return Path(name).suffix.lower()

def folder(directory):
    guard=WorkspaceTools(directory,Path(directory)/'__guard__')
    target=guard.path('artifacts',directory=True);target.mkdir(exist_ok=True)
    return target

def reserve(directory,name):
    suffix=valid_name(name);root=folder(directory)
    if sum(p.stat().st_size for p in root.iterdir() if p.is_file())>256*1024**2:
        raise ValueError('Session output budget reached (256 MiB)')
    return root/('file-'+uuid.uuid4().hex+suffix)

def register(directory,target,name,**extra):
    target=Path(target);root=folder(directory)
    guarded=WorkspaceTools(directory,Path(directory)/'__guard__').path('artifacts/'+target.name)
    if target!=guarded or not target.is_file() or not 0<target.stat().st_size<=MAX_BYTES:
        raise ValueError('Invalid output location or size (1 byte..32 MiB)')
    suffix=valid_name(name)
    if target.suffix.lower()!=suffix:raise ValueError('Artifact extension mismatch')
    row=dict(name=target.name,display_name=name,mime_type=MIMES[suffix],bytes=target.stat().st_size,**extra)
    manifest=root/'manifest.json';rows=read_json(manifest) if manifest.exists() else []
    rows=[r for r in rows if r['name']!=row['name']]+[row]
    write_json(manifest,rows)
    return row

def metadata(directory,name):
    if not re.fullmatch(r'file-[0-9a-f]{32}\.[a-z0-9]+',name):raise ValueError('Unknown artifact')
    root=folder(directory);manifest=root/'manifest.json'
    rows=read_json(manifest) if manifest.is_file() else []
    row=next((r for r in rows if r['name']==name),None)
    if not row:raise ValueError('Artifact is not published')
    return row


class ArtifactTools:
    def _document_reference(self, path):
        # A model may copy the generated ID from an earlier tool result.
        # Never guess from a display name or search other attempts.
        if (re.fullmatch(r'file-[0-9a-f]{32}\.[a-z0-9]+',path)
                and any(item.get('name')==path for item in getattr(self,'artifacts',()))):
            if self.path(path).exists():
                raise ValueError('Ambiguous input. Use @artifact/'+path+' for the attachment or ./'+path+' for the workspace file.')
            return '@artifact/'+path
        return path

    def artifact_path(self,path):
        if not path.startswith('@artifact/'):return self.path(path)
        name=path[len('@artifact/'):]
        parts=name.split('/')
        if len(parts)==1:root=self.directory
        elif len(parts)==2 and re.fullmatch('[0-9a-f]{32}',parts[0]):
            root=next((Path(r) for r in [self.directory,*self.artifact_roots] if Path(r).name==parts[0]),None)
            if root is None:raise ValueError('Artifact attempt does not belong to this session')
            name=parts[1]
        else:raise ValueError('Invalid artifact reference')
        if not re.fullmatch(r'(?:file|svg|browser)-[0-9a-f]{32}\.[a-z0-9]+',name):raise ValueError('Invalid artifact name')
        target=WorkspaceTools(root,Path(root)/'__guard__').path('artifacts/'+name)
        if name.startswith('file-'):metadata(root,name)
        if not target.is_file() or target.stat().st_size>MAX_BYTES:raise ValueError('Artifact missing or too large')
        return target

    def _publish(self,target,name,*,supersedes=None,replace_named=False,**extra):
        row=register(self.directory,target,name,**extra)
        if not hasattr(self,'artifacts'):self.artifacts=[]
        if replace_named:
            self.artifacts[:] = [item for item in self.artifacts if item.get('display_name','').casefold()!=name.casefold()]
        elif supersedes:
            self.artifacts[:] = [item for item in self.artifacts if
                                 (item['name'],item.get('display_name')) != (supersedes,name)]
        self.artifacts.append(row)
        return dict(artifact=row)

    def export_file(self,path,name=''):
        path=self._document_reference(path)
        source=self.artifact_path(path)
        if path.startswith('@artifact/'):
            existing=next((item for item in getattr(self,'artifacts',[]) if item['name']==source.name),None)
            if existing and (not name or name==existing['display_name']):
                return dict(artifact=existing)
            if not name:
                name=metadata(source.parent.parent,source.name)['display_name'] if source.name.startswith('file-') else source.name
        display=name or source.name;target=reserve(self.directory,display)
        if not source.is_file() or source.stat().st_size>MAX_BYTES:raise ValueError('File missing or exceeds 32 MiB')
        with source.open('rb') as src,target.open('xb') as dst:shutil.copyfileobj(src,dst)
        try:
            preview=self._preview_output(target)
            return self._publish(target,display,supersedes=source.name if path.startswith('@artifact/') else None,**preview)
        except BaseException:target.unlink(missing_ok=True);raise

    def _product_call(self,method,**args):
        from .rpc import LineRPC
        client=LineRPC('mana.agent.product_worker',{},self.directory/('product-'+uuid.uuid4().hex+'.log'),
                       self._check,memory_limit_bytes=2*1024**3)
        try:return client.request(method,args,120)
        finally:client.close()

    def _preview_output(self,path):
        if path.suffix.lower() in ('.png','.jpg','.jpeg','.webp'):
            return dict(preview_name=path.name,preview_kind='image')
        if path.suffix.lower() not in ('.docx','.xlsx','.pptx','.pdf','.html','.txt','.md','.csv','.json'):return {}
        return self._product_call('preview',path=str(path),directory=str(self.directory))

    def create_document(self,name,spec_json):
        spec=json.loads(spec_json)
        if not isinstance(spec,dict):raise ValueError('spec_json must be an object')
        if name.casefold().endswith('.xlsx'):
            from .deliverables import verify_workbook_spec
            verify_workbook_spec(getattr(self,'delivery_task',''),name,spec)
        self._resolve_assets(spec)
        target=reserve(self.directory,name)
        try:
            result=self._product_call('create_document',path=str(target),spec=spec,directory=str(self.directory))
            return self._publish(target,name,replace_named=True,**result)
        except BaseException:target.unlink(missing_ok=True);raise

    def _resolve_assets(self,value):
        if isinstance(value,dict):
            if value.get('type')=='image' and 'path' in value:value['path']=str(self.artifact_path(value['path']))
            if value.get('image'):value['image']=str(self.artifact_path(value['image']))
            for child in value.values():self._resolve_assets(child)
        elif isinstance(value,list):
            for child in value:self._resolve_assets(child)

    def edit_document(self,path,operations_json,name=''):
        path=self._document_reference(path)
        source=self.artifact_path(path);operations=json.loads(operations_json)
        if not name and path.startswith('@artifact/') and source.name.startswith('file-'):
            name=metadata(source.parent.parent,source.name)['display_name']
        if not isinstance(operations,list) or not 1<=len(operations)<=100:raise ValueError('Use 1..100 edit operations')
        self._resolve_assets(operations)
        target=reserve(self.directory,name or ('edited'+source.suffix))
        if target.suffix.lower()!=source.suffix.lower():raise ValueError('Editing preserves document format')
        try:
            result=self._product_call('edit_document',source=str(source),path=str(target),operations=operations,directory=str(self.directory))
            return self._publish(target,name or ('edited'+source.suffix),
                                 supersedes=source.name if path.startswith('@artifact/') else None,**result)
        except BaseException:target.unlink(missing_ok=True);raise

    def inspect_document(self,path):
        return self._product_call('inspect_document',path=str(self.artifact_path(self._document_reference(path))))

    def preview_file(self,path):
        return self.export_file(path)

    def edit_image(self,path,operations_json,name='edited.png'):
        source=self.artifact_path(path);ops=json.loads(operations_json);target=reserve(self.directory,name)
        if target.suffix.lower() not in ('.png','.jpg','.jpeg','.webp'):raise ValueError('Choose PNG/JPEG/WebP output')
        try:
            result=self._product_call('edit_image',source=str(source),path=str(target),operations=ops)
            return self._publish(target,name,preview_name=target.name,**result)
        except BaseException:target.unlink(missing_ok=True);raise

    def read_artifact(self,path):
        target=self.artifact_path(self._document_reference(path))
        if target.suffix.lower() not in ('.svg','.txt','.md','.html','.json','.csv'):raise ValueError('Use read_document or understand_image for binary files')
        text=target.read_text(encoding='utf-8-sig')
        return dict(content=text[:32000],truncated=len(text)>32000)

    def view_image(self,path):
        from PIL import Image
        if not self.image_inputs or not path.startswith('@artifact/'):
            raise ValueError('Select a session image artifact and enable approved image input for the API model')
        source=self.artifact_path(path)
        if source.suffix.lower() not in ('.png','.jpg','.jpeg','.webp'):
            raise ValueError('Use a PNG, JPEG or WebP attachment')
        target=reserve(self.directory,'model-image.jpg')
        try:
            with Image.open(source) as picture:
                if picture.width*picture.height>16000000:
                    raise ValueError('Image input is limited to 16 megapixels')
                picture.thumbnail((1536,1536))
                picture.convert('RGB').save(target,format='JPEG',quality=85)
            artifact=self._publish(target,'model-image.jpg',preview_name=target.name,preview_kind='image')
            return dict(artifact,mana_image='@artifact/'+self.directory.name+'/'+target.name)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
