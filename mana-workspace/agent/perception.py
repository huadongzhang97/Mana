"""CPU-only OCR and image understanding. No remote code or implicit downloads."""
from pathlib import Path
import math
from .dependencies import optional_module

MAX_PIXELS=16_000_000
MAX_BYTES=32*1024*1024

def image_input(path):
    Image=optional_module('PIL.Image');Image.MAX_IMAGE_PIXELS=MAX_PIXELS
    path=Path(path)
    if not path.is_file() or path.stat().st_size>MAX_BYTES:raise ValueError('image missing or exceeds 32 MiB')
    if path.suffix.lower() not in ('.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'):raise ValueError('unsupported image format')
    with Image.open(path) as src:
        if src.width*src.height>MAX_PIXELS:raise ValueError('image exceeds 16 million pixels')
        image=optional_module('PIL.ImageOps').exif_transpose(src).convert('RGB')
    return image

class OCR:
    def __init__(self,threads):
        rapid=optional_module('rapidocr_onnxruntime')
        self.model=rapid.RapidOCR(intra_op_num_threads=threads,inter_op_num_threads=1,
                                  det_use_cuda=False,cls_use_cuda=False,rec_use_cuda=False)
    def image(self,image):
        import numpy as np
        # RapidOCR numpy input is BGR, PIL input above is RGB.
        rows,_=self.model(np.asarray(image)[:,:,::-1].copy())
        blocks=[];remaining=24000
        for box,text,score in (rows or [])[:512]:
            if not remaining:break
            text=text[:remaining];remaining-=len(text)
            blocks.append(dict(text=text,confidence=round(float(score),4),box=[[round(float(x),1),round(float(y),1)] for x,y in box]))
        return dict(width=image.width,height=image.height,text='\n'.join(b['text'] for b in blocks),
                    blocks=blocks,truncated=not remaining or len(rows or [])>512)
    def read(self,path,start=1,count=3):
        if type(start) is not int or start<1 or type(count) is not int or not 1<=count<=10:raise ValueError('start >= 1 and count 1..10 required')
        path=Path(path)
        if path.stat().st_size>MAX_BYTES:raise ValueError('OCR input exceeds 32 MiB')
        from contextlib import closing
        pages=[]
        if path.suffix.lower()=='.pdf':
            pdfium=optional_module('pypdfium2')
            with closing(pdfium.PdfDocument(str(path))) as doc:
                total=len(doc)
                if total>10000:raise ValueError('PDF has too many pages')
                for i in range(start-1,min(start-1+count,total)):
                    with closing(doc[i]) as page:
                        w,h=page.get_size()
                        if not math.isfinite(w*h) or w<=0 or h<=0:raise ValueError('invalid PDF page size')
                        scale=min(2,2048/max(w,h))
                        bitmap=page.render(scale=scale)
                        try:
                            image=bitmap.to_pil().convert('RGB')
                            pages.append(dict(page=i+1,**self.image(image)))
                        finally:bitmap.close()
        else:
            total=1
            if start==1:pages=[dict(page=1,**self.image(image_input(path)))]
        # Bound combined tool trace, including boxes.
        used=0;out=[]
        for page in pages:
            if used>=48000:break
            out.append(page);used+=len(page['text'])
        return dict(engine='RapidOCR/ONNX CPU',pages=out,total_pages=total,
                    next_start=start+len(out) if start+len(out)<=total else None,
                    note='OCR text and confidence are estimates. Boxes use rendered-image pixels; verify important values.')

class Vision:
    def __init__(self,path,threads):
        import os
        os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
        torch=optional_module('torch');torch.set_num_threads(threads)
        tf=optional_module('transformers')
        path=Path(path)
        if not (path/'model.safetensors').is_file():raise ValueError('vision model missing; run python scripts/setup_agent_models.py --only vision')
        self.processor=tf.AutoProcessor.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
        self.model=tf.AutoModelForImageTextToText.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,
            dtype=torch.float32,attn_implementation='eager').eval().to('cpu')
        self.torch=torch
    def describe(self,path,question):
        if not isinstance(question,str) or not question.strip() or len(question)>2000:raise ValueError('image question must contain 1..2000 characters')
        image=image_input(path);image.thumbnail((1024,1024))
        messages=[dict(role='user',content=[dict(type='image'),dict(type='text',text=question)])]
        prompt=self.processor.apply_chat_template(messages,add_generation_prompt=True)
        inputs=self.processor(text=prompt,images=[image],return_tensors='pt')
        with self.torch.inference_mode():output=self.model.generate(**inputs,max_new_tokens=96,do_sample=False,use_cache=True)
        text=self.processor.batch_decode(output[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0]
        return dict(engine='SmolVLM-256M local CPU',answer=text[:8000],width=image.width,height=image.height,
                    note='Auxiliary visual model output is fallible, especially fine text, counting and spatial detail. Use OCR for exact text.')
