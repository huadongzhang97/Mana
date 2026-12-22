"""Replaceable local Diffusers or Images API provider; produces PNG attachments."""
import base64
import io
import json
import os
from pathlib import Path
import sys

def image_bytes(raw,path):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS=16000000
    if len(raw)>32*1024**2:raise ValueError('Image response exceeds 32 MiB')
    with Image.open(io.BytesIO(raw)) as im:
        im.convert('RGB').save(path)
        return dict(width=im.width,height=im.height)

def remote(config,args):
    import requests
    url=config['url'].rstrip('/')
    headers={}
    key=os.environ.get(config.get('api_key_env',''))
    if config.get('api_key_env') and not key:raise ValueError('Image API credential is not configured')
    if key:headers['Authorization']='Bearer '+key
    fields=dict(model=config['model'],prompt=args['prompt'],n=1,size='%dx%d'%(args['width'],args['height']),response_format='b64_json')
    if args.get('source'):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS=16000000
        payload=io.BytesIO()
        with Image.open(args['source']) as source:source.convert('RGB').save(payload,format='PNG')
        response=requests.post(url+'/images/edits',data=fields,files={'image':('image.png',payload.getvalue(),'image/png')},
            headers=headers,timeout=config['timeout_seconds'],allow_redirects=False,stream=True)
    else:response=requests.post(url+'/images/generations',json=fields,headers=headers,timeout=config['timeout_seconds'],allow_redirects=False,stream=True)
    if response.status_code!=200:
        code=response.status_code;response.close();raise ValueError('Image provider returned HTTP '+str(code))
    chunks=[];size=0
    try:
        for chunk in response.iter_content(65536):
            size+=len(chunk)
            if size>48*1024**2:raise ValueError('Image provider response too large')
            chunks.append(chunk)
    finally:response.close()
    values=json.loads(b''.join(chunks)).get('data',[])
    if not values:raise ValueError('Image API returned no images')
    first=values[0]
    if first.get('b64_json'):raw=base64.b64decode(first['b64_json'],validate=True)
    elif first.get('url'):
        from .public_web import get
        raw=get(first['url'],32*1024**2)['body']
    else:raise ValueError('Expected image data or public download URL')
    return dict(image_bytes(raw,args['path']),provider='images-api',model=config['model'])

def local(config,args):
    import torch
    from diffusers import AutoPipelineForText2Image,AutoPipelineForImage2Image
    from PIL import Image
    torch.set_num_threads(8)
    device=config.get('device','cpu')
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise ValueError('This project tools environment has CPU-only torch; install CUDA torch here or choose CPU')
    cls=AutoPipelineForImage2Image if args.get('source') else AutoPipelineForText2Image
    pipe=cls.from_pretrained(config['model_path'],torch_dtype=torch.float16 if device=='cuda' else torch.float32,
                            local_files_only=True,use_safetensors=True)
    pipe=pipe.to(device);pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing();pipe.enable_vae_slicing()
    params=dict(prompt=args['prompt'],num_inference_steps=config['steps'],guidance_scale=config['guidance_scale'],
                generator=torch.Generator(device=device).manual_seed(args.get('seed',0)))
    if args.get('source'):
        with Image.open(args['source']) as im:params['image']=im.convert('RGB').resize((args['width'],args['height']))
        params['strength']=args.get('strength',.65)
    else:params.update(width=args['width'],height=args['height'])
    with torch.inference_mode():result=pipe(**params)
    if getattr(result,'nsfw_content_detected',None) and any(result.nsfw_content_detected):raise ValueError('Image provider declined this output')
    result.images[0].save(args['path'])
    return dict(width=result.images[0].width,height=result.images[0].height,provider='diffusers',
                model=Path(config['model_path']).name,device=device,seed=args.get('seed',0))

def main():
    config=json.loads(sys.stdin.buffer.readline())
    for line in sys.stdin.buffer:
        request=json.loads(line)
        try:
            args=request['params'];result=local(config,args) if config['provider']=='diffusers' else remote(config,args)
            response=dict(result=result)
        except Exception as exc:response=dict(error=dict(code=-32000,message=str(exc)[:800]))
        print(json.dumps(dict(jsonrpc='2.0',id=request['id'],**response),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
