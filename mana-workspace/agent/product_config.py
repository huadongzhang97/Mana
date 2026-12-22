"""Operator-owned configuration for web search, authoring and image providers."""
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
from pathlib import Path
from .advanced_config import secure_url,env_name
from mana.layout import PROJECT_ROOT

def options(raw,base=None):
    search=raw.get('search',None)
    if search is True:search={}
    if search is not None and search is not False:
        if not isinstance(search,dict) or set(search)-{'provider','url','api_key_env'}:raise ValueError('Invalid search configuration')
        provider=search.get('provider','bing')
        if provider not in ('bing','searxng','brave'):raise ValueError('Unknown search provider')
        search=dict(provider=provider,**{k:v for k,v in search.items() if k!='provider'})
        if provider=='searxng':secure_url(search.get('url'))
        if 'api_key_env' in search:env_name(search['api_key_env'])
    else:search=None
    images=raw.get('images',None)
    if images is True:images={}
    if images is not None and images is not False:
        if not isinstance(images,dict) or set(images)-{'provider','model_path','url','api_key_env','model','device','steps','guidance_scale','timeout_seconds'}:
            raise ValueError('Invalid image provider configuration')
        provider=images.get('provider','diffusers')
        if provider not in ('diffusers','images-api'):raise ValueError('Unknown image provider')
        images=dict(images,provider=provider)
        if provider=='diffusers':
            path=Path(images.get('model_path',project_path('.agent-models/image-generation')))
            images['model_path']=str((Path(base or PROJECT_ROOT)/path).resolve()) if not path.is_absolute() else str(path.resolve())
            device=images.get('device','cpu')
            if device not in ('cpu','cuda','auto'):raise ValueError('image device must be cpu/cuda/auto')
            images['device']=device
        else:
            secure_url(images.get('url'));env_name(images.get('api_key_env'))
            if not images.get('model'):raise ValueError('Image API model is required')
        steps=images.get('steps',15);timeout=images.get('timeout_seconds',600)
        if type(steps) is not int or not 1<=steps<=50:raise ValueError('image steps must be 1..50')
        if type(timeout) is not int or not 10<=timeout<=1200:raise ValueError('image timeout must be 10..1200')
        guidance=images.get('guidance_scale',7.5)
        if type(guidance) not in (int,float) or not 0<=guidance<=20:raise ValueError('guidance scale must be 0..20')
        images.update(steps=steps,timeout_seconds=timeout,guidance_scale=guidance)
    else:images=None
    return dict(search=search,images=images)
