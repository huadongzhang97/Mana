"""Original BF16 latent rows in pinned RAM, selected by device-side indices."""
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes,hashlib,json
from pathlib import Path

class GlmLatentKernels:
    def __init__(self, torch):
        self.torch=torch
        path=native_artifact_path('build/hf/glm_latent.dll')
        if not path.exists():raise RuntimeError('run python scripts/build_glm.py for RAM latent KV')
        manifest=path.with_name('glm_latent_manifest.json')
        try:
            hashes=json.loads(manifest.read_text())
            names=('native/hf/glm_latent.cu','scripts/build_glm.py','build/hf/glm_latent.dll')
            if any(hashes.get(name)!=hashlib.sha256(native_artifact_path(name).read_bytes()).hexdigest() for name in names):
                raise ValueError('stale GLM latent library')
        except (OSError,ValueError,TypeError):
            raise RuntimeError('rebuild RAM latent KV: python scripts/build_glm.py') from None
        self.dll=ctypes.CDLL(str(path))
        p,i=ctypes.c_void_p,ctypes.c_int
        self.dll.glm_latent_store.argtypes=[p,p,i,i,i,i,p]
        self.dll.glm_latent_gather.argtypes=[p,p,p,i,i,i,p]
        self.dll.glm_latent_store.restype=self.dll.glm_latent_gather.restype=i

    def check_bank(self, bank):
        if bank.device.type!='cpu' or not bank.is_pinned() or not bank.is_contiguous() or bank.ndim!=2 or bank.dtype!=self.torch.bfloat16:
            raise ValueError('GLM RAM latent bank must be pinned contiguous BF16 matrix')

    def store(self, bank, value, position):
        self.check_bank(bank)
        if (not value.is_cuda or value.ndim!=2 or value.dtype!=bank.dtype or value.shape[1]!=bank.shape[1]
                or not value.is_contiguous() or position<0 or position+len(value)>len(bank)):
            raise ValueError('invalid GLM latent write')
        with self.torch.cuda.device(value.device):
            code=self.dll.glm_latent_store(bank.data_ptr(),value.data_ptr(),position,len(value),bank.shape[1],len(bank),self.torch.cuda.current_stream().cuda_stream)
            if code:raise RuntimeError('GLM latent store failed: %d'%code)

    def gather(self, bank, rows):
        self.check_bank(bank)
        if not rows.is_cuda or rows.dtype!=self.torch.int64 or rows.ndim!=1 or not rows.is_contiguous() or not rows.numel():
            raise ValueError('GLM latent indices must be a nonempty contiguous CUDA int64 vector')
        with self.torch.cuda.device(rows.device):
            out=self.torch.empty((len(rows),bank.shape[1]),device=rows.device,dtype=bank.dtype)
            code=self.dll.glm_latent_gather(bank.data_ptr(),rows.data_ptr(),out.data_ptr(),len(rows),bank.shape[1],len(bank),self.torch.cuda.current_stream().cuda_stream)
            if code:raise RuntimeError('GLM latent gather failed: %d'%code)
        return out


def ram_latent_bytes(config,context):
    c=config.get('text_config',config)
    return c['layer_types'].count('deepseek_sparse_attention')*int(context)*int(c['kv_lora_rank'])*2
