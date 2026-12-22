"""Pinned GGML architecture import with original DeepSeek dense precision retained."""
import argparse,runpy,sys
from pathlib import Path

def main():
 parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--converter-source',required=True);parser.add_argument('--dense-only',action='store_true')
 options,remaining=parser.parse_known_args();root=Path(options.converter_source).resolve();sys.path.insert(0,str(root));sys.path.insert(0,str(root/'gguf-py'))
 import gguf
 from conversion.deepseek import DeepseekV4Model
 original=DeepseekV4Model.tensor_force_quant
 def precision(self,name,new_name,bid,n_dims):
  if name in self._dsv4_fp8_dequantized and n_dims>=2:return gguf.GGMLQuantizationType.BF16
  return original(self,name,new_name,bid,n_dims)
 DeepseekV4Model.tensor_force_quant=precision
 if options.dense_only:
  def omit_experts(self,bid,proj,tensor_key):
   return [f'layers.{bid}.ffn.experts.{eid}.{proj}.{suffix}' for eid in range(self.hparams['n_routed_experts']) for suffix in ('weight','scale')]
  DeepseekV4Model._write_mxfp4_expert_tensor=omit_experts
 sys.argv=[str(root/'convert_hf_to_gguf.py'),*remaining]
 runpy.run_path(sys.argv[0],run_name='__main__')
if __name__=='__main__':main()
