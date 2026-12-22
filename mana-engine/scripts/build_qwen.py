"""Build Mana Engine's Qwen specialization from the project and pinned GGML."""
from pathlib import Path
import importlib.util,argparse

def build(arch=None,jobs=8,routed_experts=10):
    path=Path(__file__).with_name('build_deepseek41.py')
    spec=importlib.util.spec_from_file_location('mana_engine_product_builder',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.build(arch,jobs,profile={10:'qwen',8:'qwen8'}[routed_experts])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--arch',default=None);p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--routed-experts',type=int,choices=(8,10),default=10)
    a=p.parse_args();build(a.arch,a.jobs,a.routed_experts)
