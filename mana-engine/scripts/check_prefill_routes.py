"""Exercise the real target worker twice on the same cache history."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel


def sequence(args, control):
    draft = args.mtp or args.dspark
    options = {}
    if args.elastic:
        options['MANA_ENGINE41_ELASTIC_VICTIM_MIB'] = str(args.elastic)
    width = args.chunk
    model = NativeGGUFModel(args.model, context=max(1024, width*4+64), chunk=width,
        ram_gib=args.ram_gib, gpu_gib=args.gpu_gib, adaptive_ram=False, cpu_experts=0,
        expert_preload='off', timeout=900, execution_overrides=options or None,
        gpu_mode='layer' if args.split else 'single', mtp_model=args.mtp, dspark_model=args.dspark)
    result = []
    try:
        def run(phase, ids, count, mode, prefix=0):
            out = model.generate('', input_ids=ids, tokens=count, force_tokens=not draft,
                prefix_cache=bool(prefix), prefill_schedule=mode, verify_expert_copies=True,
                audit_logits=True, audit_rows=count)
            plan = out['joint_schedule']
            stats = plan['residency']
            data = Path(out['logit_audit_file']).read_bytes()
            produced = out['generated_ids']
            if not out['logits_finite'] or len(data)!=4*count*out['logit_vocab'] or len(produced)!=count:
                raise RuntimeError('incomplete outputs')
            if out['reused_prefix_tokens'] != prefix:
                raise RuntimeError('prefix missed or incorrectly sized')
            digest = hashlib.sha256(data).hexdigest()
            result.append((produced, digest))
            event = dict(phase=phase, mode=plan.get('mode',mode), prefix=prefix,
                tokens=produced, sha256=digest, profile=model.native_profile,
                victim=out['phase_transition'].get('victim_allocated_bytes',0),
                proposed=out.get('speculative',{}).get('proposed',0), **stats)
            print(json.dumps(event), flush=True)
            if phase=='seed' or control:
                if stats['loan_bytes']:
                    raise RuntimeError('reference borrowed a bank')
                return
            if not stats['weight_hits'] or not stats['loan_bytes']:
                raise RuntimeError('no payload reuse')
            if args.split:
                active = {x['cuda_device'] for x in stats['devices'] if x['weight_hits'] > 0}
                placed = model.gpu_cache_plan['devices']
                if len(active) < args.min_devices or len(active) != len(placed):
                    raise RuntimeError(f'expected reuse on each participating device: {active}, {placed}')
            if args.elastic and not event['victim']:
                raise RuntimeError('secondary bank not admitted, use a larger chunk')
            if draft and not event['proposed']:
                raise RuntimeError('no tokens proposed')
            if prefix or draft or args.tail:
                if not stats['streaming'] or stats['device_checkpoint_bytes']:
                    raise RuntimeError('unexpected graph replay')
            elif not stats['device_checkpoint_bytes']:
                raise RuntimeError('no device checkpoints')

        seed = [48+i%21 for i in range(width)] if args.prefix else []
        if seed:
            run('seed', seed, 1, 'none')
        ids = seed + [50+i%21 for i in range(width*2+args.tail)]
        reference = 'none' if draft or seed or args.tail else 'capacity'
        mode = reference if control else ('auto' if args.auto else 'reuse')
        run('reference' if control else 'request', ids, 4, mode, len(seed))
        if args.warm:
            warm_mode = 'capacity' if control and not (draft or args.tail) else mode
            run('warm-reference' if control else 'warm', ids, 4, warm_mode)
        return result
    finally:
        model.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',type=Path)
    p.add_argument('--chunk',type=int,default=64)
    p.add_argument('--ram-gib',type=float,default=4)
    p.add_argument('--gpu-gib',type=float,default=4)
    p.add_argument('--min-devices',type=int,default=2,
                   help='use 1 to check split code on a single physical CUDA device')
    p.add_argument('--prefix',action='store_true')
    p.add_argument('--auto',action='store_true')
    p.add_argument('--tail',type=int,default=0,choices=range(33))
    p.add_argument('--warm',action='store_true')
    route = p.add_mutually_exclusive_group()
    route.add_argument('--mtp',type=Path)
    route.add_argument('--dspark',type=Path)
    route.add_argument('--elastic',type=int)
    route.add_argument('--split',action='store_true')
    args = p.parse_args()
    if sequence(args, False) != sequence(args, True):
        sys.exit('token or logit mismatch against control')
    print('ROUTE_VERIFIED')
