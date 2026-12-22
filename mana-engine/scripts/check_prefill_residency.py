"""Cold, warm, and capacity-only regression on local weights. No downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel


def sequence(path, args, cases):
    length = args.chunks * args.chunk
    overrides = {'MANA_ENGINE_PREFILL_AHEAD':'1'} if args.read_ahead else {}
    overrides['MANA_ENGINE_PREFILL_SNAPSHOTS']=args.snapshots
    model = NativeGGUFModel(path, context=max(512, length+64), chunk=args.chunk,
                            execution_overrides=overrides or None,
                            ram_gib=args.ram_gib, gpu_gib=args.gpu_gib, adaptive_ram=False,
                            cpu_experts=args.cpu, expert_preload='off', timeout=900)
    outputs = []
    try:
        for phase, mode in cases:
            model.activation_bytes = 1 if phase == 'fallback' else model.plan['activation_budget_bytes']
            result = model.generate('', tokens=3, force_tokens=True, prefix_cache=False,
                                    input_ids=[48+i%21 for i in range(length)],
                                    teacher_ids=[55,56], prefill_schedule=mode,
                                    verify_expert_copies=True, audit_logits=True, audit_rows=3)
            plan = result['joint_schedule']
            stats = plan['residency']
            execution = plan.get('execution',{})
            raw = Path(result['logit_audit_file']).read_bytes()
            if (not result['logits_finite'] or len(raw)!=12*result['logit_vocab']
                    or len(result['generated_ids']) != 3):
                raise RuntimeError('incomplete or nonfinite result')
            digest = hashlib.sha256(raw).hexdigest()
            outputs.append((result['generated_ids'], digest))
            print(json.dumps(dict(profile=model.native_profile, phase=phase, mode=plan.get('mode'),
                                  tokens=outputs[-1][0], sha256=digest,
                                  cpu_experts=result.get('decode_cpu_experts'),
                                  ahead_bytes=plan['read_ahead']['queued_bytes'], execution=execution, **stats)),flush=True)
            if phase!='fallback':
                if execution['snapshot_policy']!=args.snapshots or execution['pinned_snapshot_live_bytes']:
                    raise RuntimeError('wrong snapshot policy or outstanding host slice')
                if execution['activation_peak_bytes']>execution['activation_budget_bytes']:
                    raise RuntimeError('checkpoint budget exceeded')
                if args.snapshots=='pageable' and execution['pinned_snapshot_peak_bytes']:
                    raise RuntimeError('pageable control used pinned snapshots')
                if args.snapshots=='pinned' and not execution['pinned_snapshot_peak_bytes']:
                    raise RuntimeError('pinned host path did not run')
            if phase=='fallback':
                if not plan.get('fallback_reason') or not plan.get('aborted_loan',{}).get('loan_bytes'):
                    raise RuntimeError('automatic capacity recovery was not exercised')
            elif mode!='capacity':
                if args.read_ahead and phase=='cold' and not plan['read_ahead']['queued_bytes']:
                    raise RuntimeError('no spare RAM or no next-group reads')
                if not stats['weight_hits'] or (bool(stats['device_checkpoint_bytes']) != (args.snapshots=='auto')):
                    raise RuntimeError('joint residency did not execute')
                if phase in ('warm','recovered') and stats['ownership']!='restore':
                    raise RuntimeError('warm lease not exercised')
            elif stats['loan_bytes']:
                raise RuntimeError('capacity control borrowed a bank')
        return outputs
    finally:
        model.close()


def check(path, args):
    print('Checking', path, flush=True)
    cases = [('cold',args.mode), ('warm',args.mode)]
    if args.fallback:
        cases.extend([('fallback','auto'),('recovered',args.mode)])
    if not args.cpu:
        cases.append(('reference','capacity'))
        outputs = sequence(path,args,cases)
        if any(output != outputs[0] for output in outputs[1:]):
            raise RuntimeError('output differs across ownership paths')
        return
    # An offloaded miss may move to the GPU on the next decode. Recreate
    # the same cache history on an independent worker for the control.
    outputs = sequence(path,args,cases)
    control = sequence(path,args,[('reference-'+phase,'capacity') for phase,_ in cases])
    for (phase,_), got, want in zip(cases,outputs,control):
        if got != want:
            raise RuntimeError('hybrid output differs from matched capacity control at '+phase)
    print('Hybrid cold/warm output hashes identical:', outputs[0]==outputs[1], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models',type=Path,nargs='+')
    parser.add_argument('--ram-gib',type=float,default=8)
    parser.add_argument('--gpu-gib',type=float,default=4)
    parser.add_argument('--chunk',type=int,default=64)
    parser.add_argument('--chunks',type=int,default=2,choices=range(2,5))
    parser.add_argument('--read-ahead',action='store_true',help='force and verify next-group reads')
    parser.add_argument('--fallback',action='store_true',help='inject a one-byte checkpoint limit and recover')
    parser.add_argument('--cpu',type=int,default=0)
    parser.add_argument('--mode',choices=('auto','reuse'),default='reuse')
    parser.add_argument('--snapshots',choices=('auto','pinned','pageable'),default='auto')
    options = parser.parse_args()
    failed = []
    for model_path in options.models:
        try:
            check(model_path, options)
        except Exception as error:
            failed.append(str(model_path))
            print(str(error),file=sys.stderr,flush=True)
    if failed:
        sys.exit('Failed: '+', '.join(failed))
