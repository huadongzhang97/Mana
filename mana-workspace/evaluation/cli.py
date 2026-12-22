"""Stable CLI entry points for the shared protocol."""
import json
from .protocol import load_protocol,write_json


def add_commands(commands):
    p=commands.add_parser('plan',help='validate and resolve a versioned experiment without loading weights')
    p.add_argument('--config',required=True);p.add_argument('--output')
    p=commands.add_parser('run',help='run quality and performance cases through production engines')
    p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('check',help='run a protocol and automatically gate it against a frozen baseline')
    p.add_argument('--config',required=True);p.add_argument('--baseline',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('matrix',help='run protocol files serially; retain independent model failures')
    p.add_argument('--configs',nargs='+',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('compare',help='quality/executor/performance regression gates')
    p.add_argument('--baseline',required=True);p.add_argument('--candidate',required=True);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=('regression','executor','quantization'),default='regression')


def run_command(args):
    if args.command=='plan':
        value=load_protocol(args.config)
        if args.output:
            from pathlib import Path
            if Path(args.output).exists():raise ValueError('output already exists')
            write_json(args.output,value)
        print(json.dumps(value,ensure_ascii=False,indent=2))
        return 0
    if args.command=='matrix':
        from pathlib import Path
        from .runner import run
        # Validate all inputs before starting any expensive model.
        for path in args.configs:load_protocol(path)
        folder=Path(args.output);folder.mkdir(parents=True,exist_ok=False)
        results=[]
        for index,path in enumerate(args.configs):
            target=folder/(str(index)+'-'+Path(path).stem)
            try:code=run(path,target);row=dict(config=path,output=str(target),exit_code=code)
            except Exception as exc:row=dict(config=path,output=str(target),exit_code=2,error=repr(exc))
            results.append(row);write_json(folder/'matrix.json',results)
        return 0 if all(r['exit_code']==0 for r in results) else 2
    if args.command=='check':
        from pathlib import Path
        from .runner import run
        from .compare import compare_paths,load_run
        load_run(args.baseline)
        code=run(args.config,args.output)
        if code:
            write_json(Path(args.output)/'comparison.json',dict(status='not_comparable',reason='candidate execution incomplete'))
            return code
        return compare_paths(args.baseline,args.output,Path(args.output)/'comparison.json','regression')
    if args.command=='run':
        from .runner import run
        return run(args.config,args.output)
    from .compare import compare_paths
    return compare_paths(args.baseline,args.candidate,args.output,args.mode)
