"""An experiment owns one model process and preserves partial results."""
import json
import math
import sys
import time
import traceback
from pathlib import Path
from mana.serving.engines import with_engine
from mana.serving.service import result_metrics
from mana_engine.api import HarmonyStream,ThinkStream
from mana_engine.api import process_memory
from .adapters import fit_messages,likelihood,actual_execution
from .quality import score,aggregate
from .protocol import write_json,digest


def run(config, directory):
    directory=Path(directory)
    report=dict(schema_version=1,status='loading',protocol=config,rows=[],started_at=time.time())
    def save():
        report['quality']=aggregate(report['rows'])
        write_json(directory/'result.json',report)
    spec=dict(config['model'],ownership_path=str(directory/'ownership.json'))
    def execute(engine):
        report.update(status='running',execution=actual_execution(engine))
        save()
        for case in config['cases']:
            if case['kind']=='likelihood':
                messages,expected=None,None
            else:
                messages,expected=fit_messages(engine,case)
                write_json(directory/('prompt-'+digest(case['id'])[:16]+'.json'),messages)
            phases=[('warmup',i) for i in range(config['measurement']['warmups'])]
            phases += [('measured',i) for i in range(config['measurement']['repeats'])]
            for phase,repeat in phases:
                row=dict(case_id=case['id'],category=case['category'],kind=case['kind'],
                         phase=phase,repeat=repeat,status='running')
                report['rows'].append(row)
                save()
                start=time.perf_counter()
                try:
                    if case['kind']=='likelihood':
                        if not config['model']['capabilities']['likelihood']:
                            row.update(status='unsupported',reason='backend has no teacher-forced likelihood hook')
                        else:
                            row['likelihood']=likelihood(engine,case['text'])
                            row['status']='completed'
                    else:
                        stream=HarmonyStream(lambda e:None) if spec['family']=='gpt-oss' else ThinkStream(lambda e:None,engine.protocol_prefix(messages))
                        result=stream.finish(engine.generate(messages,case['max_tokens'],stream.feed))
                        metrics=result_metrics(result)
                        for key in ('ttft_ms','decode_tokens_per_second','expert_read_bytes'):
                            value=metrics.get(key)
                            if value is not None and (type(value) not in (int,float) or not math.isfinite(value) or value<0):
                                raise ValueError('non-finite or negative metric: '+key)
                        if result.get('logits_finite') is False:raise ValueError('non-finite generation logits')
                        if metrics['input_tokens']!=expected:raise ValueError('actual input token count differs from preflight')
                        if not 1<=metrics['output_tokens']<=case['max_tokens']:raise ValueError('invalid output token count')
                        ids=next((result[k] for k in ('generated_token_ids','generated_ids','output_ids','token_ids') if k in result),None)
                        if ids is not None and (len(ids)!=metrics['output_tokens'] or any(type(t) is not int or t<0 for t in ids)):
                            raise ValueError('invalid output token IDs')
                        row.update(status='completed',metrics=metrics,token_ids=ids,text=result['text'],
                                   reasoning_content=result.get('reasoning_content',''),
                                   messages_sha256=digest(messages),expected_input_tokens=expected,
                                   generation_wall_ms=(time.perf_counter()-start)*1000,
                                   raw_result=result)
                        if case.get('metric'):
                            row['quality']=score(result['text'],case['metric'],case['reference'])
                            if not result['text'].strip() and result.get('reasoning_content'):
                                row['quality']['reason']='no final answer within output budget'
                    row['process']=process_memory()
                    row['process_scope']='Python inference worker; excludes child processes'
                    child=getattr(getattr(engine,'model',None),'process',None)
                    if child is not None and hasattr(child,'_handle'):
                        row['native_process']=process_memory(int(child._handle))
                        row['native_process_scope']='native child only, excluding Python and WSL children'
                    elif child is not None and sys.platform.startswith('linux') and getattr(child,'pid',None):
                        row['native_process']=process_memory(child.pid)
                        row['native_process_scope']='native child process'
                except Exception as exc:
                    row.update(status='failed',error=repr(exc))
                    save()
                    raise
                finally:
                    row['wall_seconds']=time.perf_counter()-start
                    save()
                print(json.dumps({k:row.get(k) for k in ('case_id','phase','repeat','status','metrics','quality')},ensure_ascii=False),flush=True)
        report['status']='completed' if all(r['status']=='completed' for r in report['rows']) else 'incomplete'
    save()
    try:
        with_engine(spec,execute)
    except Exception as exc:
        report.update(status='failed',error=repr(exc))
        traceback.print_exc()
    finally:
        report['finished_at']=time.time()
        save()
    return 0 if report['status']=='completed' else 2


if __name__=='__main__':
    config=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    raise SystemExit(run(config,sys.argv[2]))
