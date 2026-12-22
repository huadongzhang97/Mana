"""One model per isolated process; stdout is a JSON event protocol."""
import contextlib,json,os,sys,traceback
from pathlib import Path
from mana.serving.engines import with_engine
from mana.serving.context_window import WindowSession
from mana_engine.api import effort_options

def _exit_failed_cuda_worker(send):
    # Only the isolated model subprocess owns this CUDA context. Python
    # teardown can record events against the failed context and abort in
    # the allocator. Flush the first traceback and protocol event first.
    try:
        send(dict(event='fatal', code='cuda_context_failed',
                  message='CUDA 设备执行失败，当前模型进程已停止。请重新加载模型。'))
        sys.stderr.flush()
    finally:
        os._exit(70)


def main():
    protocol=sys.stdout
    def send(value):
        protocol.write(json.dumps(value,ensure_ascii=False,default=str)+'\n');protocol.flush()
    spec=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    def serve(engine, requests):
        efforts = tuple(getattr(engine, 'reasoning_efforts', ()))
        for body in requests:
            try:
                options = effort_options(body.get('reasoning_effort'), efforts)
                if body.get('command')=='tool_completion':
                    from mana.agent.adapters import AgentEngine
                    from mana.agent.openai_protocol import parse_completion
                    agent=AgentEngine(engine,spec['family'],**options)
                    from mana_engine.api import ToolCompletionStream, ThinkStream
                    visible=ToolCompletionStream(send)
                    feed=None
                    if body.get('stream') and agent.protocol not in ('json','harmony'):
                        feed=visible.feed
                        if agent.protocol=='native' and not options:
                            prefix=engine.protocol_prefix(body['messages'],tools=body['tools'])
                            feed=ThinkStream(lambda e:visible.feed(e['text']) if e['event']=='delta' else None,prefix).feed
                    progress=(lambda counts:send(dict(event='model_progress',progress=counts))) if body.get('stream') else None
                    generated=agent.generate_tools(body['messages'],body['max_tokens'],body['tools'],on_token=feed,on_progress=progress)
                    try:
                        result=parse_completion(generated,body['tools'])
                    except ValueError as exc:
                        from mana.serving.service import result_metrics
                        metrics=result_metrics(generated)
                        inputs,outputs=metrics['input_tokens'],metrics['output_tokens']
                        send(dict(event='request_error', code='invalid_tool_call', message=str(exc),
                                  usage=dict(prompt_tokens=inputs,completion_tokens=outputs,total_tokens=inputs+outputs)))
                        continue
                    result['streamed_chars']=visible.length
                    send(dict(event='result',result=result))
                    continue
                if body.get('command') in ('agent_generate','agent_count','agent_prepare'):
                    from mana.agent.adapters import AgentEngine
                    agent=AgentEngine(engine,spec['family'],body.get('protocol','auto'),**options)
                    if body['command']!='agent_generate':
                        send(dict(event='result',result=dict(input_tokens=agent.count_tools(body['messages'],body['tools']),
                                                           context_tokens=session.current)))
                    else:
                        result=agent.generate_tools(body['messages'],body['max_tokens'],body['tools'],
                            on_token=lambda text:send(dict(event='delta',text=text)),
                            on_progress=lambda data:send(dict(event='model_progress',progress=data)))
                        send(dict(event='result',result=result))
                    continue
                from mana_engine.api import HarmonyStream,ThinkStream
                stream=HarmonyStream(send) if spec['family']=='gpt-oss' else ThinkStream(send,engine.protocol_prefix(body['messages'],**options))
                result=stream.finish(engine.generate(body['messages'],body['max_tokens'],stream.feed,**options))
                send(dict(event='result',result=result))
            except ValueError as exc:send(dict(event='request_error',message=str(exc)))
            except Exception:
                traceback.print_exc()
                if getattr(getattr(engine, 'model', None), 'cuda_failed', False):
                    _exit_failed_cuda_worker(send)
                send(dict(event='fatal',message='执行器发生错误，请查看运行日志并重新加载模型。'))
                break
    try:
        send(dict(event='loading',stage='opening_model'))
        session=WindowSession(spec, map(json.loads,sys.stdin), send)
        with contextlib.redirect_stdout(sys.stderr):session.run(with_engine,serve)
    except Exception as exc:
        traceback.print_exc();send(dict(event='fatal',message=str(exc)))
if __name__=='__main__':main()
