"""File-backed questions and approvals; survives browser disconnections."""
import json
from pathlib import Path
import time
import uuid
import threading
from collections import deque
from .storage import read_json, write_json
from .activity import tool_action,tool_outcome,short


class Interrupted(Exception):pass

class ActiveTimeExpired(Interrupted):pass

def timeout_message(seconds, activity, task, mode='total'):
    chinese=any('\u3400'<=c<='\u9fff' for c in task)
    step=activity.get('step')
    stage=activity.get('stage')
    phase=activity.get('phase')
    prefix=(f'任务达到 {seconds} 秒有效执行时限' if chinese else f'Task reached its {seconds}-second active time limit')
    if mode == 'idle':
        prefix=(f'任务连续 {seconds} 秒没有新的执行进展' if chinese else f'No new execution progress for {seconds} active seconds')
    parts=[]
    if isinstance(step,int):parts.append(f'第 {step} 步' if chinese else f'step {step}')
    if phase in ('prefill','target-prefill'):
        parts.append('正在处理模型输入' if chinese else 'processing model input')
        done,total=activity.get('completed_tokens'),activity.get('input_tokens')
        if isinstance(done,int) and isinstance(total,int) and 0<=done<=total:
            parts.append(f'{done}/{total} tokens')
    elif stage in ('model_start','model_progress'):
        parts.append('模型推理中' if chinese else 'model inference')
    elif stage=='tool_start' and isinstance(activity.get('tool'),str):
        parts.append(activity['tool'])
    return prefix+('（'+'，'.join(parts)+'）' if chinese and parts else (' ('+', '.join(parts)+')' if parts else ''))+('。' if chinese else '.')


class ExecutionClock:
    """Measure active execution separately from a blocking operator interaction."""
    def __init__(self):
        self.lock=threading.Lock()
        self.started=time.monotonic()
        self.paused=None
        self.waited=0.
        self.last_progress=0.
        self.counters={}

    def waiting(self, enabled):
        with self.lock:
            now=time.monotonic()
            if enabled and self.paused is None:
                self.paused=now
            elif not enabled and self.paused is not None:
                self.waited+=now-self.paused
                self.paused=None

    def _seconds(self):
        now=time.monotonic()
        waited=self.waited+(now-self.paused if self.paused is not None else 0.)
        return now-self.started-waited,waited

    def seconds(self):
        with self.lock:
            return self._seconds()

    def remaining(self, config):
        with self.lock:
            elapsed=self._seconds()[0]
            if config.get('timeout_mode')=='idle':
                elapsed-=self.last_progress
            return config['timeout']-elapsed

    def observe(self, row, source='main'):
        """Advance only on work evidence. Replayed counters and status polls do not count."""
        kind=row['event']
        with self.lock:
            if kind in ('model_start','context_summary_start'):
                self.counters[source]={}
                return
            if kind=='model_progress':
                counters=self.counters.setdefault(source,{})
                key='completed_tokens' if row.get('phase') in ('prefill','target-prefill') else 'received_characters'
                value=row.get(key)
                if type(value) is not int or value<=counters.get(key,0):
                    return
                counters[key]=value
            elif kind=='delta':
                if not row.get('text'):
                    return
            elif kind=='tool_result':
                result=row.get('result') or {}
                if (result.get('ok') is False or result.get('skipped') or result.get('unchanged_attempts')
                        or result.get('exit_code') not in (None,0)):
                    return
            elif kind not in ('model_result','context_summary_result','context_compacted','verification_result','user_message'):
                return
            self.last_progress=self._seconds()[0]


def answered_questions(directory):
    rows = []
    for pattern in ('interactions/*.json','subagents/*/interactions/*.json'):
        for path in directory.glob(pattern):
            q = read_json(path)
            if q.get('kind') != 'question':continue
            decision = q.get('answer')
            if decision is None:
                receipt = path.parent.parent/'answers'/path.name
                if not receipt.is_file():continue
                decision = read_json(receipt)
            if decision.get('answer'):
                rows.append(dict(id=q['id'],question=q['payload']['question'],answer=decision['answer'],
                                 time=decision.get('time',q.get('created_at',0))))
    return sorted(rows,key=lambda q:(q['time'],q['id']))


class Control:
    def __init__(self,directory,emit=None):
        self.directory=Path(directory);self.emit=emit
        self.device_mode=None
        self.device_revision=0
        self.device_recheck=None
        self.inbox=deque();self.inbox_lock=threading.Lock()
        self.accepting_guidance = True
        self.activity = {}
        self.window_targets = {}
        self.last_action = None
        self.current_plan_step = ''
        self.clock=None

    def track_activity(self, row):
        kind = row['event']
        if kind=='user_message':
            self.last_action=None
            self.current_plan_step=''
        if kind in ('context_summary_start','context_summary_result','context_usage','model_start','model_progress',
                    'tool_start','tool_result','verification_start','output_retry','protocol_error'):
            activity = dict(stage=kind,step=row.get('step'))
            if kind=='tool_start':
                activity.update(tool_action(row['call'],self.window_targets))
            if kind=='tool_result':
                action={k:self.activity[k] for k in ('tool','target','read_text') if k in self.activity}
                action['tool']=row['name']
                self.last_action=tool_outcome(action,row.get('result',{}),self.window_targets)
                activity.update(self.last_action)
                if row['name']=='update_plan' and self.last_action['ok']:
                    self.current_plan_step=next((short(s.get('step')) for s in row['result'].get('steps',[])
                                                if s.get('status')=='in_progress'),'')
            if kind=='model_start':
                self.model_started_at=row.get('time',time.time())
                activity['started_at']=self.model_started_at
            if kind=='model_progress':
                activity.update(phase=row.get('phase','generating'),characters=row.get('received_characters',0))
                if activity['phase'] in ('prefill','target-prefill'):
                    activity.update(completed_tokens=row['completed_tokens'],input_tokens=row['input_tokens'],
                                    started_at=getattr(self,'model_started_at',row.get('time',time.time())))
                if row.get('tool'):activity['tool']=row['tool']
            if kind=='output_retry':activity['reason']=row.get('reason')
            if kind=='verification_start':activity['target']=short(row.get('name'))
            if self.last_action and kind not in ('tool_start','tool_result'):activity['previous']=self.last_action
            if self.current_plan_step:activity['plan_step']=self.current_plan_step
            self.activity=activity

    def queue_message(self,text,message_id=None):
        if not isinstance(text,str) or not text.strip() or len(text)>8000:raise ValueError('Message must be 1..8000 characters')
        identifier = uuid.UUID(str(message_id)).hex if message_id is not None else uuid.uuid4().hex
        path = self.directory/'guidance'/(identifier+'.json')
        with self.inbox_lock:
            if message_id is not None and path.is_file():
                if json.loads(path.read_text(encoding='utf8'))['text'] != text:
                    raise ValueError('This message ID was already used.')
                return dict(queued=True)
            if not self.accepting_guidance:
                raise ValueError('Task has finished; send a follow-up message')
            if len(self.inbox)>=8:raise ValueError('Pending message queue is full')
            row=dict(id=identifier,text=text,created_at=time.time())
            write_json(path,row)
            self.inbox.append(row)
        return dict(queued=True)

    def seal_if_empty(self):
        with self.inbox_lock:
            if self.inbox:
                return False
            self.accepting_guidance = False
            return True

    def drain_message_records(self):
        with self.inbox_lock:values=list(self.inbox);self.inbox.clear()
        return values

    def drain_messages(self):
        return [row['text'] for row in self.drain_message_records()]

    def check(self):
        if (self.directory/'cancel.request').exists():
            if getattr(self,'timeout_error',None):raise ActiveTimeExpired(self.timeout_error)
            raise Interrupted('Task was cancelled.')

    def interact(self,kind,payload):
        identifier=uuid.uuid4().hex
        question=dict(id=identifier,kind=kind,payload=payload,status='pending',created_at=time.time())
        write_json(self.directory/'interaction.json',question)
        write_json(self.directory/'interactions'/(identifier+'.json'),question)
        if self.emit:self.emit(dict(event='interaction',**question))
        response=self.directory/'answers'/(identifier+'.json')
        if self.clock:self.clock.waiting(True)
        try:
            while not response.exists():
                self.check()
                tool=payload.get('tool','')
                if kind=='approval' and tool.startswith(('desktop_','browser_')) and self.device_recheck and not self.device_recheck(tool,payload.get('arguments')):
                    try:
                        answer(self.directory,identifier,True)
                    except (FileExistsError,ValueError):
                        pass
                time.sleep(.2)
        except Interrupted:
            question.update(status='cancelled')
            write_json(self.directory/'interaction.json',question)
            write_json(self.directory/'interactions'/(identifier+'.json'),question)
            raise
        finally:
            if self.clock:self.clock.waiting(False)
        decision=json.loads(response.read_text(encoding='utf-8'))
        question.update(status='answered',answer=decision)
        write_json(self.directory/'interaction.json',question)
        write_json(self.directory/'interactions'/(identifier+'.json'),question)
        return decision


def answer(directory,identifier,approved=None,text='',grant_family=None):
    directory=Path(directory)
    pending=json.loads((directory/'interaction.json').read_text(encoding='utf-8'))
    if pending['id']!=identifier or pending['status']!='pending':raise ValueError('question is no longer pending')
    if pending['kind']=='approval' and type(approved) is not bool:raise ValueError('approval must be a boolean')
    if not isinstance(text,str) or len(text)>16000:raise ValueError('invalid answer')
    value=dict(approved=approved is True,answer=text,time=time.time())
    if grant_family is not None:
        if approved is not True or grant_family not in ('desktop','browser') or pending['payload'].get('grant_family')!=grant_family:
            raise ValueError('Invalid device approval scope')
        value['grant_family']=grant_family
    target=directory/'answers'/(identifier+'.json')
    target.parent.mkdir(exist_ok=True)
    write_json(target,value,exclusive=True)
    return value
