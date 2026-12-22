"""Durable history recovery; uncertain side effects are never replayed automatically."""
import copy
import json
from pathlib import Path


def uncertain_effect(name, arguments, response, tools):
    """Stop a batch on an ambiguous mutation, even across a crash and resume."""
    if not response.get('outcome_unknown') or response.get('skipped') or response.get('approval_denied'):
        return False
    if name == 'mcp_call':
        servers = getattr(tools, 'extensions', {}).get('mcp_servers', {})
        server = servers.get(arguments.get('server'), {})
        return arguments.get('tool') not in server.get('read_only_tools', ())
    return name in {
        'exec_command', 'run_command', 'terminal_start', 'terminal_write',
        'replace_text', 'create_file', 'delete_file', 'create_sqlite_database',
        'browser_click', 'browser_upload', 'browser_press', 'browser_fill',
        'desktop_type', 'desktop_press', 'desktop_drag', 'desktop_click',
        'desktop_control', 'desktop_insert_json',
    }


def _covered_text(block, rows):
    """OCR fragments may split a readable line into columns. Keep independent text."""
    def canonical(text):
        return ''.join(c for c in text.casefold() if c.isalnum())
    if not isinstance(block.get('text'),str):
        return False
    text=canonical(block['text'])
    if not text or not all(type(block.get(k)) in (int,float) for k in ('x','y','width','height')):
        return False
    for row in rows:
        if (row['x']-3 <= block['x'] and row['y']-3 <= block['y']
                and block['x']+block['width'] <= row['x']+row['width']+3
                and block['y']+block['height'] <= row['y']+row['height']+3
                and text in canonical(row['label'])
                and all(c in row['label'] for c in block['text'] if c in '-+.,%:/')):
            return True
    return False


def desktop_model_view(view):
    rows = view.get('controls', [])
    compact = dict(view)
    text_view=view.get('visible_text') or {}
    blocks=text_view.get('blocks') or []
    # For static panels the accessibility provider already returns whole lines
    # with exact punctuation. Prefer them over fragmented OCR in the prompt.
    # The full input, screenshot and controls remain in the tool receipt.
    static = (3 <= len(rows) <= 200 and not view.get('controls_truncated')
              and not any(view.get(k) for k in ('save_picker','format_choices','focused_control'))
              and all(r.get('role') in ('Pane','Text','Label','Static') and r.get('label')
                      and isinstance(r['label'],str) and not r.get('actions') and not r.get('value')
                      and all(type(r.get(k)) in (int,float) for k in ('x','y','width','height'))
                      for r in rows))
    # OCR can disagree with otherwise complete, non-interactive labels. Keep
    # both readings in that case, but mark the label column for later recall.
    if static:
        compact['static_labels'] = True
    if static and blocks and len(blocks)<=200 and not text_view.get('truncated') and (
            not text_view.get('text') or text_view['text']=='\n'.join(str(b.get('text','')).strip() for b in blocks)
            ) and all(_covered_text(b,rows) for b in blocks):
        compact.pop('visible_text',None)
        compact['text_source']='accessibility_labels'
        blocks=[]
    if blocks and all(all(k in b for k in ('text','x','y','width','height')) for b in blocks):
        # Keep every observed line with its window-relative position. Sending
        # the same OCR string twice and five JSON keys per line wastes prefill.
        text=dict(text_view)
        if text.get('text')=='\n'.join(b['text'].strip() for b in blocks):
            text.pop('text')
        text['columns']=['text','x','y','width','height']
        text['blocks']=[[label,x,b['y'],width,b['height']] for b in blocks
                        for label,x,width in b.get('spans',[(b['text'],b['x'],b['width'])])]
        compact['visible_text']=text
    if len(rows) < 16 and not static:
        return compact
    # Keep clickable field IDs named by the dialog inspector even when the
    # accessibility provider exposes no programmatic action on that surface.
    picker = view.get('save_picker') or {}
    referenced = {picker.get('filename_control'), picker.get('confirm_control'),
                  (view.get('format_choices') or {}).get('control')}
    compact.pop('screen_digest',None)
    compact['control_columns'] = ['label','role','centre_x','centre_y','control_if_actionable','actions']
    compact['controls'] = [[r.get('label',''),r.get('role',''),
        r.get('x',0)+r.get('width',0)//2,r.get('y',0)+r.get('height',0)//2,
        r.get('control') if r.get('actions') or r.get('control') in referenced else None,
        r.get('actions',[])] for r in rows]
    for column in ('value', 'group_label', 'caret', 'disabled'):
        if any(column in row for row in rows):
            compact['control_columns'].append(column)
            for packed,row in zip(compact['controls'],rows):
                packed.append(row.get(column))
    return compact


def archive_desktop_views(messages):
    """Keep live controls on the latest view per window, and readable facts on older views."""
    seen = set()
    rows = list(messages)
    for index in range(len(rows) - 1, -1, -1):
        message = rows[index]
        if message.get('role') != 'tool' or not message.get('name','').startswith('desktop_'):
            continue
        try:
            result = json.loads(message['content'])
        except (KeyError, TypeError, ValueError):
            continue
        if not isinstance(result, dict) or not result.get('ok'):
            continue
        view = result.get('after') or result
        if not isinstance(view, dict) or not view.get('observation') or not view.get('window'):
            continue
        window = view['window']
        if window not in seen:
            seen.add(window)
            continue
        labels = []
        for control in view.get('controls', []):
            if isinstance(control, dict):
                label, value = control.get('label'), control.get('value')
            elif isinstance(control, list) and len(control) >= 6:
                label, value = control[0], control[6] if len(control) > 6 else None
            else:
                continue
            text = ' = '.join(str(v) for v in (label, value) if v is not None and v != '')
            if text:
                labels.append(text)
        ocr = view.get('visible_text') or {}
        facts = ocr.get('text') or '\n'.join(str(b[0]) for b in ocr.get('blocks',[]) if isinstance(b,list) and b)
        past = {k:view[k] for k in ('ok','window','title','path','artifact','text_found','controls_truncated',
                                     'focused_control','filled_field','vision_answer','text_matches','match_scope') if k in view}
        past.update(previous_view=True, labels=list(dict.fromkeys(labels)))
        if past.get('focused_control'):
            past['focused_control'] = {k:past['focused_control'][k] for k in ('label','role','value')
                                       if k in past['focused_control']}
        if past.get('filled_field'):
            past['filled_field'] = {k:past['filled_field'][k] for k in ('label','value','state')
                                    if k in past['filled_field']}
        if facts:
            past['text'] = facts
        if 'after' in result:
            result = dict(result, after=past)
        else:
            result = past
        rows[index] = dict(message, content=json.dumps(result,ensure_ascii=False,separators=(',',':')))
    return rows


def compact_repeated_desktop_facts(messages):
    # Keep one copy of identical observations in order. Each pointer refers to
    # actual facts still present after fitting this particular model context.
    rows=list(messages)
    previous = {}
    for index, message in enumerate(rows):
        if message.get('role')!='tool' or not message.get('name','').startswith('desktop_'):
            continue
        try:
            result=json.loads(message['content'])
        except (KeyError,TypeError,ValueError):
            continue
        if not isinstance(result,dict):
            continue
        view=result.get('after') or result
        if not isinstance(view,dict) or not view.get('previous_view'):
            continue
        changed=False
        for field in ('labels','text','filled_field'):
            if not view.get(field):
                continue
            key=(view['window'],field)
            last=previous.get(key)
            if last and view[field]==last[0]:
                view[field+'_unchanged_since']=last[1]
                del view[field]
                changed=True
            else:
                previous[key]=view[field],message['tool_call_id']
        if changed:
            rows[index]=dict(message,content=json.dumps(result,ensure_ascii=False,separators=(',',':')))
    return rows


def tool_message(call, response):
    name = call['function']['name']
    covered = False
    if (name in ('create_document','edit_document','export_file','preview_file') and response.get('ok')
            and isinstance(response.get('artifact'),dict) and response['artifact'].get('name')):
        # Present a usable path instead of an internal file ID. Keep the
        # original receipt and attachment manifest unchanged for the UI.
        item = response['artifact']
        ref = '@artifact/'+item['name']
        response = dict(response,artifact=dict(path=ref,display_name=item.get('display_name'),bytes=item.get('bytes')),
                        delivery='Already attached to this task. Do not export it again. Use the exact @artifact/ path for inspection or edits.')
    if name.startswith('desktop_'):
        if response.get('after'):
            view = response['after']
            dialogs = [w for w in view.get('related_windows', ())
                       if w.get('focused') and w.get('window') and w['window'] != view.get('window')]
            if len(dialogs) == 1:
                # The parent image and controls can stay unchanged behind a modal.
                # Only a fresh, independently authorized observation of the child
                # can supply usable input coordinates. Keep the original audit receipt.
                covered = True
                response = dict(response, after=dict(
                    window=view.get('window'), title=view.get('title'), focused_dialog=dialogs[0],
                    next_tool=dict(name='desktop_observe', arguments=dict(window=dialogs[0]['window']))),
                    inspection='A dialog owns keyboard focus. Observe its window before sending input.')
                response.pop('mana_image',None)
                if response.get('model_image_status'):
                    response['model_image_status'] = 'background_covered'
            else:
                response = dict(response,after=desktop_model_view(view))
        else:
            response = desktop_model_view(response)
    message = dict(role='tool',tool_call_id=call['id'],name=name,
                   content=json.dumps(response,ensure_ascii=False,separators=(',',':')) if name.startswith('desktop_')
                   else json.dumps(response,ensure_ascii=False))
    if name == 'view_image' and response.get('ok') and response.get('mana_image'):
        message['mana_image'] = response['mana_image']
    if name.startswith('desktop_') and response.get('model_image_status'):
        message['mana_image_boundary'] = True
        if not covered and response.get('model_image_status') == 'attached' and response.get('mana_image'):
            message['mana_image'] = response['mana_image']
    return message


def recover_history(directory):
    directory=Path(directory)
    checkpoint=directory/'checkpoint.json'
    if checkpoint.exists():
        value=json.loads(checkpoint.read_text(encoding='utf-8'))
        messages=value['messages']
    else:
        value={}
        if (directory/'messages.json').exists():
            messages=json.loads((directory/'messages.json').read_text(encoding='utf-8'))
        else:
            config=json.loads((directory/'resolved.json').read_text(encoding='utf-8'))
            messages=[dict(role='system',content=''),dict(role='user',content=config['task'])]
    messages=copy.deepcopy(messages)
    # Rebuild result associations for the last incomplete assistant batch.
    for index in range(len(messages)-1,-1,-1):
        m=messages[index]
        if m['role']=='assistant' and m.get('tool_calls'):
            present={x.get('tool_call_id') for x in messages[index+1:] if x['role']=='tool'}
            for call in m['tool_calls']:
                if call['id'] in present:continue
                path=directory/'calls'/(call['id']+'.json')
                receipt=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
                committed = (receipt.get('status')=='completed' and isinstance(receipt.get('result'),dict)
                             and receipt.get('call',call)==call)
                response=receipt['result'] if committed else dict(ok=False,outcome_unknown=path.exists(),
                    error='Previous attempt interrupted. This call may or may not have executed. '
                          'Inspect current files/results before retrying. Commands are never replayed automatically.')
                # A cancellation in the approval dialog precedes dispatch. Match
                # both identities, never just the latest interaction's status.
                interaction=directory/'interaction.json'
                if receipt.get('status')=='started' and receipt.get('call')==call and interaction.is_file():
                    question=json.loads(interaction.read_text(encoding='utf-8'))
                    payload=question.get('payload') or {}
                    if (question.get('kind')=='approval' and question.get('status')=='cancelled'
                            and payload.get('call_id')==call['id']
                            and payload.get('tool')==call['function']['name']
                            and payload.get('arguments')==call['function']['arguments']):
                        response=dict(ok=False,skipped=True,
                            error='Cancelled while waiting for approval. No operation was sent. A fresh approval is required.')
                # Receipt persistence precedes the checkpoint. Reconcile the missing
                # evidence into the next attempt, without executing the call again.
                if path.exists() and not response.get('skipped'):
                    value.setdefault('_recovered_calls', []).append((call, response))
                messages.append(tool_message(call,response))
            break
        if m['role']=='user':break
    # Guidance is durably queued before delivery. A crash between dequeue and
    # checkpoint must not lose the user's correction or replay tool operations.
    delivered={m.get('mana_guidance_id') for m in messages if m.get('mana_guidance_id')}
    for path in sorted((directory/'guidance').glob('*.json'),key=lambda p:p.stat().st_mtime):
        row=json.loads(path.read_text(encoding='utf-8'))
        ident=row.get('id',path.stem)
        if ident not in delivered:
            # Legacy entries have no ID in checkpoints; avoid duplicating their text.
            if 'id' not in row and any(m.get('role')=='user' and m.get('content')==row['text'] for m in messages):continue
            messages.append(dict(role='user',content=row['text'],mana_guidance_id=ident))
            delivered.add(ident)
    return messages,value

