"""Small, checkable facts extracted from complete tool readbacks."""
from datetime import datetime
import json
import re


def approved_record(task, receipt):
    """Resolve an explicit current-approved lookup on a fully read timestamped ledger."""
    if not (re.search(r'latest|current|newest|当前|最新', task, re.I)
            and re.search(r'approved|获准|已批准', task, re.I)):
        return None
    if receipt.get('truncated') or receipt.get('start_line') != 1:
        return None
    path = receipt.get('path','').lower()
    if not path.endswith(('.jsonl','.json')):
        return None
    try:
        contents = receipt['content']
        records = ([json.loads(line) for line in contents.splitlines() if line.strip()]
                   if path.endswith('.jsonl') else json.loads(contents))
        if not isinstance(records,list) or not 1 <= len(records) <= 1000 or not all(isinstance(r,dict) for r in records):
            return None
        approved = [r for r in records if str(r.get('status','')).casefold() == 'approved']
        if not approved:
            return None
        column = next((k for k in ('approved_at','timestamp','at','date') if all(k in r for r in approved)), None)
        if not column:
            return None
        times = [r[column] for r in approved]
        if all(isinstance(v,str) for v in times):
            times = [datetime.fromisoformat(v.replace('Z','+00:00')) for v in times]
        elif not all(type(v) in (int,float) for v in times):
            return None
        best = max(times)
        if times.count(best) != 1:
            return None
        winner = approved[times.index(best)]
        if len(json.dumps(winner)) > 1024:
            return None
        stale = {v for r in records for key,v in r.items() if key not in ('status',column) and
                 isinstance(v,str) and 4<=len(v)<=100 and v not in winner.values()}
        return dict(row=winner, other_values=sorted(stale)[:100])
    except (TypeError, KeyError, ValueError, OverflowError):
        return None


def transcript_line(view):
    # Only use complete, chronological single-day transcripts with explicit sender delimiters.
    labels = [r.get('label','') for r in view.get('controls',[]) if not r.get('label_truncated')]
    rows = []
    for label in labels:
        entries = re.findall(r'(?m)^\s*((?:[01]\d|2[0-3]):[0-5]\d)\s+([^:\n]{1,64}):\s*([^\r\n]+)',label)
        if len(entries)>=2 and all(a[0]<=b[0] for a,b in zip(entries,entries[1:])):
            rows.append(entries[-1])
    return rows[0] if rows and all(r==rows[0] for r in rows) else None


def confirmation_codes(view):
    text = view.get('visible_text') or {}
    if 'verified_codes' in text:
        return set(text['verified_codes'])
    evidence = '\n'.join((text.get('text',''),text.get('accessibility_text','')))
    prefix=r'(?:confirmation\s*(?:code|id)|confirmed|receipt\s*(?:code|id)|确认码|验证码)'
    if re.search(prefix,evidence,re.I):
        literal = set(re.findall(r'(?im)'+prefix+r'[ \t:：#-]+([a-z0-9][a-z0-9_-]{2,63})[.!。]?\s*$',evidence))
        return literal | {b['labelled_identifier'] for b in text.get('blocks',[]) if b.get('labelled_identifier')}
    return {v for v in re.findall(r'\b[A-Z0-9][A-Z0-9_-]{3,63}\b',evidence)
            if any(c.isdigit() for c in v)}
