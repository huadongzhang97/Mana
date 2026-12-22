"""Read text from the client-area PNG already captured by desktop_observe."""
import csv
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from .desktop_accessibility import desktop_helper_environment


def chinese_interface(controls, title, fallback):
    """Prefer the observed application's UI language over the conversation language."""
    labels = [row.get('label','') for row in controls
              if row.get('role') in ('MenuItem','Button','CheckBox','TabItem','RadioButton')]
    if any(re.search(r'[\u3400-\u9fff]',label) for label in labels):
        return True
    if sum(bool(re.search(r'[A-Za-z]{3,}',label)) for label in labels)>=3:
        return False
    return bool(fallback or re.search(r'[\u3400-\u9fff]',title))


def windows_ocr(capture, chinese):
    shell = Path(os.environ['SystemRoot']) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    script = Path(__file__).with_name('desktop_ocr.ps1')
    response = subprocess.run(
        [str(shell), '-NoProfile', '-NonInteractive', '-Command', script.read_text('utf-8')],
        input=json.dumps(dict(path=str(capture.resolve()), chinese=chinese)).encode('ascii')+b'\n',
        capture_output=True, timeout=10, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
    data = json.loads(response.stdout)
    return data['lines'], data['language']


@lru_cache(maxsize=4)
def tesseract_languages(executable, tessdata):
    reply = subprocess.run([executable, '--list-langs'], env=desktop_helper_environment(),
                           capture_output=True, timeout=3, check=True, encoding='utf-8')
    return set(reply.stdout.splitlines()[1:])


def linux_ocr(capture, chinese):
    executable = shutil.which('tesseract')
    if executable is None:
        return [], None
    installed = tesseract_languages(executable, os.environ.get('TESSDATA_PREFIX'))
    preferred = ('chi_sim', 'chi_tra', 'eng') if chinese else ('eng',)
    language = '+'.join(code for code in preferred if code in installed)
    if not language:
        return [], None
    reply = subprocess.run([executable, str(capture.resolve()), 'stdout', '-l', language,
                            '--psm', '11', 'tsv'], env=desktop_helper_environment(),
                           capture_output=True, timeout=10, check=True, encoding='utf-8')
    lines = {}
    for row in csv.DictReader(reply.stdout.splitlines(), delimiter='\t', quoting=csv.QUOTE_NONE):
        text = (row.get('text') or '').strip()
        if row.get('level') != '5' or not text:
            continue
        key = tuple(row[column] for column in ('page_num', 'block_num', 'par_num', 'line_num'))
        left, top, width, height = (int(row[column]) for column in ('left', 'top', 'width', 'height'))
        if left >= 0 and top >= 0 and width > 0 and height > 0:
            lines.setdefault(key, []).append((text, left, top, left + width, top + height))
    blocks = []
    for words in lines.values():
        text, left, top, right, bottom = zip(*words)
        x, y = min(left), min(top)
        blocks.append(dict(text=' '.join(text), x=x, y=y, width=max(right)-x, height=max(bottom)-y,
                           words=[dict(text=t,x=l,right=r) for t,l,_,r,_ in words]))
    return sorted(blocks, key=lambda block: (block['y'], block['x'])), language


_CODE_LABEL = re.compile(r'(?:confirmed|confirmation(?:\s+(?:code|id))?|receipt\s+(?:code|id)|确认码|验证码)\s*[:：#]?', re.I)


def _ocr_span_text(words, height):
    """Keep column/Latin word spaces while rejoining adjacent Han glyphs."""
    text = words[0]['text']
    for previous, word in zip(words, words[1:]):
        joined = (re.search(r'[\u3400-\u9fff]$', previous['text'])
                  and re.match(r'[\u3400-\u9fff]', word['text'])
                  and word['x'] - previous['right'] <= height * .45)
        text += ('' if joined else ' ') + word['text']
    return text


def labelled_identifier(block, words):
    """Join an OCR-inserted space only when the ink gap is smaller than a word space."""
    for i in range(1, min(5, len(words))):
        label = ' '.join(w['text'] for w in words[:i])
        if not _CODE_LABEL.fullmatch(label):
            continue
        tail = words[i:]
        if not all(re.fullmatch(r'[A-Za-z0-9_-]+', w['text']) for w in tail):
            continue
        code = ''.join(w['text'] for w in tail)
        if not (3 <= len(code) <= 64 and any(c.isdigit() for c in code)):
            continue
        word_gap = tail[0]['x'] - words[i-1]['right']
        limit = min(block['height'] * .39, word_gap * .76)
        if all(b['x'] - a['right'] <= limit for a,b in zip(tail,tail[1:])):
            return code
    return None


def verify_identifiers(path, controls, first, chinese, first_detailed=False):
    """Require corroboration before providing a pixel-derived confirmation identifier."""
    from .evidence import confirmation_codes
    from PIL import Image, ImageOps
    labelled = [b for b in first.get('blocks', []) if _CODE_LABEL.search(b['text'])]
    if not labelled:
        return []
    second = visible_text(path,controls,chinese=chinese,detailed=not first_detailed)
    a, b = (confirmation_codes(dict(visible_text=v)) for v in (first, second))
    if a == b and a:
        return sorted(a)
    # When Windows OCR disagrees across scales, use a second local decoder if installed.
    # Crop just the labelled line. Preserve case and spacing; never infer a missing glyph.
    executable=shutil.which('tesseract')
    if not executable or not (a or b):
        return []
    confirmed = a & b
    try:
        with Image.open(path) as image, tempfile.TemporaryDirectory() as folder:
            for line in labelled[:3]:
                x,y,w,h = (line[k] for k in ('x','y','width','height'))
                box=(max(0,x-5),max(0,y-5),min(image.width,x+w+5),min(image.height,y+h+5))
                if box[2]<=box[0] or box[3]<=box[1] or (box[2]-box[0])*(box[3]-box[1])>250000:
                    continue
                crop=ImageOps.expand(image.crop(box).convert('L'),border=8,fill=255)
                png=Path(folder)/'line.png'
                crop.resize((crop.width*3,crop.height*3),Image.Resampling.LANCZOS).save(png)
                result=subprocess.run([executable,str(png),'stdout','-l','eng','--psm','7'],
                    capture_output=True,encoding='utf-8',timeout=3,check=True,env=desktop_helper_environment(),
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                confirmed |= confirmation_codes(dict(visible_text=dict(text=result.stdout))) & (a | b)
    except (OSError,ValueError,subprocess.SubprocessError):
        pass
    return sorted(confirmed)


def visible_text(path, controls, chinese=False, prefer_accessibility=False, detailed=False, *, popup=False):
    labels = [c['label'] for c in controls if c.get('label', '').strip() and
              (c.get('role', '').lower() in ('text', 'document', 'paragraph', 'static')
               or '\n' in c['label'])]
    blocks = []
    language = None
    ocr = windows_ocr if os.name == 'nt' else linux_ocr if sys.platform.startswith('linux') else None
    if ocr is not None and path is not None and not (prefer_accessibility and labels):
        temporary = None
        scale_x = scale_y = 1
        try:
            capture = path
            if detailed:
                from PIL import Image
                with Image.open(path) as original:
                    # Narrow popup menus often use small glyphs with no
                    # accessible labels. Keep returned boxes in client pixels.
                    requested = 3 if popup else (2 if max(original.size)<1000 else 1.6)
                    factor = min(requested, 2400 / max(original.size))
                    if factor > 1.05:
                        size = tuple(round(value * factor) for value in original.size)
                        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as file:
                            temporary = Path(file.name)
                        original.resize(size, Image.Resampling.LANCZOS).save(temporary)
                        scale_x, scale_y = size[0] / original.width, size[1] / original.height
                        capture = temporary
            blocks, language = ocr(capture, chinese)
            for block in blocks:
                words=block.pop('words', [])
                candidate = labelled_identifier(block, words)
                if candidate:
                    block['labelled_identifier'] = candidate
                # OCR can join adjacent tabs, giving one misleading click
                # position for several controls. Retain the visual gaps.
                segments=[]
                for word in words:
                    if not segments or word['x']-segments[-1][-1]['right'] > max(9,block['height']*.9):
                        segments.append([])
                    segments[-1].append(word)
                if words and language and language.lower().startswith(('zh','chi')):
                    rendered = '  '.join(_ocr_span_text(part,block['height']) for part in segments)
                    if ''.join(rendered.split()) == ''.join(block['text'].split()):
                        block['text'] = rendered
                if len(segments)>1:
                    block['spans']=[[_ocr_span_text(part,block['height']),round(part[0]['x']/scale_x),
                                     round((part[-1]['right']-part[0]['x'])/scale_x)] for part in segments]
                for key in ('x', 'width'):
                    block[key] = round(block[key] / scale_x)
                for key in ('y', 'height'):
                    block[key] = round(block[key] / scale_y)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError):
            pass
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    lines = [block['text'] for block in blocks]
    source = 'window_ocr' if lines else 'accessibility' if labels else 'unavailable'
    text = '\n'.join(line.strip() for line in (lines or labels) if line.strip())
    def bounded(value):
        return value if len(value)<=6000 else value[:2950]+'\n[...]\n'+value[-2950:]
    result = dict(source=source, text=bounded(text), truncated=len(text)>6000 or
                  any(c.get('label_truncated') for c in controls),
                  language=language)
    if blocks:
        # Pixel boxes refer to the same PNG and origin as desktop_click.
        result['blocks'] = [dict(block, text=block['text'][:160]) for block in blocks]
    if lines and labels:
        result['accessibility_text'] = bounded('\n'.join(labels))
    return result
