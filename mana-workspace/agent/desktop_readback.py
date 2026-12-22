"""Structure visible table cells and numeric status text from the authorized frame."""
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path


def _ocr(image):
    from .window_text import windows_ocr, linux_ocr
    read = windows_ocr if os.name == 'nt' else linux_ocr
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'readback.png'
        image.save(path)
        return read(path, False)[0]


def _edges(image, vertical):
    from PIL import Image, ImageChops
    shift, size = ((1, 0), (image.width, 1)) if vertical else ((0, 1), (1, image.height))
    delta = ImageChops.difference(image, ImageChops.offset(image, *shift))
    coverage = delta.point(lambda v: 255 if v > 15 else 0).resize(size, Image.Resampling.BOX)
    values = coverage.tobytes()
    return [i for i, v in enumerate(values) if i > 1 and v >= 135 and values[i-1] < 135]


def _regular_lines(edges, minimum, maximum):
    best = []
    for start, y in enumerate(edges[:-1]):
        stride = edges[start+1]-y
        if not minimum <= stride <= maximum:
            continue
        run = [y]
        for z in edges[start+1:]:
            if abs(z-run[-1]-stride) > 1:
                break
            run.append(z)
        if len(run) > len(best):
            best = run
        if len(best) >= len(edges)-start:
            break
    return best


def _grid(im, field):
    """Only label a uniform grid when two independent column markers agree."""
    from PIL import Image
    xs = _regular_lines(_edges(im, True), 35, 320)[:13]
    ys = _regular_lines(_edges(im, False), 12, 65)[:65]
    if len(xs) < 4 or len(ys) < 5:
        return
    rows = ys[1]-ys[0]
    top = max(0, ys[0]-rows)
    # Leave whitespace around individual cells so touching labels and neighbouring
    # numeric columns don't merge. Never sample outside the current viewport.
    total = len(xs)-1
    tiles = []
    for left,right in zip(xs,xs[1:]):
        cells = [im.crop((left+3, y+2, right-2, y2-1))
                 for y,y2 in zip(ys,ys[1:])]
        filled = [i for i,c in enumerate(cells) if c.getextrema()[1]-c.getextrema()[0]>70]
        tiles.append((left,right,cells,filled))
    populated = [i for i,(_,_,_,filled) in enumerate(tiles) if filled]
    if not populated:
        return
    width = max(b-a for a,b in zip(xs,xs[1:]))+40
    height = rows+20
    scale = 2
    total = min(total, 3500//(scale*width))
    sample = sorted({0, *[k for _,_,_,filled in tiles for k in filled if k]})
    sample = sorted(set(sample[:5] + sample[-2:]))
    sheet = Image.new('L',(width*total,height*(1+len(sample))),255)
    for i,(left,right,cells,filled) in enumerate(tiles[:total]):
        sheet.paste(im.crop((left+2,top+2,right-1,ys[0])),(i*width+16,8))
        for j,idx in enumerate(sample,1):
            if idx in filled:
                sheet.paste(cells[idx],(i*width+16,j*height+8))
    sheet = sheet.resize((sheet.width*scale,sheet.height*scale),Image.Resampling.LANCZOS)
    labels = {}
    for block in _ocr(sheet):
        k = ((block['x']+block['width']//2)//(width*scale),
             (block['y']+block['height']//2)//(height*scale))
        labels[k] = (labels.get(k,'')+' '+block['text']).strip()[:64]
    anchors = Counter(ord(text.upper())-i for (i,j),text in labels.items()
                      if j == 0 and re.fullmatch('[A-Za-z]',text))
    # Some providers invert just the selected column header. Use its position
    # and the live address to corroborate a different OCR letter, never alone.
    # A selection confined to one column has the same single highlighted
    # header. Never borrow a typed but uncommitted range or a multi-column one.
    one_column = re.fullmatch(r'([A-Z])\d+(?::\1\d+)?',field['value'])
    if (len(anchors)==1 and sum(anchors.values())==1 and one_column and
            (':' not in field['value'] or not field.get('focused'))):
        colors = [im.getpixel((x+6,ys[0]-5)) for x in xs[:total]]
        background = Counter(colors).most_common(1)[0][0]
        selected = [i for i,c in enumerate(colors) if abs(c-background)>45]
        if len(selected)==1 and (selected[0],0) not in labels:
            anchors[ord(field['value'][0])-selected[0]]+=1
    if not anchors:
        return
    offset, support = anchors.most_common(1)[0]
    if (support<2 or len(anchors)>1 and anchors.most_common(2)[1][1]==support
            or offset<65 or offset+total>91):
        return
    columns = {}
    for i,(left,right,cells,filled) in enumerate(tiles[:total]):
        if not filled:
            continue
        values = [labels.get((i,j),'') for j in range(2,len(sample)+1)]
        columns[chr(offset+i)] = dict(header=labels.get((i,1),''), populated_below=sum(n>0 for n in filled),
                                       samples=values, x=(left+right)//2)
    return dict(address=field['value'], address_control=field.get('control'), columns=columns,
                address_editing=bool(field.get('focused')),
                sampled_offsets=sample[1:], first_data_y=ys[1]+rows//2,
                note='Only visible cells, headers may be clipped. A range is first:last in the address field. '
                     'Enter commits the selection. While this field has focus, paste and selection keys edit the address. '
                     'With a range selected in the grid, Ctrl+D commonly fills down from its top row.')


def _dimensions(im):
    """Read bottom status fields with alternative cuts for localized unit glyphs."""
    from PIL import Image
    y = max(0, im.height-50)
    band = im.crop((0,y,im.width,im.height))
    # Find actual gaps in the ink, not width/height guesses from the request.
    dark = band.point(lambda c: 255 if c<140 else 0)
    ink = [i for i,v in enumerate(dark.resize((band.width,1),Image.Resampling.BOX).tobytes()) if v]
    if not ink:
        return []
    ranges = []
    left = last = ink[0]
    for x in ink[1:]+[band.width+30]:
        if x-last>15:
            if 32<=last-left<=200:
                ranges.append((left,last+1))
            left=x
        last=x
    tiles = []
    for left,right in ranges[:12]:
        for trim in (0,12,24):
            if right-left-trim<30:
                continue
            tiles.append((left,right-trim,band.crop((max(0,left-4),0,right-trim+2,band.height))))
    if not tiles:
        return []
    sheet = Image.new('L',(240,len(tiles)*60),255)
    for i,(_,_,tile) in enumerate(tiles):
        sheet.paste(tile,(8,i*60+5))
    hits = {}
    for b in _ocr(sheet.resize((sheet.width*2,sheet.height*2),Image.Resampling.LANCZOS)):
        idx = b['y']//120
        m = re.search(r'(?<!\d)(\d{2,6})\s*[xX×]\s*(\d{2,6})(?!\d)',b['text'])
        if not m or idx>=len(tiles):
            continue
        left,right,_=tiles[idx]
        hits.setdefault(left,set()).add((int(m[1]),int(m[2])))
    return [list(next(iter(values))) for values in hits.values() if len(values)==1]


def navigation_filter(rows):
    """Find a single empty, unnamed editor immediately above a navigation tree."""
    items = [r for r in rows if r.get('role')=='TreeItem' and 'y' in r and 'x' in r]
    if len(items)<2:
        return
    first = min(items,key=lambda r:r['y'])
    fields=[r for r in rows if r.get('role')=='Edit' and r.get('control') and not r.get('value')
            and not r.get('label') and 'set_value' in r.get('actions',())
            and 60<=r.get('width',0)<=660 and 12<=r.get('height',0)<=60
            and 'x' in r and 'y' in r and 0<=first['y']-r['y']-r['height']<=96
            and r['x']<=first['x']<r['x']+r['width']]
    if len(fields)==1:
        return fields[0]


def _filter_cue(im, field):
    # OCR may miss a faint placeholder at full-window scale. Only surface a
    # recognized navigation cue, never the contents of an unnamed text field.
    from PIL import Image, ImageOps
    x,y,w,h = (field[k] for k in ('x','y','width','height'))
    tile = im.crop((x+2,y+2,x+w-2,y+h-2))
    bg = tile.getpixel((tile.width-1,tile.height//2))
    tile=ImageOps.expand(tile,border=10,fill=bg)
    parts=_ocr(tile.resize((tile.width*5,tile.height*5),Image.Resampling.LANCZOS))
    cue=''.join(''.join(b['text'].split()) for b in parts).strip('.…:：')
    if re.fullmatch(r'(?:search|filter|find)(?:settings|options)?|搜索|查找|筛选|搜索设置',cue,re.I):
        return dict(control=field['control'],placeholder=cue,
                    hint='This is an in-window search above the navigation tree. '
                         'Use it to filter the tree. Inspect matching pages before editing any setting.')


def read_frame(path, rows, dimensions=False):
    if not path or not (os.name=='nt' or sys.platform.startswith('linux')):
        return {}
    fields = [c for c in rows if c.get('role') in ('Edit','ComboBox') and
              'set_value' in c.get('actions',()) and re.fullmatch(
                  r'[A-Z]{1,3}[1-9]\d{0,6}(?::[A-Z]{1,3}[1-9]\d{0,6})?',str(c.get('value','')))]
    search = navigation_filter(rows)
    if len(fields)!=1 and not dimensions and not search:
        return {}
    from PIL import Image
    try:
        with Image.open(path) as image:
            im = image.convert('L')
        if dimensions:
            values = _dimensions(im)
            return dict(status_dimensions=values) if values else {}
        if search and len(fields)!=1:
            cue = _filter_cue(im,search)
            return dict(application_search=cue) if cue else {}
        grid = _grid(im,fields[0])
        return dict(visible_grid=grid) if grid else {}
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return {}
