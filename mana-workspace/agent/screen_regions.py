"""Describe simple, flat-colour regions in client coordinates for text-only models."""
from colorsys import rgb_to_hsv
from PIL import Image


def solid_regions(path):
    with Image.open(path) as image:
        width, height = image.size
        sample = image.convert('RGB')
        sample.thumbnail((240, 180), Image.Resampling.NEAREST)
    w, h = sample.size
    pixels = list(sample.getdata())
    from collections import Counter
    colours = {rgb for rgb, n in Counter(pixels).most_common(24)
               if n >= 22 and max(rgb)-min(rgb) >= 64}
    seen = set()
    regions = []
    for start, rgb in enumerate(pixels):
        if rgb not in colours or start in seen:
            continue
        todo = [start]
        seen.add(start)
        points = []
        while todo:
            p = todo.pop()
            x, y = p % w, p // w
            points.append((x,y))
            for q in (p-1 if x else -1, p+1 if x+1<w else -1, p-w, p+w):
                if 0 <= q < len(pixels) and q not in seen and pixels[q] == rgb:
                    seen.add(q)
                    todo.append(q)
        if len(points)<22:
            continue
        xs, ys = zip(*points)
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        rw, rh = right-left+1, bottom-top+1
        if min(rw,rh)<6 or len(points) > .4*w*h:
            continue
        density = len(points)/(rw*rh)
        bands = Counter(ys)
        upper, lower = bands[top+rh//5], bands[bottom-rh//5]
        shape = 'region'
        if density>.94:
            shape='rectangle'
        elif .42<density<.60 and min(upper,lower)<.45*max(upper,lower):
            shape='triangle'
        elif .70<density<.86 and bands[top+rh//2] >= .93*rw and min(upper,lower) > .62*rw:
            shape='ellipse'
        hue=rgb_to_hsv(*(c/255 for c in rgb))[0]*360
        colour=next(name for cutoff,name in ((15,'red'),(48,'orange'),(66,'yellow'),(165,'green'),
                    (193,'cyan'),(255,'blue'),(300,'purple'),(345,'pink'),(361,'red')) if hue<cutoff)
        cx, cy = sum(xs)/len(xs), sum(ys)/len(ys)
        x, y = min(points,key=lambda p:(p[0]-cx)**2+(p[1]-cy)**2)
        regions.append(dict(colour=colour,outline=shape,x=int((x+.5)*width/w),y=int((y+.5)*height/h),
                            area=len(points)))
    return [{k:v for k,v in r.items() if k!='area'} for r in sorted(regions,key=lambda r:-r['area'])[:16]]
