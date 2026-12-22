"""A bounded left-button gesture within one observed client area."""
import time


def changed_region(before, after, args):
    """Quantify local visual change without treating it as completion evidence."""
    import hashlib
    import io
    from PIL import Image, ImageChops

    images=[]
    for state in (before,after):
        if not state.get('capture_path'):
            return None
        raw=state['capture_path'].read_bytes()
        if hashlib.sha256(raw).hexdigest()!=state['signature']['pixels']:
            return None
        x,y,u,v=(args[k] for k in ('x','y','end_x','end_y'))
        with Image.open(io.BytesIO(raw)) as im:
            if not (0<=x<im.width and 0<=u<im.width and 0<=y<im.height and 0<=v<im.height):
                return None
            left,top=max(0,min(x,u)-4),max(0,min(y,v)-4)
            box=left,top,min(im.width,max(x,u)+5),min(im.height,max(y,v)+5)
            if (box[2]-left)*(box[3]-top)>4_000_000:
                return None
            images.append(im.crop(box).convert('RGB'))
    if images[0].size!=images[1].size:
        return None
    channels=ImageChops.difference(*images).split()
    mask=ImageChops.lighter(ImageChops.lighter(*channels[:2]),channels[2]).point(lambda p:255 if p>=24 else 0)
    bounds=mask.getbbox()
    if not bounds:
        return dict(changed_pixels=0)
    a,b,c,d=bounds
    colors=images[1].quantize(colors=16)
    palette=colors.getpalette()
    top_colors=sorted(enumerate(colors.histogram(mask)),key=lambda pair:-pair[1])[:4]
    return dict(changed_pixels=mask.histogram()[255],x=left+a,y=top+b,width=c-a,height=d-b,
                approximate_colors=[dict(rgb=palette[3*k:3*k+3],pixels=count) for k,count in top_colors if count])


def drag_path(geometry, x, y, end_x, end_y):
    width, height = geometry[2:]
    for u, v in ((x, y), (end_x, end_y)):
        if not (type(u) is int and type(v) is int and 0 <= u < width and 0 <= v < height):
            raise ValueError('Drag endpoints must be pixels inside the same observed window')
    dx, dy = end_x - x, end_y - y
    distance = max(abs(dx), abs(dy))
    if not distance:
        raise ValueError('Choose two distinct points for a drag')
    steps = min(distance, 96, max(8, (distance + 7) // 8))
    return [(x + round(dx * i / steps), y + round(dy * i / steps)) for i in range(steps + 1)]


def hold_and_move(path, down, move, up):
    """No button state may span an RPC, including a failed gesture."""
    try:
        down()
        time.sleep(.035)
        for point in path[1:]:
            move(point)
            time.sleep(.012)
    finally:
        up()
