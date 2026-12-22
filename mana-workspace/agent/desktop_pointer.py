"""Click-through feedback for the interactive desktop worker.

One renderer owns its OS windows on a dedicated thread. Tool calls publish the
target and client-relative point. Tracking geometry on the renderer thread also
keeps a slow accessibility read or a moving window correctly outlined.
"""
from functools import lru_cache
from itertools import groupby
import logging
from threading import Condition, Thread
import time

BLUE = '#176aff'
PALE = '#b8edff'
WHITE = '#ffffff'
INK = '#164da9'
IDLE_SECONDS = 3.0


@lru_cache(maxsize=1)
def cursor_runs():
    from PIL import Image, ImageDraw
    img = Image.new('L', (70, 44))
    draw = ImageDraw.Draw(img)
    draw.polygon([(1,1),(7,30),(13,22),(19,32),(25,28),(18,19),(30,17)],
                 fill=2, outline=1, width=2)
    draw.rounded_rectangle((21,24,68,43), radius=7, fill=3, outline=1)
    draw.text((29,26), 'Mana', fill=1)
    runs = []
    for y in range(img.height):
        x = 0
        for color, group in groupby(img.crop((0,y,img.width,y+1)).getdata()):
            length = sum(1 for _ in group)
            if color:
                runs.append((color,x,y,length))
            x += length
    return runs


def artwork(width, height, point):
    colors = {WHITE: [], BLUE: [], INK: [], PALE: []}
    for inset, thickness, color in ((0,3,BLUE), (3,1,PALE)):
        w, h = width - 2*inset, height - 2*inset
        if min(w,h) < 2*thickness:
            continue
        colors[color].extend([(inset,inset,w,thickness), (inset,height-inset-thickness,w,thickness),
                              (inset,inset+thickness,thickness,h-2*thickness),
                              (width-inset-thickness,inset+thickness,thickness,h-2*thickness)])
    x, y = point
    flip_x, flip_y = x + 70 > width and x >= 70, y + 44 > height and y >= 44
    for index, dx, dy, length in cursor_runs():
        # Keep the arrow tip at the tool coordinates even in a bottom/right corner.
        # Move the badge as a unit so its lettering always reads left-to-right.
        badge = dy >= 24 and dx >= 21
        left = x + (dx - 91 if flip_x and badge else -dx-length+1 if flip_x else dx)
        top = y + (dy - 67 if flip_y and badge else -dy if flip_y else dy)
        colors[(None,WHITE,BLUE,INK)[index]].append((left,top,length,1))
    return colors


class DesktopIndicator:
    def __init__(self, renderer):
        self.factory = renderer
        self.condition = Condition()
        self.target = None
        self.deadline = 0.0
        self.stopped = False
        self.thread = None

    def show(self, handle=None, identity=None, point=None):
        with self.condition:
            self.target = (handle, identity, point)
            self.deadline = float('inf')
            if self.thread is None:
                self.thread = Thread(target=self._run, name='Mana desktop indicator', daemon=True)
                self.thread.start()
            self.condition.notify()

    def finish(self):
        with self.condition:
            self.deadline = time.monotonic() + IDLE_SECONDS
            self.condition.notify()

    def hide(self):
        with self.condition:
            self.target = None
            self.condition.notify()

    def close(self):
        with self.condition:
            self.stopped = True
            self.condition.notify()
        if self.thread:
            self.thread.join(timeout=1)

    def _run(self):
        renderer = None
        try:
            renderer = self.factory()
            while True:
                with self.condition:
                    if self.stopped:
                        return
                    if time.monotonic() >= self.deadline:
                        self.target = None
                    target = self.target
                    if target is None:
                        renderer.hide()
                        self.condition.wait()
                        continue
                renderer.update(*target)
                with self.condition:
                    if not self.stopped and self.target == target:
                        self.condition.wait(.10)
        except Exception:
            logging.getLogger(__name__).exception("Desktop control indicator unavailable")
        finally:
            if renderer:
                renderer.close()
