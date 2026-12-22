"""X Shape overlay. A separate X connection belongs to the renderer thread."""
from Xlib import X, error
from Xlib.ext import shape

from .desktop_pointer import BLUE, INK, PALE, WHITE, artwork
from .desktop_x11 import X11Desktop


class X11Indicator:
    def __init__(self):
        self.backend = X11Desktop()
        self.d, self.root = self.backend.d, self.backend.root
        screen = self.backend.screen
        self.window = self.root.create_window(0,0,1,1,0,screen.root_depth,X.InputOutput,
                    X.CopyFromParent,override_redirect=True,event_mask=X.ExposureMask)
        self.window.shape_rectangles(shape.SO.Set,shape.SK.Input,X.Unsorted,0,0,[])
        self.gc = self.window.create_gc()
        self.pixels = {c: screen.default_colormap.alloc_named_color(c).pixel for c in (WHITE,BLUE,INK,PALE)}
        self.state = None

    def update(self, handle, identity, point):
        exposed = False
        while self.d.pending_events():
            exposed |= self.d.next_event().type == X.Expose
        try:
            if handle is None:
                g = self.root.get_geometry()
                x,y,w,h = 0,0,g.width,g.height
                tip,frame = (18,18),None
            else:
                client = self.d.create_resource_object('window',handle.id)
                if self.backend.minimized(client) or self.backend.identity(client) != identity:
                    return self.hide()
                frame = client
                for _ in range(32):
                    parent = frame.query_tree().parent
                    if parent == self.root:
                        break
                    frame = parent
                g = frame.get_geometry()
                x,y,w,h = g.x,g.y,g.width,g.height
                pos = self.root.translate_coords(client,*point)
                tip = (pos.x-x,pos.y-y)
            state = (frame,x,y,w,h,tip)
            if self.state != state:
                self.window.configure(x=x,y=y,width=w,height=h)
                self.rects = artwork(w,h,tip)
                shape_rects = [r for rects in self.rects.values() for r in rects]
                self.window.shape_rectangles(shape.SO.Set,shape.SK.Bounding,X.Unsorted,0,0,shape_rects)
                self.window.map()
                self.state = state
                exposed = True
            # Keep the outline at the target's stacking level when another window covers it.
            children = self.root.query_tree().children
            if frame is None:
                if children[-1] != self.window:
                    self.window.configure(stack_mode=X.Above)
            elif frame in children and children[children.index(frame)+1:][:1] != [self.window]:
                self.window.configure(sibling=frame,stack_mode=X.Above)
            if exposed:
                for color, rects in self.rects.items():
                    self.gc.change(foreground=self.pixels[color])
                    self.window.poly_fill_rectangle(self.gc,rects)
                self.d.sync()
        except (error.BadWindow,error.BadDrawable,error.BadMatch):
            self.hide()

    def hide(self):
        if self.state is not None:
            self.window.unmap()
            self.d.sync()
            self.state = None

    def close(self):
        self.gc.free()
        self.window.destroy()
        self.d.close()
