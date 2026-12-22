"""Linux X11/XWayland client capture and XTEST input; no global clipboard changes."""
import time

from PIL import Image
from Xlib import X, XK, Xutil, display, error
from Xlib.ext import composite, xtest


class X11Desktop:
    name = 'X11'

    @staticmethod
    def binding(token, handle, identity):
        """Per-session correlation for an approver that knows its owned window."""
        import hashlib
        pid = identity[0]
        native = int(handle.id)
        return hashlib.sha256(f'{token}:{native}:{pid}'.encode('ascii')).hexdigest() if pid else ''

    def make_indicator(self):
        from .desktop_pointer import DesktopIndicator
        from .indicator_x11 import X11Indicator
        return DesktopIndicator(X11Indicator)

    def __init__(self):
        self.d = display.Display()
        self.screen = self.d.screen()
        self.root = self.screen.root
        self.atoms = {s: self.d.intern_atom(s) for s in
                      ('_NET_CLIENT_LIST_STACKING', '_NET_CLIENT_LIST', '_NET_SUPPORTED',
                       '_NET_WM_NAME', '_NET_WM_PID', '_NET_ACTIVE_WINDOW')}

    def prop(self, w, name):
        p = w.get_full_property(self.atoms[name], X.AnyPropertyType)
        return p.value if p else None

    def title(self, w):
        name = self.prop(w, '_NET_WM_NAME')
        if isinstance(name, bytes):
            return name.decode('utf-8', 'replace')
        return w.get_wm_name() or ''

    def identity(self, w):
        pid = self.prop(w, '_NET_WM_PID')
        return int(pid[0]) if pid is not None and len(pid) else None, w.get_wm_class()

    def client_list(self):
        ids = self.prop(self.root, '_NET_CLIENT_LIST_STACKING')
        return ids if ids is not None else self.prop(self.root, '_NET_CLIENT_LIST')

    @staticmethod
    def minimized(w):
        return w.get_attributes().map_state != X.IsViewable

    @staticmethod
    def iconified(w):
        state = w.get_wm_state()
        return state is not None and state.state == Xutil.IconicState

    def windows(self):
        ids = self.client_list()
        if ids is not None:
            windows = [self.d.create_resource_object('window', int(i)) for i in ids]
        else:
            # ICCCM window managers may reparent clients under unnamed frames.
            windows = []
            pending = [(w, 0) for w in self.root.query_tree().children]
            visited = 0
            while pending and visited < 2048:
                w, depth = pending.pop()
                visited += 1
                try:
                    if self.iconified(w) or (not self.minimized(w) and
                            (w.get_wm_state() or (w.get_wm_class() and self.title(w)))):
                        windows.append(w)
                    elif depth < 4:
                        pending.extend((child, depth + 1) for child in w.query_tree().children)
                except error.BadWindow:
                    continue
        for w in reversed(windows):
            try:
                title = self.title(w)
                if title and (ids is not None or not self.minimized(w) or self.iconified(w)):
                    yield w, self.identity(w), title
            except error.BadWindow:
                continue

    @staticmethod
    def application(identity):
        from pathlib import Path
        try:
            return Path('/proc',str(identity[0]),'exe').readlink().name
        except OSError:
            return ''

    def related(self, window, identity):
        self.describe(window, identity)
        if not identity[0]:
            return
        for candidate, candidate_identity, title in self.windows():
            if candidate == window or candidate_identity[0] != identity[0]:
                continue
            try:
                owner = candidate
                for _ in range(12):
                    owner = owner.get_wm_transient_for()
                    if not owner or owner == window:
                        break
                if owner == window:
                    yield candidate, candidate_identity, title
            except error.BadWindow:
                continue

    def describe(self, w, identity):
        try:
            if self.identity(w) == identity:
                title = self.title(w)
                if not self.minimized(w):
                    g = w.get_geometry()
                    pos = self.root.translate_coords(w, 0, 0)
                    return title, (pos.x, pos.y, g.width, g.height)
                ids = self.client_list()
                if self.iconified(w) or (ids is not None and w.id in ids):
                    return title, None
        except error.BadWindow:
            pass
        raise ValueError('Target window is no longer available')

    def within(self, child, parent):
        while hasattr(child, 'id') and child != self.root:
            if child == parent:
                return True
            child = child.query_tree().parent
        return False

    def focused(self, w):
        return self.keyboard_target(w) is not None

    def keyboard_target(self, w):
        try:
            focus = self.d.get_input_focus().focus
            if self.within(focus,w):
                return focus.id
        except error.BadWindow:
            return None

    def activate(self, w):
        from Xlib.protocol.event import ClientMessage
        if not self.minimized(w) and self.focused(w):
            return
        identity = self.identity(w)
        supported = self.prop(self.root, '_NET_SUPPORTED')
        active_atom = self.atoms['_NET_ACTIVE_WINDOW']
        deadline = time.monotonic() + 1.5
        if supported is not None and active_atom in supported:
            event = ClientMessage(window=w, client_type=active_atom, data=(32, [2, X.CurrentTime, 0, 0, 0]))
            self.root.send_event(event, event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask)
            self.d.flush()
        else:
            if self.iconified(w):
                w.map()
                self.d.flush()
                while self.minimized(w) and time.monotonic() < deadline:
                    time.sleep(.025)
            if not self.minimized(w):
                w.configure(stack_mode=X.Above)
                w.set_input_focus(X.RevertToParent, X.CurrentTime)
                self.d.sync()
        geometry = None
        settled_since = None
        # Restoring a reparented client can focus it before its frame has settled.
        while time.monotonic() < deadline:
            if not self.minimized(w) and self.focused(w):
                _, current = self.describe(w, identity)
                now = time.monotonic()
                if current is not None and current == geometry and settled_since is not None:
                    if now - settled_since >= .2:
                        return
                else:
                    geometry, settled_since = current, now
            else:
                geometry, settled_since = None, None
            time.sleep(.025)
        raise ValueError('The window manager did not activate this window; bring it forward manually and observe again')

    def capture(self, w, width, height, path):
        # Capture the window's private backing pixmap, including obscured areas.
        if not self.d.has_extension('Composite'):
            raise ValueError('Window capture requires the X Composite extension')
        errors = []
        def failed(exc, request):
            errors.append(exc)
            return True
        w.composite_redirect_window(composite.RedirectAutomatic, onerror=failed)
        self.d.sync()
        redirected = not errors
        pixmap = None
        try:
            pixmap = w.composite_name_window_pixmap(onerror=failed)
            self.d.sync()
            if len(errors) > (0 if redirected else 1):
                raise ValueError('X server did not provide a window backing image')
            border = w.get_geometry().border_width
            raw = pixmap.get_image(border, border, width, height, X.ZPixmap, 0xffffffff)
            if raw is None:
                raise ValueError('X11 window image unavailable')
            fmt = next(f for f in self.d.display.info.pixmap_formats if f.depth == raw.depth)
            visual_id = w.get_attributes().visual
            visual = next(v for d in self.screen.allowed_depths for v in d.visuals if v.visual_id == visual_id)
            if (visual.red_mask, visual.green_mask, visual.blue_mask) != (0xff0000, 0xff00, 0xff) or fmt.bits_per_pixel not in (24, 32):
                raise ValueError('Desktop screenshots require a 24/32-bit TrueColor visual')
            little = self.d.display.info.image_byte_order == X.LSBFirst
            mode = ('BGRX' if little else 'XRGB') if fmt.bits_per_pixel == 32 else ('BGR' if little else 'RGB')
            Image.frombytes('RGB', (width, height), raw.data, 'raw', mode, len(raw.data)//height).save(path, 'PNG')
        finally:
            if pixmap is not None:
                pixmap.free(onerror=failed)
            if redirected:
                w.composite_unredirect_window(composite.RedirectAutomatic, onerror=failed)
            self.d.sync()

    def ready(self, w):
        if not self.d.has_extension('XTEST'):
            raise ValueError('Input requires the XTEST extension')
        if not self.focused(w):
            raise ValueError('Window lost focus; observe again')
        mask = self.root.query_pointer().mask
        if mask & (X.ShiftMask | X.ControlMask | X.Mod1Mask | X.Mod4Mask | X.Button1Mask | X.Button2Mask | X.Button3Mask):
            raise ValueError('A modifier or mouse button is held; release it and observe again')

    def pointer(self, w, x, y, button, steps, *, modifier=''):
        self.ready(w)
        w.warp_pointer(x, y)
        self.d.sync()
        current = self.root
        for _ in range(64):
            child = current.query_pointer().child
            if not child:
                break
            current = child
        if not self.within(current, w):
            raise ValueError('Another window covers this point')
        self.ready(w)
        number = (4 if steps > 0 else 5) if steps else (3 if button == 'right' else 1)
        count = abs(steps) if steps else (2 if button == 'double' else 1)
        code = self.keycode({'Ctrl':'Control_L','Shift':'Shift_L'}[modifier]) if modifier else None
        try:
            if code:
                xtest.fake_input(self.d, X.KeyPress, code)
            for _ in range(count):
                xtest.fake_input(self.d, X.ButtonPress, number)
                xtest.fake_input(self.d, X.ButtonRelease, number)
        finally:
            if code:
                xtest.fake_input(self.d, X.KeyRelease, code)
            self.d.sync()

    def drag(self, w, path, track):
        from .desktop_drag import hold_and_move

        def checked(point):
            pos = self.root.translate_coords(w, *point)
            if not pos.child or not (self.within(w, pos.child) or self.within(pos.child, w)):
                raise ValueError('Another window covers the drag path. Observe again.')

        def button(kind):
            xtest.fake_input(self.d, kind, 1)
            self.d.sync()

        self.ready(w)
        for point in path:
            checked(point)
        w.warp_pointer(*path[0])
        self.d.sync()
        track(path[0])
        self.ready(w)
        checked(path[0])
        last = path[0]
        p = w.query_pointer()
        if (p.win_x, p.win_y) != last:
            raise ValueError('Pointer target changed before drag')

        def move(point):
            nonlocal last
            track(point)
            p = w.query_pointer()
            if ((p.win_x, p.win_y) != last or not p.mask & X.Button1Mask or
                    p.mask & (X.ShiftMask | X.ControlMask | X.Mod1Mask | X.Mod4Mask | X.Button2Mask | X.Button3Mask)):
                raise ValueError('Pointer or key state changed during drag. Inspect before retrying.')
            checked(point)
            w.warp_pointer(*point)
            self.d.sync()
            last = point
            p = w.query_pointer()
            if (p.win_x, p.win_y) != last:
                raise ValueError('Drag target changed. Inspect before retrying.')

        hold_and_move(path, lambda: button(X.ButtonPress), move, lambda: button(X.ButtonRelease))

    def stroke(self, code, *modifiers):
        held = [mod for mod in modifiers if mod]
        for modifier in held:
            xtest.fake_input(self.d, X.KeyPress, modifier)
        xtest.fake_input(self.d, X.KeyPress, code)
        xtest.fake_input(self.d, X.KeyRelease, code)
        for modifier in reversed(held):
            xtest.fake_input(self.d, X.KeyRelease, modifier)
        self.d.sync()

    def keycode(self, name):
        code = self.d.keysym_to_keycode(XK.string_to_keysym(name))
        if not code:
            raise ValueError('Key unavailable on current X11 keymap')
        return code

    def press(self, w, key):
        self.ready(w)
        names = dict(Enter='Return', Escape='Escape', Backspace='BackSpace', Space='space', PageUp='Prior', PageDown='Next')
        *mods, base = key.split('+')
        symbol = 'comma' if base == ',' else base.lower() if len(base) == 1 else names.get(base, base)
        modifiers = {'Ctrl':'Control_L', 'Shift':'Shift_L', 'Alt':'Alt_L'}
        self.stroke(self.keycode(symbol), *(self.keycode(modifiers[m]) for m in mods))

    def type_text(self, w, text):
        shift = self.keycode('Shift_L')
        sequence = []
        for ch in text:
            sym = ord(ch) if ord(ch) <= 255 else 0x01000000 | ord(ch)
            keys = [(code, level) for code, level in self.d.keysym_to_keycodes(sym) if level in (0, 1)]
            if not keys:
                raise ValueError('Character unavailable on the active X11 keymap')
            code, level = keys[0]
            sequence.append((code, shift if level else 0))
        if self.root.query_pointer().mask & X.LockMask:
            raise ValueError('Turn off Caps Lock before typing literal text')
        for code, modifier in sequence:
            self.ready(w)
            self.stroke(code, modifier)
