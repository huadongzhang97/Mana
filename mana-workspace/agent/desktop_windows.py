"""Win32 client-window capture and input on the interactive desktop."""
import ctypes as C
import os
import time

from ctypes import wintypes as W

from PIL import Image
import win32api
import win32con
import win32gui
import win32process
import win32ui

USER = C.WinDLL('user32', use_last_error=True)

class GUIThreadInfo(C.Structure):
    _fields_ = [('size', W.DWORD), ('flags', W.DWORD), ('active', W.HWND), ('focus', W.HWND),
                ('capture', W.HWND), ('menu_owner', W.HWND), ('move_size', W.HWND),
                ('caret', W.HWND), ('caret_rectangle', W.RECT)]

USER.GetGUIThreadInfo.argtypes = [W.DWORD, C.POINTER(GUIThreadInfo)]

class Mouse(C.Structure):
    _fields_ = [('dx', W.LONG), ('dy', W.LONG), ('data', W.DWORD), ('flags', W.DWORD),
                ('time', W.DWORD), ('extra', C.c_size_t)]


class Keyboard(C.Structure):
    _fields_ = [('vk', W.WORD), ('scan', W.WORD), ('flags', W.DWORD),
                ('time', W.DWORD), ('extra', C.c_size_t)]


class InputData(C.Union):
    _fields_ = [('mouse', Mouse), ('keyboard', Keyboard)]


class Input(C.Structure):
    _fields_ = [('kind', W.DWORD), ('data', InputData)]


USER.SendInput.argtypes = [W.UINT, C.POINTER(Input), C.c_int]
USER.GetKeyboardLayout.argtypes = [W.DWORD]
USER.GetKeyboardLayout.restype = W.HANDLE
USER.MapVirtualKeyExW.argtypes = [W.UINT, W.UINT, W.HANDLE]
USER.MapVirtualKeyExW.restype = W.UINT
USER.PrintWindow.argtypes = [W.HWND, W.HDC, W.UINT]
USER.ShowWindowAsync.argtypes = [W.HWND, C.c_int]
USER.AttachThreadInput.argtypes = [W.DWORD, W.DWORD, W.BOOL]
USER.PeekMessageW.argtypes = [C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT]
KERNEL = C.WinDLL('kernel32', use_last_error=True)
KERNEL.OpenProcess.argtypes = [W.DWORD, W.BOOL, W.DWORD]
KERNEL.OpenProcess.restype = W.HANDLE
KERNEL.QueryFullProcessImageNameW.argtypes = [W.HANDLE,W.DWORD,W.LPWSTR,C.POINTER(W.DWORD)]
KERNEL.CloseHandle.argtypes = [W.HANDLE]


def keyboard(vk=0, scan=0, flags=0):
    return Input(1, InputData(keyboard=Keyboard(vk, scan, flags, 0, 0)))


def mouse(flags, data=0):
    return Input(0, InputData(mouse=Mouse(0, 0, data & 0xffffffff, flags, 0, 0)))


def inject(events):
    inputs = (Input * len(events))(*events)
    if USER.SendInput(len(inputs), inputs, C.sizeof(Input)) != len(inputs):
        raise OSError('Windows could not deliver all input events to the window')


VK = dict(Enter=13, Tab=9, Escape=27, Backspace=8, Delete=46, Space=32, Left=37,
          Right=39, Up=38, Down=40, Home=36, End=35, PageUp=33, PageDown=34)
INPUT_KEYS = (1, 2, 4, 16, 17, 18, 91, 92)


def wait_for(condition, timeout=.25):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(.02)
    return condition()


def input_held():
    return any(win32api.GetAsyncKeyState(key) & 0x8000 for key in INPUT_KEYS)


class WindowsDesktop:
    name = 'Windows'

    @staticmethod
    def binding(token, handle, identity):
        """Per-session correlation for an approver that knows its owned window."""
        import hashlib
        pid = identity[0][1]
        native = int(handle)
        return hashlib.sha256(f'{token}:{native}:{pid}'.encode('ascii')).hexdigest() if pid else ''

    def make_indicator(self):
        from .desktop_pointer import DesktopIndicator
        from .indicator_windows import WindowsIndicator
        return DesktopIndicator(WindowsIndicator)

    def __init__(self):
        # Coordinate APIs and PrintWindow must use the same physical pixels.
        if hasattr(USER, 'SetThreadDpiAwarenessContext'):
            USER.SetThreadDpiAwarenessContext(C.c_void_p(-4))

    def windows(self, *, popup_process=None):
        handles = []
        worker = os.getpid()
        win32gui.EnumWindows(lambda hwnd, _: handles.append(hwnd), None)
        for hwnd in handles:
            try:
                if win32gui.IsWindowVisible(hwnd):
                    # GetWindowText sends WM_GETTEXT synchronously to same-process
                    # windows. Our click-through indicator can be asleep between
                    # observations and is never an operator target.
                    pid=win32process.GetWindowThreadProcessId(hwnd)[1]
                    if pid == worker or popup_process is not None and pid!=popup_process:
                        continue
                    title = win32gui.GetWindowText(hwnd)
                    if not title and popup_process is not None:
                        title=self.popup_title(hwnd)
                    if title:
                        yield hwnd, self.identity(hwnd), title
            except win32gui.error:
                continue  # A window can close during enumeration.

    def related(self, hwnd, identity):
        self.describe(hwnd, identity)
        thread, pid = identity[0]
        foreground = win32gui.GetForegroundWindow()
        for candidate, owner_identity, title in self.windows(popup_process=pid):
            if candidate == hwnd or owner_identity[0][1] != pid:
                continue
            try:
                owner = candidate
                for _ in range(12):
                    owner = win32gui.GetWindow(owner, win32con.GW_OWNER)
                    if not owner or owner == hwnd:
                        break
                native_modal = (candidate == foreground and owner_identity[0][0] == thread
                                and owner_identity[1] == '#32770')
                if owner == hwnd or native_modal or (hwnd == foreground and
                        self._captured_popup(candidate, hwnd)):
                    yield candidate, owner_identity, title
            except win32gui.error:
                continue

    @staticmethod
    def application(identity):
        import ntpath
        handle = KERNEL.OpenProcess(0x1000, False, identity[0][1])
        if not handle:
            return ''
        try:
            size = W.DWORD(32768)
            path = C.create_unicode_buffer(size.value)
            if KERNEL.QueryFullProcessImageNameW(handle,0,path,C.byref(size)):
                return ntpath.splitext(ntpath.basename(path.value))[0]
            return ''
        finally:
            KERNEL.CloseHandle(handle)

    @staticmethod
    def identity(hwnd):
        return win32process.GetWindowThreadProcessId(hwnd), win32gui.GetClassName(hwnd)

    @staticmethod
    def popup_title(hwnd):
        # Cascading menus can have several untitled owners before the
        # document. Check every link; never borrow another process's title.
        pid = win32process.GetWindowThreadProcessId(hwnd)[1]
        seen = {hwnd}
        for depth in range(1,13):
            if (not win32gui.GetWindowLong(hwnd,win32con.GWL_STYLE) & win32con.WS_POPUP
                    or win32gui.GetWindowLong(hwnd,win32con.GWL_EXSTYLE) & win32con.WS_EX_TRANSPARENT):
                break
            owner = win32gui.GetWindow(hwnd,win32con.GW_OWNER)
            if (not owner or owner in seen or not win32gui.IsWindowVisible(owner)
                    or win32process.GetWindowThreadProcessId(owner)[1] != pid):
                break
            name = win32gui.GetWindowText(owner)
            if name:
                return ('Popup in ' if depth == 1 else f'Nested popup (level {depth}) in ')+name
            seen.add(owner)
            hwnd = owner
        return ''

    def describe(self, hwnd, identity):
        if not win32gui.IsWindow(hwnd) or not win32gui.IsWindowVisible(hwnd) or self.identity(hwnd) != identity:
            raise ValueError('Target window closed or hidden; list windows again')
        title = win32gui.GetWindowText(hwnd) or self.popup_title(hwnd)
        if win32gui.IsIconic(hwnd):
            return title, None
        _, _, width, height = win32gui.GetClientRect(hwnd)
        x, y = win32gui.ClientToScreen(hwnd, (0, 0))
        return title, (x, y, width, height)

    @staticmethod
    def minimized(hwnd):
        return bool(win32gui.IsIconic(hwnd))

    def focused(self, hwnd):
        return win32gui.GetForegroundWindow() == hwnd

    @staticmethod
    def _captured_popup(hwnd, active):
        """Match an ownerless transient menu only during live mouse capture."""
        if (not active or hwnd == active or win32gui.GetWindow(hwnd,win32con.GW_OWNER)
                or not win32gui.IsWindowVisible(hwnd) or not win32gui.IsWindowEnabled(hwnd)
                or not win32gui.GetWindowLong(hwnd,win32con.GWL_STYLE) & win32con.WS_POPUP):
            return False
        ex = win32gui.GetWindowLong(hwnd,win32con.GWL_EXSTYLE)
        if not ex & win32con.WS_EX_TOOLWINDOW or ex & win32con.WS_EX_TRANSPARENT:
            return False
        source = win32process.GetWindowThreadProcessId(active)
        if not all(source) or source != win32process.GetWindowThreadProcessId(hwnd):
            return False
        info = GUIThreadInfo(size=C.sizeof(GUIThreadInfo))
        return bool(USER.GetGUIThreadInfo(source[0],C.byref(info)) and
                    info.active == active and info.capture == hwnd and
                    win32gui.GetForegroundWindow() == active)

    def pointer_active(self, hwnd):
        if self.focused(hwnd):
            return True
        # Menus may keep focus in the owner without setting WS_EX_NOACTIVATE.
        # Only allow an uncaptioned popup (or an explicit no-activate surface)
        # on an unbroken, same-process owner chain to the active window.
        active = win32gui.GetForegroundWindow()
        if not active:
            return False
        if self._captured_popup(hwnd, active):
            return True
        for _ in range(12):
            if (not win32gui.IsWindowVisible(hwnd) or not win32gui.IsWindowEnabled(hwnd)
                    or not win32gui.GetWindowLong(hwnd, win32con.GWL_STYLE) & win32con.WS_POPUP):
                return False
            flags = win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE)
            if (flags & win32con.WS_EX_TRANSPARENT or
                    (win32gui.GetWindowText(hwnd) and not flags & win32con.WS_EX_NOACTIVATE)):
                return False
            owner = win32gui.GetWindow(hwnd, win32con.GW_OWNER)
            if not owner or self.identity(owner)[0][1] != self.identity(hwnd)[0][1]:
                return False
            if owner == active:
                return active == win32gui.GetForegroundWindow()
            hwnd = owner
        return False

    def keyboard_target(self, hwnd):
        if self.focused(hwnd):
            info = GUIThreadInfo(size=C.sizeof(GUIThreadInfo))
            if USER.GetGUIThreadInfo(0, C.byref(info)) and info.active==hwnd and info.focus:
                if info.focus==hwnd or win32gui.IsChild(hwnd,info.focus):
                    return info.focus

    def native_edit_target(self, hwnd, identity):
        """Return a focused single-line Win32 EDIT even when UIA reports a pane."""
        try:
            child = self.keyboard_target(hwnd)
            if (not child or child == hwnd or not win32gui.IsChild(hwnd, child)
                    or win32process.GetWindowThreadProcessId(child)[1] != identity[0][1]
                    or win32gui.GetClassName(child).lower() != 'edit'
                    or not win32gui.IsWindowVisible(child) or not win32gui.IsWindowEnabled(child)):
                return
            style = win32gui.GetWindowLong(child, win32con.GWL_STYLE)
            if style & (win32con.ES_READONLY | win32con.ES_MULTILINE | win32con.ES_PASSWORD):
                return
            ok, mask = win32gui.SendMessageTimeout(child, win32con.EM_GETPASSWORDCHAR, 0, 0,
                                                  win32con.SMTO_ABORTIFHUNG, 100)
            if ok and not mask and self.keyboard_target(hwnd) == child:
                return child
        except (win32gui.error, OSError):
            return

    def activate(self, hwnd):
        if self.minimized(hwnd):
            USER.ShowWindowAsync(hwnd, win32con.SW_RESTORE)
            if not wait_for(lambda: not self.minimized(hwnd), 1.5):
                raise ValueError('Windows did not restore the minimized target')
        if self.focused(hwnd) or self.request_foreground(hwnd):
            return
        foreground = win32gui.GetForegroundWindow()
        if foreground and not input_held():
            # A windowless worker needs an input queue before it can join the
            # current foreground thread for the duration of the focus request.
            USER.PeekMessageW(C.byref(W.MSG()), None, 0, 0, 0)
            caller = win32api.GetCurrentThreadId()
            owner, _ = win32process.GetWindowThreadProcessId(foreground)
            if caller != owner and USER.AttachThreadInput(caller, owner, True):
                try:
                    if self.request_foreground(hwnd):
                        return
                finally:
                    USER.AttachThreadInput(caller, owner, False)
        try:
            if self.activate_caption(hwnd):
                return
            # Some programs or the workspace can cover an otherwise normal window.
            # Temporarily expose only the approved target; never click its contents
            # just to activate it. Restore its ordinary stacking class before input.
            identity = self.identity(hwnd)
            if (not input_held() and win32gui.GetForegroundWindow() == foreground
                    and not win32gui.GetWindowLong(hwnd, win32con.GWL_EXSTYLE) & win32con.WS_EX_TOPMOST):
                flags = win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE
                win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0, flags)
                try:
                    if self.identity(hwnd) != identity:
                        raise ValueError('Target window changed on activation; observe again')
                finally:
                    if win32gui.IsWindow(hwnd) and self.identity(hwnd) == identity:
                        win32gui.SetWindowPos(hwnd, win32con.HWND_NOTOPMOST, 0, 0, 0, 0, flags)
                if (self.focused(hwnd) or (win32gui.GetForegroundWindow() == foreground
                                          and not input_held() and self.activate_caption(hwnd))):
                    return
        except win32gui.error:
            pass
        if self.activate_taskbar(hwnd):
            return
        raise ValueError('Windows kept the previous foreground window; bring the target to the front and observe again')

    def request_foreground(self, hwnd):
        try:
            win32gui.SetForegroundWindow(hwnd)
        except win32gui.error:
            pass
        return wait_for(lambda: self.focused(hwnd))

    def activate_caption(self, hwnd):
        # Some applications extend the client area into the title bar. Ask the
        # target which visible points it treats as a draggable caption.
        left, top, right, bottom = win32gui.GetWindowRect(hwnd)
        _, client_y = win32gui.ClientToScreen(hwnd, (0, 0))
        if right <= left or bottom <= top or input_held():
            return False
        owner = self.identity(hwnd)
        foreground = win32gui.GetForegroundWindow()
        dpi = USER.GetDpiForWindow(hwnd) if hasattr(USER, 'GetDpiForWindow') else 96
        dpi = dpi or 96
        offsets = ([max(1, (client_y-top)//2)] if client_y > top else [])
        offsets += [round(v*dpi/96) for v in (15, 7, 25, 32)]
        # A toolbar can leave only a narrow strip of its caption draggable.
        # Probe the width at regular intervals, checking both HWNDs each time.
        columns=(16,20,12,24,8,*range(1,32,2))
        deadline=time.monotonic()+.8

        def caption_at(point):
            hit = win32gui.WindowFromPoint(point)
            if not hit:
                return False
            packed = (point[0] & 0xffff) | ((point[1] & 0xffff) << 16)
            def is_caption(handle):
                result = win32gui.SendMessageTimeout(handle, win32con.WM_NCHITTEST, 0, packed,
                                                      win32con.SMTO_ABORTIFHUNG, 100)
                return result[1] == win32con.HTCAPTION
            if hit != hwnd:
                if (win32gui.GetAncestor(hit, win32con.GA_ROOT) != hwnd
                        or win32process.GetWindowThreadProcessId(hit)[1] != owner[0][1]
                        or not is_caption(hit)):
                    return False
            return is_caption(hwnd)

        for dy in dict.fromkeys(offsets):
            if top + dy >= bottom:
                continue
            for numerator in columns:
                if time.monotonic()>=deadline:
                    return False
                point = (left + (right-left)*numerator//32, top+dy)
                if not caption_at(point):
                    continue
                if input_held() or self.identity(hwnd)!=owner or win32gui.GetForegroundWindow()!=foreground:
                    return False
                win32api.SetCursorPos(point)
                if (win32gui.GetCursorPos()==point and caption_at(point) and self.identity(hwnd)==owner
                        and win32gui.GetForegroundWindow()==foreground and not input_held()):
                    inject([mouse(2), mouse(4)])
                    return wait_for(lambda: self.focused(hwnd))
                return False
        return False

    def activate_taskbar(self, hwnd):
        from .desktop_accessibility import taskbar_button
        foreground = win32gui.GetForegroundWindow()
        title = win32gui.GetWindowText(hwnd)
        candidates = [(handle, identity) for handle, identity, listed in self.windows()
                      if listed == title]
        if len(candidates) != 1 or candidates[0][0] != hwnd or input_held():
            return False
        identity = candidates[0][1]
        button = taskbar_button(hwnd, identity, title)
        if self.focused(hwnd):
            return True
        if not button:
            return False
        bar, point = button

        def safe_target():
            hit = win32gui.WindowFromPoint(point)
            return (not input_held() and win32gui.GetForegroundWindow() == foreground and
                    win32gui.IsWindow(hwnd) and self.identity(hwnd) == identity and
                    win32gui.GetWindowText(hwnd) == title and
                    bar == win32gui.FindWindow('Shell_TrayWnd', None) and
                    hit and win32gui.GetAncestor(hit, 2) == bar)

        if not safe_target():
            return False
        win32api.SetCursorPos(point)
        if win32gui.GetCursorPos() != point or not safe_target():
            return False
        inject([mouse(2), mouse(4)])
        return wait_for(lambda: self.focused(hwnd), 1.4)

    def capture(self, hwnd, width, height, path):
        handle = win32gui.GetDC(hwnd)
        src = mem = bitmap = prev = None
        try:
            src = win32ui.CreateDCFromHandle(handle)
            mem = src.CreateCompatibleDC()
            bitmap = win32ui.CreateBitmap()
            bitmap.CreateCompatibleBitmap(src, width, height)
            prev = mem.SelectObject(bitmap)
            if not USER.PrintWindow(hwnd, mem.GetSafeHdc(), 3):
                raise ValueError('This window did not provide a client image')
            image = Image.frombytes('RGB', (width, height), bitmap.GetBitmapBits(True), 'raw', 'BGRX')
            image.save(path, 'PNG')
        finally:
            if prev is not None:
                mem.SelectObject(prev)
            if bitmap is not None:
                win32gui.DeleteObject(bitmap.GetHandle())
            if mem is not None:
                mem.DeleteDC()
            del src
            win32gui.ReleaseDC(hwnd, handle)

    def ready(self, hwnd, *, pointer=False):
        if not (self.pointer_active(hwnd) if pointer else self.focused(hwnd)):
            raise ValueError('Window lost focus; observe again')
        if input_held():
            raise ValueError('A modifier or mouse button is held; observe again after release')

    def pointer(self, hwnd, x, y, button, steps, *, modifier=''):
        self.ready(hwnd,pointer=True)
        point = win32gui.ClientToScreen(hwnd, (x, y))

        def hit():
            window = win32gui.WindowFromPoint(point)
            return window == hwnd or win32gui.IsChild(hwnd, window)

        if not hit():
            raise ValueError('Another window covers this point')
        win32api.SetCursorPos(point)
        self.ready(hwnd,pointer=True)
        if win32gui.GetCursorPos() != point or not hit():
            raise ValueError('Pointer target changed; observe again')
        if steps:
            inject([mouse(win32con.MOUSEEVENTF_WHEEL, steps * 120)])
        elif modifier:
            vk = {'Ctrl':17, 'Shift':16}[modifier]
            try:
                inject([keyboard(vk), mouse(2), mouse(4), keyboard(vk, flags=2)])
            except OSError:
                # SendInput can deliver only a prefix of a batch.
                inject([mouse(4), keyboard(vk, flags=2)])
                raise
        else:
            flags = (8, 16) if button == 'right' else (2, 4)
            inject([mouse(f) for f in flags] * (2 if button == 'double' else 1))

    def drag(self, hwnd, path, track):
        from .desktop_drag import hold_and_move

        def checked(point):
            screen = win32gui.ClientToScreen(hwnd, point)
            hit = win32gui.WindowFromPoint(screen)
            if hit != hwnd and not win32gui.IsChild(hwnd, hit):
                raise ValueError('Another window covers the drag path. Observe again.')
            return screen

        self.ready(hwnd)
        for point in path:
            checked(point)
        start = checked(path[0])
        win32api.SetCursorPos(start)
        track(path[0])
        self.ready(hwnd)
        if win32gui.GetCursorPos() != start or checked(path[0]) != start:
            raise ValueError('Pointer target changed before drag')
        previous = start

        def move(point):
            nonlocal previous
            track(point)
            if (win32gui.GetCursorPos() != previous or not win32api.GetAsyncKeyState(1) & 0x8000
                    or any(win32api.GetAsyncKeyState(k) & 0x8000 for k in INPUT_KEYS if k != 1)):
                raise ValueError('Pointer or key state changed during drag. Inspect before retrying.')
            previous = checked(point)
            win32api.SetCursorPos(previous)
            if win32gui.GetCursorPos() != previous or checked(point) != previous:
                raise ValueError('Drag target changed. Inspect before retrying.')

        hold_and_move(path, lambda: inject([mouse(2)]), move, lambda: inject([mouse(4)]))

    def press(self, hwnd, key):
        self.ready(hwnd)
        *mods, base = key.split('+')
        modifier_keys = [{'Ctrl':17, 'Shift':16, 'Alt':18}[mod] for mod in mods]
        if base in VK:
            vk = VK[base]
        elif base.startswith('F') and base[1:].isdigit():
            vk = win32con.VK_F1 + int(base[1:]) - 1
        else:
            vk = 0xbc if base == ',' else ord(base)
        thread, _ = win32process.GetWindowThreadProcessId(hwnd)
        layout = USER.GetKeyboardLayout(thread)
        def stroke(code, released=False):
            # Keep the logical key and the physical scan code. Shortcut handlers
            # may use either, including in Chromium-based desktop applications.
            scan = USER.MapVirtualKeyExW(code, 4, layout)
            extended = scan >> 8 == 0xe0 or 33 <= code <= 40 or code == 46
            return keyboard(code, scan=scan & 0xff, flags=int(extended) | (2 if released else 0))
        inject([stroke(code) for code in modifier_keys] + [stroke(vk), stroke(vk, True)] +
               [stroke(code, True) for code in reversed(modifier_keys)])

    def type_text(self, hwnd, text):
        data = text.encode('utf-16-le')
        for start in range(0, len(data), 64):
            self.ready(hwnd)
            events = []
            for i in range(start, min(start + 64, len(data)), 2):
                unit = int.from_bytes(data[i:i+2], 'little')
                events.extend((keyboard(scan=unit, flags=4), keyboard(scan=unit, flags=6)))
            inject(events)
