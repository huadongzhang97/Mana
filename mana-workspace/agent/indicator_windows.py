"""Native Mana feedback, drawn above its target at the target's z-order."""
import ctypes as C
from ctypes import wintypes as W
import win32api
import win32con as con
import win32gui as gui

from .desktop_pointer import BLUE, INK, PALE, WHITE, artwork
from .desktop_windows import WindowsDesktop


class WindowsIndicator:
    def __init__(self):
        self.backend = WindowsDesktop()  # set per-monitor DPI awareness on this thread
        self.state = None
        self.rects = {}
        self.key = win32api.RGB(255,0,255)
        self.background = gui.CreateSolidBrush(self.key)
        self.brushes = {c: gui.CreateSolidBrush(win32api.RGB(*bytes.fromhex(c[1:])))
                        for c in (WHITE,BLUE,INK,PALE)}
        wc = gui.WNDCLASS()
        self.name = wc.lpszClassName = 'ManaControlFrame' + str(id(self))
        self.instance = wc.hInstance = win32api.GetModuleHandle(None)
        wc.lpfnWndProc = self._message
        gui.RegisterClass(wc)
        styles = con.WS_EX_LAYERED | con.WS_EX_TRANSPARENT | con.WS_EX_TOOLWINDOW | 0x08000000
        self.hwnd = gui.CreateWindowEx(styles,self.name,'',con.WS_POPUP,0,0,1,1,0,0,self.instance,None)
        gui.SetLayeredWindowAttributes(self.hwnd,self.key,255,con.LWA_COLORKEY)

    def _message(self, hwnd, msg, wparam, lparam):
        if msg == con.WM_NCHITTEST:
            return con.HTTRANSPARENT
        if msg == con.WM_PAINT:
            dc, paint = gui.BeginPaint(hwnd)
            try:
                gui.FillRect(dc,gui.GetClientRect(hwnd),self.background)
                for color, rects in self.rects.items():
                    for x,y,w,h in rects:
                        gui.FillRect(dc,(x,y,x+w,y+h),self.brushes[color])
            finally:
                gui.EndPaint(hwnd,paint)
            return 0
        return gui.DefWindowProc(hwnd,msg,wparam,lparam)

    def update(self, handle, identity, point):
        gui.PumpWaitingMessages()
        try:
            if handle is None:
                monitor = win32api.MonitorFromPoint(gui.GetCursorPos(),con.MONITOR_DEFAULTTONEAREST)
                bounds = win32api.GetMonitorInfo(monitor)['Monitor']
                tip = (18,18)
                above = con.HWND_TOPMOST
            else:
                if (not gui.IsWindow(handle) or not gui.IsWindowVisible(handle) or gui.IsIconic(handle)
                        or self.backend.identity(handle) != identity):
                    return self.hide()
                rect = W.RECT()
                hr = C.windll.dwmapi.DwmGetWindowAttribute(W.HWND(handle),9,C.byref(rect),C.sizeof(rect))
                bounds = gui.GetWindowRect(handle) if hr else (rect.left,rect.top,rect.right,rect.bottom)
                px,py = gui.ClientToScreen(handle,point)
                tip = (px-bounds[0], py-bounds[1])
                above = gui.GetWindow(handle,con.GW_HWNDPREV)
                if above == self.hwnd:
                    above = gui.GetWindow(self.hwnd,con.GW_HWNDPREV)
                if not above:
                    above = con.HWND_TOPMOST if gui.GetWindowLong(handle,con.GWL_EXSTYLE) & con.WS_EX_TOPMOST else con.HWND_TOP
            w,h = bounds[2]-bounds[0],bounds[3]-bounds[1]
            if min(w,h) <= 0:
                return self.hide()
            state = handle,bounds,tip,above
            if self.state == state:
                return
            self.rects = artwork(w,h,tip)
            if handle is not None and not gui.GetWindowLong(handle,con.GWL_EXSTYLE) & con.WS_EX_TOPMOST:
                if gui.GetWindowLong(self.hwnd,con.GWL_EXSTYLE) & con.WS_EX_TOPMOST:
                    gui.SetWindowPos(self.hwnd,con.HWND_NOTOPMOST,0,0,0,0,
                                     con.SWP_NOACTIVATE|con.SWP_NOSIZE|con.SWP_NOMOVE)
            gui.SetWindowPos(self.hwnd,above,bounds[0],bounds[1],w,h,con.SWP_SHOWWINDOW|con.SWP_NOACTIVATE)
            gui.InvalidateRect(self.hwnd,None,False)
            gui.UpdateWindow(self.hwnd)
            self.state = state
        except gui.error:
            # A window can close, iconify or reorder between any of these calls.
            self.hide()
            if handle is None:
                raise

    def hide(self):
        if self.state is not None:
            gui.ShowWindow(self.hwnd,con.SW_HIDE)
            self.state = None

    def close(self):
        gui.DestroyWindow(self.hwnd)
        gui.UnregisterClass(self.name,self.instance)
        for brush in [self.background,*self.brushes.values()]:
            gui.DeleteObject(brush)
