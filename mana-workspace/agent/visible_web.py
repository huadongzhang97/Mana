"""Hand an explicitly requested website to the user's normal browser."""
import os
import re
import subprocess
import sys
import threading
from urllib.parse import urlsplit

from .public_web import address


def indicate_handoff():
    """Briefly mark the desktop when handing a URL to the user's own browser."""
    from .desktop_pointer import DesktopIndicator, IDLE_SECONDS
    if os.name == 'nt':
        from .indicator_windows import WindowsIndicator as renderer
    elif sys.platform.startswith('linux') and os.getenv('DISPLAY'):
        from .indicator_x11 import X11Indicator as renderer
    else:
        return
    indicator = DesktopIndicator(renderer)
    indicator.show()
    indicator.finish()
    cleanup = threading.Timer(IDLE_SECONDS+.1, indicator.close)
    cleanup.daemon = True
    cleanup.start()


_DESTINATION = r"(https?://[^\s<>，。！？；、]+|(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/[^\s<>，。！？；、]*)?)"


def requested_url(text):
    """Resolve an explicitly supplied URL or domain for a browser handoff."""
    match = re.fullmatch(
        r"\s*(?:(?:please\s+)?(?:open|visit)\s+|(?:请\s*)?(?:帮我\s*)?"
        r"(?:用桌面工具[，, ]*)?(?:(?:在|用)(?:我(?:的)?)?(?:当前的?|默认的?|桌面)?浏览器(?:里|中)?\s*)?(?:打开|访问)\s*)"
        + _DESTINATION +
        r"(?:\s*(?:的?(?:网站|首页|网页)|in (?:my |the )?(?:default |current )?browser))?"
        r"(?:[，, ]*留在前台)?[。！!]?\s*", text, re.I)
    if not match:
        return None
    target = match[1].rstrip("。！!")
    return target if "://" in target else "https://"+target


def matches_requested_url(requested, actual):
    if not requested or not isinstance(actual,str):
        return False
    def destination(url):
        parts=urlsplit(url)
        if parts.username is not None or parts.password is not None or not parts.hostname or any(c.isspace() or c=='\\' for c in url):
            raise ValueError('Invalid URL')
        scheme=parts.scheme.lower()
        port=parts.port if parts.port is not None else {'http':80,'https':443}.get(scheme)
        path=parts.path or '/'
        query=parts.query
        return scheme,parts.hostname,port,path,query,parts.fragment
    try:return destination(requested)==destination(actual)
    except (ValueError,UnicodeError):return False


def open_website(url):
    if not isinstance(url, str) or len(url)>4096 or any(ord(c)<=32 or c in '\\<>"' for c in url):
        raise ValueError("Invalid website address")
    parsed = urlsplit(url)
    if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username is not None or parsed.password is not None:
        raise ValueError("Use a public HTTP(S) website address")
    address(url)
    if os.name == 'nt':
        os.startfile(url)
    elif sys.platform.startswith('linux') and (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')):
        opener=subprocess.Popen(['xdg-open',url], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            if opener.wait(timeout=.5):
                raise OSError("The default browser could not open this website")
        except subprocess.TimeoutExpired:
            threading.Thread(target=opener.wait,daemon=True).start()
    else:
        raise ValueError("Opening a browser requires a graphical desktop session")
    indicate_handoff()
    return dict(url=url, opened_in="system_browser", status="dispatched")
