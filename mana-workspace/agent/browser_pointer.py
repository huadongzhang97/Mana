"""Operator feedback on a visibly controlled Playwright page."""
from .desktop_pointer import IDLE_SECONDS


# Closed shadow contents stay out of snapshots, accessibility and page text.
# The host and every painted surface are input-transparent.
HOST = 'mana-control-indicator[data-mana-feedback]'
PAINT = """({point,finish,ttl}) => {
    const selector = 'mana-control-indicator[data-mana-feedback]';
    let el = document.querySelector(selector);
    if (finish) {
        if (el) {
            clearTimeout(el.manaTimer);
            el.manaTimer = setTimeout(() => el.remove(), ttl);
        }
        return;
    }
    if (!el) {
        el = document.createElement('mana-control-indicator');
        el.setAttribute('data-mana-feedback','');
        el.setAttribute('aria-hidden','true');
        el.inert = true;
        el.style.cssText = 'all:initial!important;position:fixed!important;inset:0!important;margin:0!important;padding:0!important;display:block!important;pointer-events:none!important;z-index:2147483647!important;overflow:hidden!important;';
        el.attachShadow({mode:'closed'}).innerHTML = `
          <style>
            *{box-sizing:border-box;pointer-events:none}
            .frame{position:absolute;inset:0;border:3px solid #176aff;
                   box-shadow:inset 0 0 0 1px #b8edff;border-radius:4px}
            .tip{position:absolute;left:var(--x);top:var(--y);width:30px;height:33px;
                 transform-origin:0 0;transform:scale(var(--sx),var(--sy))}
            .name{position:absolute;left:calc(var(--x) + var(--dx));top:calc(var(--y) + var(--dy));
                  color:white;background:#164da9;border:1px solid white;border-radius:7px;
                  padding:1px 7px;font:600 12px/17px system-ui,sans-serif}
          </style>
          <div class="frame" part="feedback"></div>
          <svg class="tip" part="feedback" viewBox="0 0 30 33" xmlns="http://www.w3.org/2000/svg">
            <path d="M1 1L7 29 13 21 19 31 24 28 17 19 29 17Z" fill="#176aff" stroke="white" stroke-width="2"/>
          </svg><span class="name" part="feedback">Mana</span>`;
        document.documentElement.append(el);
        // Chromium's top layer keeps the frame visible above a page dialog or video.
        // Manual popovers can coexist with the page's own popovers and do not take focus.
        if (typeof el.showPopover === 'function') {
            el.popover = 'manual';
            el.showPopover();
        }
        if (!point) point = [18,18];
    }
    clearTimeout(el.manaTimer);
    if (point) {
        const x=Math.max(0,Math.min(innerWidth-1,point[0])), y=Math.max(0,Math.min(innerHeight-1,point[1]));
        const left=x+70>innerWidth && x>70, up=y+44>innerHeight && y>44;
        for (const [k,v] of Object.entries({x:x+'px',y:y+'px',sx:left?-1:1,sy:up?-1:1,
                dx:left?'-65px':'19px',dy:up?'-40px':'20px'})) el.style.setProperty('--'+k,String(v));
    }
}"""


def paint(page, position=None, finish=False):
    page.evaluate(PAINT, dict(point=position, finish=finish, ttl=int(IDLE_SECONDS*1000)))


def point(page, element=None, visible=True):
    if element is None:
        position = page.evaluate("() => [Math.floor(innerWidth/2),Math.floor(innerHeight/2)]")
    else:
        element.scroll_into_view_if_needed()
        position = element.evaluate("""e => {
            const b=e.getBoundingClientRect();
            return [(Math.max(0,b.left)+Math.min(innerWidth,b.right))/2,
                    (Math.max(0,b.top)+Math.min(innerHeight,b.bottom))/2];
        }""")
    if visible:
        paint(page, position)
        if element is not None:
            page.wait_for_timeout(150)
    return position
