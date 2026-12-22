"""Render static SVG in a disposable, offline browser, without user profiles."""
import json
from pathlib import Path
import sys
from .extensions_config import DEFAULT_BROWSER_CHANNEL
from .svg import validate_svg


def render(source,path):
    from playwright.sync_api import sync_playwright
    source,width,height=validate_svg(source)
    with sync_playwright() as p:
        browser=p.chromium.launch(channel=DEFAULT_BROWSER_CHANNEL,headless=True,
            args=['--disable-gpu','--disable-background-networking'])
        try:
            context=browser.new_context(viewport=dict(width=width,height=height),
                java_script_enabled=False,service_workers='block',accept_downloads=False)
            context.route('**/*',lambda route:route.abort())
            if hasattr(context,'route_web_socket'):context.route_web_socket('**/*',lambda ws:ws.close())
            page=context.new_page();page.set_default_timeout(15000)
            page.set_content('<!doctype html><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'"><style>html,body{margin:0;background:transparent}svg{display:block}</style>'+source,wait_until='load')
            data=page.screenshot(omit_background=True)
            with Path(path).open('xb') as stream:stream.write(data)
            return dict(rendered=True,width=width,height=height)
        finally:browser.close()


def main():
    json.loads(sys.stdin.buffer.readline())
    for line in sys.stdin.buffer:
        request=json.loads(line)
        try:
            if request['method']!='render':raise ValueError('Unknown SVG operation')
            response=dict(result=render(**request['params']))
        except Exception as exc:response=dict(error=dict(code=-32000,message=str(exc)[:1000]))
        print(json.dumps(dict(jsonrpc='2.0',id=request['id'],**response)),flush=True)


if __name__=='__main__':main()
