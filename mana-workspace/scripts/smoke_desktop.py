"""Test the desktop worker against a uniquely named GUI owned by this process."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import uuid


WINDOWS_FIXTURE = r"""
Add-Type -AssemblyName PresentationFramework
$form = New-Object Windows.Window
$form.Title = $env:MANA_FIXTURE_TITLE
$form.Width = 380
$form.Height = 215
$form.Left = 120
$form.Top = 120
$form.Topmost = $true
$canvas = New-Object Windows.Controls.Canvas
foreach ($marker in @(@('Blue',5),@('Red',130))) {
    $box = New-Object Windows.Controls.Border
    $box.Background = $marker[0]
    $box.Width = 18
    $box.Height = 18
    [Windows.Controls.Canvas]::SetLeft($box,330)
    [Windows.Controls.Canvas]::SetTop($box,$marker[1])
    [void]$canvas.Children.Add($box)
}
$field = New-Object Windows.Controls.TextBox
$field.Width = 310
$field.Height = 40
[Windows.Automation.AutomationProperties]::SetName($field,'Fixture text')
[Windows.Controls.Canvas]::SetLeft($field,20)
[Windows.Controls.Canvas]::SetTop($field,15)
$button = New-Object Windows.Controls.Button
$button.Content = 'Save'
$button.Width = 120
$button.Height = 48
[Windows.Controls.Canvas]::SetLeft($button,20)
[Windows.Controls.Canvas]::SetTop($button,82)
$button.Add_Click({[IO.File]::WriteAllText((Join-Path $env:MANA_FIXTURE_ROOT 'receipt'),$field.Text)})
[void]$canvas.Children.Add($field)
[void]$canvas.Children.Add($button)
$form.Content = $canvas
$form.Add_ContentRendered({[IO.File]::WriteAllText((Join-Path $env:MANA_FIXTURE_ROOT 'ready'),'ok')})
[void]$form.ShowDialog()
"""


def fixture(root, title):
    def mark_ready():
        (root / 'ready').write_text('ok')
    def mark_done(value):
        (root / 'receipt').write_text(value, encoding='utf-8')
    if os.name != 'nt':
        import gi
        gi.require_version('Gtk', '3.0')
        gi.require_version('Gdk', '3.0')
        from gi.repository import Gdk, Gtk, GLib
        app = Gtk.Window(title=title)
        app.set_default_size(360, 160)
        layout = Gtk.Fixed()
        app.add(layout)
        for color, y in [('blue', 5), ('red', 130)]:
            marker = Gtk.EventBox()
            marker.set_size_request(18, 18)
            rgba = Gdk.RGBA()
            rgba.parse(color)
            marker.override_background_color(Gtk.StateFlags.NORMAL, rgba)
            layout.put(marker, 330, y)
        field = Gtk.Entry()
        field.set_size_request(310, 40)
        layout.put(field, 20, 15)
        button = Gtk.Button(label='Save')
        button.set_size_request(120, 48)
        button.connect('clicked', lambda *_: mark_done(field.get_text()))
        layout.put(button, 20, 82)
        app.show_all()
        app.present()
        GLib.timeout_add(250, lambda: (mark_ready(), False)[1])
        Gtk.main()


def run(binary, accessible=False):
    from PIL import Image
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mana.agent.extended_tools import AgentTools
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        title = 'MANA-desktop-' + uuid.uuid4().hex
        env = dict(os.environ, GDK_BACKEND='x11', GDK_SCALE='1')
        interpreter = sys.executable if os.name == 'nt' else '/usr/bin/python3'
        if os.name == 'nt':
            env.update(MANA_FIXTURE_TITLE=title, MANA_FIXTURE_ROOT=tmp)
            argv = ['powershell.exe', '-NoProfile', '-STA', '-Command', WINDOWS_FIXTURE]
        else:
            argv = [interpreter, __file__, '--fixture', tmp, title]
        process = subprocess.Popen(argv, env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        tools = AgentTools(dict(workspace=tmp, extensions={'desktop': True}), root,
                           lambda kind, data: {'approved': kind == 'approval'})
        worker = None
        try:
            deadline = time.monotonic() + 10
            while not (root / 'ready').exists():
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError('Fixture did not become ready')
                time.sleep(.05)
            if os.name == 'nt' and not accessible:
                # Reassert fixture z-order after initial composition. Never inject
                # input into a covered test surface.
                import win32gui
                import win32con
                hwnd = win32gui.FindWindow(None, title)
                win32gui.SetWindowPos(hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
                                      win32con.SWP_NOSIZE | win32con.SWP_NOMOVE | win32con.SWP_NOACTIVATE)
                deadline = time.monotonic() + 5
                while True:
                    left, top, right, _ = win32gui.GetWindowRect(hwnd)
                    cx, cy = win32gui.ClientToScreen(hwnd, (0, 0))
                    points = [((left+right)//2, (top+cy)//2), (cx+58,cy+31), (cx+67,cy+107)]
                    if all(win32gui.WindowFromPoint(p) == hwnd for p in points):
                        break
                    if time.monotonic() > deadline:
                        raise RuntimeError('Test window is obscured')
                    time.sleep(.1)
            if binary:
                worker = subprocess.Popen([str(binary.resolve()), '--mana-worker', 'mana.agent.desktop_worker'],
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8')
                worker.stdin.write('{"read_only":false}\n')
                worker.stdin.flush()

            def call(method, **args):
                if worker:
                    if method == 'observe':
                        args['output'] = str(root / 'target.png')
                    worker.stdin.write(json.dumps(dict(id=1, method=method, params=args)) + '\n')
                    worker.stdin.flush()
                    reply = json.loads(worker.stdout.readline())
                    if 'error' in reply:
                        raise RuntimeError(reply['error']['message'])
                    return reply['result']
                reply = tools.execute(dict(id='t', function=dict(name='desktop_' + method, arguments=args)))
                if not reply['ok']:
                    raise RuntimeError(reply['error'])
                return reply

            row, = call('windows', query=title)['windows']
            def observe(controls=True):
                return call('observe', window=row['window'], controls=controls)
            def act(method, **args):
                return call(method, observation=observe(False)['observation'], **args)
            initial = observe()
            imagefile = root / 'target.png' if worker else tools.artifact_path(initial['path'])
            with Image.open(imagefile) as image:
                assert image.size == (initial['width'], initial['height'])
                rgb = image.convert('RGB')
                # Verify both axes of the actual captured pixel buffer. A nonblank
                # but upside-down image would send the agent to the wrong control.
                markers = {}
                for y in range(rgb.height):
                    for x in range(rgb.width // 2, rgb.width):
                        r, g, b = rgb.getpixel((x, y))
                        if max(g, b) < 35 and r > 225:
                            markers.setdefault('red', y)
                        if max(r, g) < 35 and b > 225:
                            markers.setdefault('blue', y)
                assert 'blue' in markers and 'red' in markers and markers['blue'] < markers['red'], markers
            expected = 'Mana 42' + (' 中文' if os.name == 'nt' or accessible else '')
            if accessible:
                field = next(c for c in initial['controls'] if 'set_value' in c.get('actions', []))
                call('control', observation=initial['observation'], control=field['control'], action='set_value', text=expected)
                latest = observe()
                button = next(c for c in latest['controls'] if c['label'] == 'Save' and 'invoke' in c.get('actions', []))
                call('control', observation=latest['observation'], control=button['control'], action='invoke')
            else:
                if not initial['focused']:
                    act('focus')
                act('click', x=58, y=31)
                act('type', text='discard')
                act('press', key='Ctrl+A')
                act('type', text=expected)
                act('click', x=67, y=107)
            deadline = time.monotonic()+3
            receipt = root / 'receipt'
            while not receipt.exists() and time.monotonic() < deadline:
                time.sleep(.03)
            assert receipt.read_text(encoding='utf-8') == expected
            mode = 'accessible set_value and invoke' if accessible else 'focus, click, type and Ctrl+A'
            print('PASS: window capture, ' + mode + ', exact application readback')
        finally:
            if worker:
                worker.stdin.close()
                try:
                    worker.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()
                worker.stdout.close()
            tools.close()
            process.terminate()
            process.wait(timeout=5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', nargs=2)
    parser.add_argument('--binary', type=Path)
    parser.add_argument('--accessible', action='store_true', help='Use application accessibility controls instead of the pointer')
    args = parser.parse_args()
    if args.fixture:
        fixture(Path(args.fixture[0]), args.fixture[1])
    else:
        run(args.binary, args.accessible)
