"""Window-local keyboard shortcuts supported by both desktop backends."""

_NAVIGATION = ('Enter', 'Tab', 'Escape', 'Backspace', 'Delete', 'Space', 'Left',
               'Right', 'Up', 'Down', 'Home', 'End', 'PageUp', 'PageDown', 'F1', 'F2', 'F3', 'F5', 'F6')
_KEYS = (*_NAVIGATION, 'Shift+Tab', 'Ctrl+,', 'Ctrl+Shift+P', 'Ctrl+Shift+S', 'Alt+Enter', 'Ctrl+D',
         'Ctrl+Home', 'Ctrl+End', 'Shift+Home', 'Shift+End', 'Shift+PageUp', 'Shift+PageDown',
         'Ctrl+Shift+N', 'Ctrl+Shift+T', 'Shift+F10', 'Ctrl+Space', 'Shift+Space',
         *(mod+'+'+arrow for mod in ('Shift','Ctrl','Ctrl+Shift') for arrow in ('Left','Right','Up','Down')),
         'Shift+Alt+F1', 'Ctrl+K', 'Ctrl+Shift+Home', 'Ctrl+Shift+End',
         *('Alt+' + letter for letter in 'FEVITH'), *('Ctrl+' + letter for letter in 'ACVXZFYSLTHPONG'))
_CANONICAL = {key.casefold(): key for key in _KEYS}
_ALIASES = {'return': 'enter', 'esc': 'escape', 'del': 'delete', 'control': 'ctrl',
            'pgup': 'pageup', 'pgdn': 'pagedown', 'comma': ','}


def shortcut(key):
    parts = key.casefold().split('+') if isinstance(key, str) else []
    normalized = '+'.join(_ALIASES.get(part.strip(), part.strip()) for part in parts)
    if normalized.startswith('shift+ctrl+'):
        normalized = 'ctrl+shift+' + normalized[len('shift+ctrl+'):]
    if normalized == 'alt+shift+f1':
        normalized = 'shift+alt+f1'
    if normalized not in _CANONICAL:
        raise ValueError('Unsupported shortcut. Send one complete chord from: ' + ', '.join(_KEYS))
    return _CANONICAL[normalized]


def arrow_repeat(chord, count):
    if type(count) is not int or not 1 <= count <= 32:
        raise ValueError('repeat must be an integer from 1 to 32')
    if count>1 and chord.removeprefix('Shift+') not in ('Up','Down','Left','Right'):
        raise ValueError('Only arrows alone or with Shift can be repeated')
    return count
