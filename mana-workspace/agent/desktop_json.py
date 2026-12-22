"""Small, verified edits in a focused GUI text editor."""
import json
import re

from .desktop_accessibility import focused_control, read_controls


def unique_members(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('Resolve duplicate JSON keys in the editor first.')
    return result


def object_value(text):
    if not isinstance(text, str) or len(text) > 4096:
        raise ValueError('The editor must expose a complete small JSON object.')
    value = json.loads(text, object_pairs_hook=unique_members)
    if not isinstance(value, dict):
        raise ValueError('The document and updates must both be JSON objects.')
    json.dumps(value, allow_nan=False)
    return value


def same_value(a, b):
    # Distinguish booleans from integers and compare objects independently of key order.
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def edit_document(backend, target, title, geometry, observed, document, assignments, save):
    if not isinstance(document, str) or not re.fullmatch(r'[^\\/\r\n]{1,200}\.jsonc?', document, re.I):
        raise ValueError('Name the JSON document open in the observed editor.')
    if not observed or type(save) is not bool:
        raise ValueError('Focus the editable document and obtain a fresh observation.')
    handle = target[0]

    def current_field():
        live_title, live_geometry = backend.describe(*target)
        if not backend.focused(handle) or live_geometry != geometry:
            raise ValueError('Editor focus or geometry changed. Inspect the window again.')
        field = focused_control(read_controls(*target, live_title, geometry))
        if (not field or field.get('control') != observed.get('control')
                or (field.get('role', '').casefold() not in ('edit', 'entry')
                    and 'set_value' not in field.get('actions', ()))
                or document.casefold() not in field.get('label', '').casefold().split(', ')):
            raise ValueError('Focus the named editable JSON document before changing it.')
        return field

    keyboard = backend.keyboard_target(handle)

    def press(key):
        if not keyboard or backend.keyboard_target(handle) != keyboard or not backend.focused(handle):
            raise ValueError('Keyboard focus changed. Inspect the editor before continuing.')
        backend.press(handle, key)

    def read_source(field):
        source = field.get('editor_value') or field.get('visible_document')
        if source:
            return source
        # Several native editors expose the selected source but make their document
        # range cover the whole application. Use the selection of this field only.
        press('Ctrl+A')
        field = current_field()
        if not field.get('selected_document'):
            raise ValueError('The named editor did not expose its complete selected JSON object. No save was sent.')
        return field['selected_document']

    field = current_field()
    source = read_source(field)
    observed_source = observed.get('editor_value') or observed.get('visible_document')
    if observed_source and source != observed_source:
        raise ValueError('The document changed after observation. Inspect it again.')
    old = object_value(source)
    updates = object_value(assignments)
    if not 1 <= len(updates) <= 16:
        raise ValueError('Supply between one and sixteen JSON properties.')
    expected = {**old, **updates}
    changed = [k for k in updates if k not in old or not same_value(old[k], updates[k])]

    def verify_source():
        if not same_value(object_value(read_source(current_field())), expected):
            raise ValueError('The editor did not show the complete requested object. Inspect it before saving.')

    if changed:
        if any(k in old for k in changed):
            raise ValueError('An existing value differs. Use the editor to replace it and verify the result.')
        insertion = ', '.join(json.dumps(k, ensure_ascii=False) + ': ' +
                              json.dumps(updates[k], ensure_ascii=False, allow_nan=False) for k in changed)
        if old:
            insertion += ', '
        offset = source.index('{') + 1
        if offset > 64 or len(insertion) > 2048 or not insertion.isprintable():
            raise ValueError('The requested insertion exceeds the editor text input limits.')
        press('Ctrl+Home')
        for _ in range(offset):
            press('Right')
        field = current_field()
        caret = field.get('caret') or {}
        suffix = source[offset:].replace('\r\n', '\n')[:12]
        if (caret.get('selected') or not caret.get('before', '').endswith('{')
                or not caret.get('after', '').replace('\r\n', '\n').startswith(suffix)):
            raise ValueError('The editor did not confirm the insertion point inside the opening brace.')
        if backend.keyboard_target(handle) != keyboard:
            raise ValueError('Keyboard focus changed before text entry.')
        backend.type_text(handle, insertion)
        verify_source()
    if save:
        verify_source()
        press('Ctrl+S')
        verify_source()
    return dict(document=document, assignments=updates, changed=changed, unrelated_fields_preserved=True,
                editor_readback=True, save_sent=save)


def visible_document_path(path, labels):
    """Match a complete displayed path, including native modal captions with the directory after the basename."""
    import ntpath
    import posixpath
    windows = bool(re.match(r'^[A-Za-z]:[\\/]|^\\\\',path))
    syntax = ntpath if windows else posixpath
    if not syntax.isabs(path) or '..' in re.split(r'[\\/]',path):
        return False
    expected = syntax.normcase(syntax.normpath(path))
    for label in labels:
        normalized = syntax.normcase(label)
        if re.search(r'(?<![\w.\\/-])'+re.escape(expected)+r'(?![\w.\\/-])',normalized):
            return True
        caption = normalized.split(None, 1)
        if len(caption)==2 and caption[0]==syntax.basename(expected) and caption[1].strip()==syntax.dirname(expected):
            return True
    return False
