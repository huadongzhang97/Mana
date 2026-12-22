"""Optional AT-SPI metadata helper run by the distribution's Python/PyGObject."""
import json
import sys


def controls(target):
    import gi
    gi.require_version('Atspi', '2.0')
    from gi.repository import Atspi
    Atspi.set_timeout(500, 500)
    desktop = Atspi.get_desktop(0)
    for index in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(index)
        if not app or app.get_process_id() != target['pid']:
            continue
        for n in range(app.get_child_count()):
            window = app.get_child_at_index(n)
            if not window or window.get_name() != target['title']:
                continue
            # Ambiguous top levels cannot be safely matched by name alone.
            if sum(app.get_child_at_index(i).get_name() == target['title'] for i in range(app.get_child_count())) != 1:
                return []
            queue = [window]
            found = []
            visited = 0
            while queue and visited < 200:
                item = queue.pop(0)
                visited += 1
                if not item or item.get_role() == Atspi.Role.PASSWORD_TEXT:
                    continue
                if item != window and item.get_state_set().contains(Atspi.StateType.SHOWING):
                    component = item.get_component_iface()
                    if component:
                        rect = component.get_extents(Atspi.CoordType.SCREEN)
                        if rect.width > 0 and rect.height > 0:
                            name = item.get_name() or ''
                            label = name if len(name) <= 2048 else name[:1024] + ' [...] ' + name[-1024:]
                            role = item.get_role_name()
                            actions = []
                            invoke = None
                            enabled = item.get_state_set().contains(Atspi.StateType.ENABLED)
                            if enabled:
                                if item.get_action_iface():
                                    invoke = next((i for i in range(item.get_n_actions()) if
                                                   item.get_action_name(i) in ('click', 'press', 'activate')), None)
                                if invoke is not None:
                                    actions.append('invoke')
                                if item.get_editable_text_iface() and item.get_state_set().contains(Atspi.StateType.EDITABLE):
                                    actions.append('set_value')
                            if target.get('action') and target['control'] == item.path:
                                action = target['action']
                                if action not in actions or role != target['role'] or label != target['label']:
                                    raise ValueError('Control changed')
                                ok = item.do_action(invoke) if action == 'invoke' else item.set_text_contents(target['text'])
                                return dict(performed=ok)
                            if target.get('query', '').casefold() in (label + ' ' + role).casefold():
                                row = dict(label=label, role=role, control=item.path, actions=actions,
                                           x=rect.x, y=rect.y, width=rect.width, height=rect.height)
                                if not enabled:
                                    row['disabled'] = True
                                if 'set_value' in actions and item.get_state_set().contains(Atspi.StateType.SINGLE_LINE):
                                    row['single_line'] = True
                                if 'set_value' in actions and item.get_text_iface() and Atspi.Text.get_character_count(item) <= 128:
                                    # Accessible.get_text() returns an interface; the range read belongs to Text.
                                    row['value'] = Atspi.Text.get_text(item, 0, -1)
                                if item.get_state_set().contains(Atspi.StateType.FOCUSED):
                                    row['focused'] = True
                                    if item.get_text_iface() and item.get_editable_text_iface():
                                        count = Atspi.Text.get_character_count(item)
                                        if name.casefold().endswith(('.json','.jsonc')) and count <= 4096:
                                            buffer = Atspi.Text.get_text(item,0,count)
                                            if buffer.lstrip().startswith('{') and buffer.rstrip().endswith('}'):
                                                row['editor_value'] = buffer
                                        start = end = Atspi.Text.get_caret_offset(item)
                                        selections = Atspi.Text.get_n_selections(item)
                                        if selections == 1:
                                            selected = Atspi.Text.get_selection(item, 0)
                                            start, end = selected.start_offset, selected.end_offset
                                            if (name.casefold().endswith(('.json', '.jsonc')) and
                                                    0 < end-start <= 4096 and start == 0 and end == count):
                                                row['selected_document'] = Atspi.Text.get_text(item, start, end)
                                        if selections <= 1 and 0 <= start <= end <= count:
                                            row['caret'] = dict(
                                                before=Atspi.Text.get_text(item, max(0,start-48), start),
                                                selected=Atspi.Text.get_text(item, start, min(start+48,end)),
                                                after=Atspi.Text.get_text(item, end, min(end+48,count)))
                                if len(name) > 2048:
                                    row['label_truncated'] = True
                                found.append(row)
                children = min(item.get_child_count(), 200 - visited - len(queue))
                queue.extend(item.get_child_at_index(i) for i in range(children))
            return sorted(found, key=lambda r: (not r.get('focused'), not (r['label'] and r['actions']),
                                                not r['label']))[:80]
    return []


if __name__ == '__main__':
    print(json.dumps(controls(json.load(sys.stdin))))
