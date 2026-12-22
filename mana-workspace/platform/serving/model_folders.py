"""Browse local directories and persist a workspace instance's model library."""
import os
from pathlib import Path

from mana.agent.storage import read_json
from mana.layout import model_roots


def initial_folders(settings_file, command_line):
    if command_line is not None:
        return [os.path.abspath(os.path.expanduser(p)) for p in command_line]
    if os.environ.get("MANA_MODEL_ROOTS"):
        return list(map(str, model_roots()))
    if settings_file.is_file():
        return validate_folders(read_json(settings_file)["roots"], check_exists=False)
    return []


def validate_folders(values, *, check_exists=True):
    if not isinstance(values, list):
        raise ValueError("模型目录必须是路径列表。")
    roots = []
    seen = set()
    for value in values:
        if not isinstance(value, str) or not Path(value).expanduser().is_absolute():
            raise ValueError("请输入模型目录的绝对路径。")
        path = Path(os.path.abspath(Path(value).expanduser()))
        if check_exists and not path.is_dir():
            raise ValueError(f"目录不存在或不可访问：{path}")
        if path not in seen:
            seen.add(path)
            roots.append(str(path))
    return roots


def browse_folders(value):
    if value is None or value == "":
        if os.name == "nt":
            import ctypes
            mask = ctypes.windll.kernel32.GetLogicalDrives()
            places = [f"{chr(65+i)}:\\" for i in range(26) if mask & (1 << i)]
        else:
            places = ["/"]
        return dict(path=None, parent=None, directories=list(dict.fromkeys([str(Path.home()), *places])))
    path = Path(validate_folders([value])[0])
    try:
        entries = sorted((str(p) for p in path.iterdir() if p.is_dir() and not p.name.startswith(".")), key=str.casefold)
    except OSError as exc:
        raise ValueError(f"无法浏览目录：{path}") from exc
    return dict(path=str(path), parent=str(path.parent) if path != path.parent else None, directories=entries)
