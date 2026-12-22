"""Fetch a pinned DeepSeek V4.1 Flash DSpark GGUF with resume and SHA256 verification."""
import sys as _mana_engine_sys
from pathlib import Path as _ManaEnginePath
_mana_engine_assets = _ManaEnginePath(__file__).resolve().parents[1]
_mana_engine_import_root = (_mana_engine_assets if (_mana_engine_assets / 'mana_engine.py').is_file()
                        else _mana_engine_assets.parent.parent)
_mana_engine_sys.path.insert(0, str(_mana_engine_import_root))
import argparse
from mana_engine.core.download import download
from mana_engine.layout import runtime_path


DRAFTS = {
    '1214': ('d84dcdef7b153330554f89c54070152486b12b8f', 7976914912,
             'adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887'),
    '1017': ('60ad3651641b5c97679c807e064ab1d7a3ca1455', 7976914240,
             '6ba6ac1b331c540691a209e7fc97dec2a24e295acb1e755c84c7d24a4373927a'),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', choices=DRAFTS, default='1214')
    parser.add_argument('--library', type=_ManaEnginePath, help='write to a Mana-compatible model library')
    parser.add_argument('--dry-run', action='store_true', help='show destination and size without downloading')
    args = parser.parse_args(argv)
    commit, size, digest = DRAFTS[args.revision]
    model = 'DeepSeek-V4.1-Flash-' + args.revision
    repo = 'unsloth/' + model + '-GGUF'
    filename = 'dspark-' + model + '-Q8_0.gguf'
    directory = (args.library.expanduser().resolve() / '.drafts' / model / 'DSpark'
                 if args.library else runtime_path('models', model + '-DSpark-Q8_0'))
    path = directory / filename
    if args.dry_run:
        print(f'{path} ({size} bytes, SHA256 {digest})')
        return
    download(f'https://huggingface.co/{repo}/resolve/{commit}/{filename}', path,
             size=size, sha256=digest)
    print(path)


if __name__ == '__main__':
    main()
