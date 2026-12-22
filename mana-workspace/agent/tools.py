"""Bounded workspace tools. Fixed commands execute trusted local code, not an OS sandbox."""
import difflib
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import threading
import time
import uuid
from .processes import ProcessTree
from .storage import write_json

MAX_FILE = 1024 * 1024
MAX_OUTPUT = 16000
IGNORED = {'.git', '.codex', '.agents', '.aws', '.ssh', '.hf-cache', '__pycache__',
           'node_modules', '.venv', 'venv', 'build', 'dist', '.agent-private', '.agent-models', '.venv-agent-tools', '.reference_deps'}
BINARY = {'.bin', '.gguf', '.safetensors', '.dll', '.exe', '.pyc', '.zip', '.png', '.jpg', '.pdf'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


class WorkspaceTools:
    def __init__(self, workspace, directory, commands=None, read_only=False, command_timeout=60,
                 protected=()):
        self.root = Path(workspace).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError('workspace must be a directory')
        self.directory = Path(directory).resolve()
        self.commands = commands or {}
        self.read_only = read_only
        self.command_timeout = command_timeout
        self.protected = [self.directory] + [Path(p).resolve() for p in protected]
        self.read_hashes = {}
        self.changes = []
        self.command_results = []

    def path(self, name, directory=False):
        if not isinstance(name, str) or not name or '\x00' in name:
            raise ValueError('invalid workspace path')
        path = Path(name)
        if path.is_absolute() or path.drive or ':' in name or '..' in path.parts:
            raise ValueError('use a relative workspace path without ..')
        if os.name == 'nt' and any(p not in ('.', '') and (p.endswith((' ', '.')) or p.split('.')[0].upper() in
                {'CON','PRN','AUX','NUL', *('COM%d' % i for i in range(1,10)), *('LPT%d' % i for i in range(1,10))}) for p in path.parts):
            raise ValueError('Windows device names and trailing dots/spaces are not allowed')
        if any(p.lower() in IGNORED or p.lower().startswith('.env') for p in path.parts):
            raise ValueError('protected workspace path')
        target = self.root / path
        resolved = target.resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise ValueError('path escapes workspace')
        for denied in self.protected:
            if resolved == denied or denied in resolved.parents:
                raise ValueError('agent configuration or run records are protected')
        current = target
        while current != self.root:
            if current.exists() or current.is_symlink():
                info = current.lstat()
                if current.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400:
                    raise ValueError('symlinks and junctions are not allowed')
                if not directory and current == target and info.st_nlink > 1:
                    raise ValueError('hard-linked files are not supported')
            current = current.parent
        return target

    def _read(self, target):
        if not target.is_file() or target.stat().st_size > MAX_FILE:
            raise ValueError('expected a UTF-8 file of at most 1 MiB')
        with target.open('rb') as source:
            data = source.read(MAX_FILE + 1)
        if len(data) > MAX_FILE or b'\0' in data:
            raise ValueError('file is binary or too large')
        text = data.decode('utf-8')
        return data, text.replace('\r\n', '\n')

    def list_files(self, path='.'):
        target = self.path(path or '.', directory=True)
        if not target.is_dir():
            raise ValueError('not a directory')
        rows = []
        truncated = False
        for entry in target.iterdir():
            try: safe = self.path(str(entry.relative_to(self.root)), directory=True)
            except ValueError: continue
            if len(rows) == 200:
                truncated = True
                break
            rows.append(dict(path=str(safe.relative_to(self.root)), kind='directory' if safe.is_dir() else 'file'))
        return dict(entries=sorted(rows, key=lambda x: x['path']), truncated=truncated)

    def read_file(self, path, start_line=1, max_lines=160):
        if not 1 <= start_line or not 1 <= max_lines <= 400:
            raise ValueError('start_line >= 1; max_lines must be 1..400')
        target = self.path(path)
        data, text = self._read(target)
        self.read_hashes[str(target)] = sha(data)
        lines = text.splitlines(keepends=True)
        selected = lines[start_line-1:start_line-1+max_lines]
        output = ''.join(selected)
        return dict(path=path, content=output[:MAX_OUTPUT], content_format='plain_text',
                    start_line=start_line, returned_lines=len(output[:MAX_OUTPUT].splitlines()), total_lines=len(lines), sha256=sha(data),
                    truncated=len(output) > MAX_OUTPUT or start_line-1+len(selected) < len(lines))

    def search_files(self, query, path='.'):
        if not query or len(query) > 1000:
            raise ValueError('query must contain 1..1000 characters')
        target = self.path(path or '.', directory=True)
        if not target.exists():
            raise ValueError('search path does not exist')
        rows, scanned, total_bytes = [], 0, 0
        def candidates():
            if target.is_file():
                yield target
                return
            for parent, dirs, files in os.walk(target, followlinks=False):
                safe_dirs = []
                for name in sorted(dirs):
                    try: self.path(str((Path(parent)/name).relative_to(self.root)), directory=True)
                    except ValueError: continue
                    safe_dirs.append(name)
                dirs[:] = safe_dirs
                for name in sorted(files):
                    yield Path(parent)/name
        for candidate in candidates():
            scanned += 1
            if scanned > 2000 or total_bytes > 16*MAX_FILE or len(rows) >= 60:
                return dict(matches=rows, truncated=True, files_examined=scanned-1)
            try:
                p = self.path(str(candidate.relative_to(self.root)))
                if p.suffix.lower() in BINARY: continue
                data, text = self._read(p)
                total_bytes += len(data)
            except (ValueError, OSError, UnicodeError):
                continue
            for line_no, line in enumerate(text.splitlines(), 1):
                if query in line:
                    rows.append(dict(path=str(p.relative_to(self.root)), line=line_no, text=line[:180]))
                    if len(rows) >= 60:
                        return dict(matches=rows, truncated=True, files_examined=scanned)
        return dict(matches=rows, truncated=False, files_examined=scanned)

    def _write(self, target, before, after):
        if self.read_only:
            raise ValueError('file modifications are disabled')
        if len(after) > MAX_FILE:
            raise ValueError('new file exceeds 1 MiB')
        change_id = '%03d-%s' % (len(self.changes)+1, uuid.uuid4().hex[:8])
        folder = self.directory/'changes'/change_id
        folder.mkdir(parents=True)
        if before is not None:
            (folder/'before').write_bytes(before)
        (folder/'after').write_bytes(after)
        relative = str(target.relative_to(self.root))
        diff = ''.join(difflib.unified_diff((before or b'').decode('utf-8').splitlines(True),
            after.decode('utf-8').splitlines(True), fromfile=relative+' (before)', tofile=relative+' (after)'))
        (folder/'change.diff').write_text(diff, encoding='utf-8')
        record = dict(id=change_id, path=relative, before_sha256=sha(before) if before is not None else None,
                      after_sha256=sha(after), backup=str(folder), status='prepared')
        write_json(folder/'receipt.json',record)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Recheck after preparing audit files; never silently overwrite an intervening edit.
        self.path(relative)
        if before is None:
            with target.open('xb') as dest: dest.write(after)
        else:
            if target.read_bytes() != before:
                raise ValueError('file changed during edit; read it again')
            temporary = target.with_name(target.name+'.mana-'+uuid.uuid4().hex+'.tmp')
            try:
                with temporary.open('xb') as dest: dest.write(after)
                os.chmod(temporary, stat.S_IMODE(target.stat().st_mode))
                os.replace(temporary, target)
            finally:
                if temporary.exists(): temporary.unlink()
        record['status'] = 'applied'
        write_json(folder/'receipt.json',record)
        self.changes.append(record)
        self.read_hashes[str(target)] = sha(after)
        return dict(path=relative, sha256=sha(after), diff=diff[:MAX_OUTPUT], truncated=len(diff)>MAX_OUTPUT)

    def replace_text(self, path, old_text, new_text):
        if self.read_only: raise ValueError('file modifications are disabled')
        target = self.path(path)
        before, text = self._read(target)
        if self.read_hashes.get(str(target)) != sha(before):
            raise ValueError('read this file before editing; it may have changed')
        if not old_text or text.count(old_text) != 1:
            raise ValueError('old_text must occur exactly once; include more surrounding text')
        changed = text.replace(old_text, new_text, 1)
        # Retain an existing uniform CRLF convention.
        if b'\r\n' in before and before.count(b'\n') == before.count(b'\r\n'):
            changed = changed.replace('\n', '\r\n')
        return self._write(target, before, changed.encode('utf-8'))

    def create_file(self, path, content):
        if self.read_only: raise ValueError('file modifications are disabled')
        target = self.path(path)
        if target.exists(): raise ValueError('file already exists; read then replace_text')
        return self._write(target, None, content.encode('utf-8'))

    def run_command(self, name):
        if name not in self.commands:
            raise ValueError('unknown command; choose from: ' + ', '.join(self.commands))
        spec = self.commands[name]
        cwd = self.path(spec.get('cwd', '.'), directory=True)
        if not cwd.is_dir(): raise ValueError('command directory does not exist')
        started = time.monotonic()
        output, byte_count = bytearray(), [0]
        tree = ProcessTree('mana.agent.command_worker', dict(argv=spec['argv'], cwd=str(cwd)),
                           subprocess.PIPE, subprocess.STDOUT)
        def drain():
            while True:
                part = tree.proc.stdout.read(4096)
                if not part: break
                byte_count[0] += len(part)
                output.extend(part[:max(0, MAX_OUTPUT-len(output))])
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        timeout = min(self.command_timeout, spec.get('timeout_seconds', self.command_timeout))
        status = 'completed'
        try:
            deadline=time.monotonic()+timeout
            while tree.proc.poll() is None:
                if getattr(self,'check_cancel',None):self.check_cancel()
                remaining=deadline-time.monotonic()
                if remaining<=0:raise subprocess.TimeoutExpired(spec['argv'],timeout)
                try:tree.proc.wait(timeout=min(.2,remaining))
                except subprocess.TimeoutExpired:pass
        except subprocess.TimeoutExpired:
            status = 'timeout'
        finally:
            tree.close()  # Also stops descendants which outlive the command.
            reader.join(timeout=5)
            tree.proc.stdout.close()
        result = dict(name=name, status=status, exit_code=tree.proc.returncode,
                      output=output.decode('utf-8', 'replace'), truncated=byte_count[0] > MAX_OUTPUT,
                      output_bytes=byte_count[0], wall_seconds=time.monotonic()-started)
        self.command_results.append(result)
        return result

    def execute(self, call):
        from .protocol import validate_call, tool_definitions
        function = call['function']
        validate_call(function['name'], function['arguments'], tool_definitions(self.read_only, self.commands))
        try:
            value = getattr(self, function['name'])(**function['arguments'])
            return dict(ok=True, **value)
        except (ValueError, OSError, UnicodeError) as exc:
            return dict(ok=False, error=str(exc))
