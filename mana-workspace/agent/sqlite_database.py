"""Build a new workspace database from CSVs and model-supplied SELECT queries."""
from contextlib import closing
import csv
from decimal import Decimal, ROUND_HALF_UP, InvalidOperation
import io
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time


def identifier(name):
    if not name or '\0' in name:
        raise ValueError('SQLite table and column names must be nonempty')
    return '"' + name.replace('"', '""') + '"'


# Match quoted strings, identifiers and comments first: a macro appearing in
# those positions is data. Expanded SQL uses only persistent SQLite builtins.
_NAME = r'(?:"(?:""|[^"])+"|\w+)'
_CALENDAR_TOKEN = re.compile(fr"""'(?:''|[^'])*'|"(?:""|[^"])*"|`[^`]*`|\[[^\]]*\]|--[^\n]*|/\*.*?\*/|\bcalendar_days\s*\(\s*({_NAME})\s*\.\s*({_NAME})\s*\)""", re.I|re.S)


def expand_calendar(query, sources):
    spans=[]
    def expand(match):
        table,column=match.groups()
        if table is None:
            return match[0]
        table,column=(s[1:-1].replace('""','"') if s.startswith('"') else s for s in (table,column))
        if column.casefold() not in sources.get(table.casefold(),set()):
            raise ValueError('calendar_days expects an imported table and its date column, using original names')
        date='date('+identifier(column)+')'
        value='(SELECT julianday(MAX('+date+'))-julianday(MIN('+date+'))+1 FROM '+identifier(table)+')'
        spans.append(value)
        return value
    return _CALENDAR_TOKEN.sub(expand,query),spans


def bind_confirmed_calendar(query, date_columns, fields):
    """Bind a plain grouped date divisor to the confirmed table-wide period.

    Recognize only a direct SELECT with an unambiguous source and output alias.
    Complex expressions can specify the source explicitly with calendar_days.
    """
    if not fields or re.search(r"""['"`\[;]|--|/\*""",query):
        return query
    column=r'(?P<source>(?:\w+\.)?\w+)'
    first=r'julianday\(\s*(?:date\(\s*)?MAX\(\s*'+column+r'\s*\)\s*\)?\s*\)'
    last=r'julianday\(\s*(?:date\(\s*)?MIN\(\s*(?P=source)\s*\)\s*\)?\s*\)'
    aliases='|'.join(re.escape(f) for f in fields)
    suffix=r'(?=\s*(?:,\s*\d+\s*\))?\s+AS\s+(?:'+aliases+r')\b)'
    def replace(match):
        name=match['source'].rsplit('.',1)[-1]
        candidates=[t for t,cols in date_columns.items() if name.casefold() in cols
                    and re.search(r'\b(?:from|join)\s+'+re.escape(t)+r'\b',query,re.I)]
        if len(candidates)!=1:
            return match[0]
        if match.groupdict().get('table') and match['table'].casefold()!=candidates[0]:
            return match[0]
        return '/ calendar_days('+candidates[0]+'.'+name+')'
    global_span=r'\(\s*select\s+'+first+r'\s*-\s*'+last+r'\s*\+\s*1\s+from\s+(?P<table>\w+)\s*\)'
    query=re.sub(r'/\s*'+global_span+suffix,replace,query,flags=re.I)
    if len(re.findall(r'\bselect\b',query,re.I))!=1:
        return query
    for divisor in (r'\(\s*'+first+r'\s*-\s*'+last+r'\s*\+\s*1\s*\)',
                    r'count\(\s*distinct\s+'+column+r'\s*\)'):
        query=re.sub(r'/\s*'+divisor+suffix,replace,query,flags=re.I)
    return query


def column_type(values):
    present = [v for v in values if v != '']
    if not present or any(not re.fullmatch(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?', v) for v in present):
        return 'TEXT'
    if any('.' in v for v in present):
        return 'REAL'
    return 'INTEGER' if all(len(v) <= 20 and -(2**63) <= int(v) < 2**63 for v in present) else 'TEXT'


def create_database(tools, path, files, views=(), decimal_places=None):
    if tools.read_only:
        raise ValueError('file modifications are disabled')
    dest = tools.path(path)
    if dest.exists():
        raise ValueError('destination exists; inspect it before choosing an update')
    if not files or dest.suffix.lower() not in ('.db', '.sqlite', '.sqlite3'):
        raise ValueError('provide CSV paths and a new SQLite database path')
    if decimal_places is not None and not 0 <= decimal_places <= 15:
        raise ValueError('decimal_places must be 0..15')
    scale = Decimal(1).scaleb(-decimal_places) if decimal_places is not None else None
    objects = {}
    date_columns = {}
    size = 0
    fd, temporary = tempfile.mkstemp(dir=dest.parent)
    os.close(fd)
    try:
        with closing(sqlite3.connect(temporary)) as db, db:
            if hasattr(db,'setlimit'):
                db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,1024*1024)
            for file in files:
                source = tools.path(file)
                if source.suffix.lower() != '.csv':
                    raise ValueError('expected a CSV file')
                raw, _ = tools._read(source)
                size += len(raw)
                if size > 32 * 1024 * 1024:
                    raise ValueError('CSV inputs exceed 32 MiB')
                reader = csv.reader(io.StringIO(raw.decode('utf-8-sig'), newline=''), strict=True)
                columns = next(reader, [])
                if not columns or any(not c for c in columns):
                    raise ValueError(f'{file} needs a header with a name for each column')
                rows = [row for row in reader if row]
                if any(len(row) != len(columns) for row in rows):
                    raise ValueError(f'{file} has a row of a different width from its header')
                types = [column_type(row[i] for row in rows) for i in range(len(columns))]
                table = identifier(source.stem)
                date_columns[source.stem.casefold()]={c.casefold() for i,c in enumerate(columns)
                    if types[i]=='TEXT' and any(row[i] for row in rows) and
                    all(re.fullmatch(r'\d{4}-\d{2}-\d{2}(?:[T ].+)?',row[i]) for row in rows if row[i])}
                schema = ', '.join(identifier(c)+' '+kind for c,kind in zip(columns,types))
                db.execute(f'CREATE TABLE {table} ({schema})')
                if scale is not None:
                    for row in rows:
                        for i, kind in enumerate(types):
                            if kind=='REAL' and row[i]:
                                row[i] = str(Decimal(row[i]).quantize(scale, rounding=ROUND_HALF_UP))
                marks = ','.join('?' for _ in columns)
                db.executemany(f'INSERT INTO {table} VALUES ({marks})',rows)
                objects[source.stem] = dict(columns=columns, rows=db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0])
            # Views are issued as individual CREATE VIEW ... AS statements; SQLite
            # parses the SELECT. Restrict evaluation to ordinary imported objects.
            db.execute('PRAGMA trusted_schema=OFF')
            allowed = {name.lower() for name in objects}
            sources={name.casefold():{col.casefold() for col in info['columns']} for name,info in objects.items()}
            functions = set('abs avg cast ceil coalesce count date datetime floor glob group_concat ifnull iif instr julianday lag lead length like lower ltrim max min nullif printf rank replace round row_number rtrim strftime substr sum time total trim typeof unixepoch upper'.split())
            def view_read(action, table, column, database, origin):
                if action == sqlite3.SQLITE_READ and (table or '').lower() in allowed and database in ('main',None):
                    return sqlite3.SQLITE_OK
                if action == sqlite3.SQLITE_FUNCTION and (column or '').lower() in functions:
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_OK if action==sqlite3.SQLITE_SELECT else sqlite3.SQLITE_DENY
            deadline = time.monotonic() + tools.command_timeout
            def interrupt():
                if getattr(tools,'check_cancel',None):
                    tools.check_cancel()
                return int(time.monotonic()>deadline)
            db.set_progress_handler(interrupt,10000)
            for view in views:
                name,query=view['name'],view['query']
                required=getattr(tools,'reporting_calendar_fields',set())
                query=bind_confirmed_calendar(query,date_columns,required)
                query,spans=expand_calendar(query,sources)
                db.execute('CREATE VIEW '+identifier(name)+' AS '+query)
                allowed.add(name.lower())
                db.set_authorizer(view_read)
                try:
                    cur=db.execute('SELECT * FROM '+identifier(name)+' LIMIT 3')
                    columns=[col[0] for col in cur.description]
                    if not spans and {c.casefold() for c in columns} & {f.casefold() for f in required}:
                        raise ValueError('The confirmed denominator spans the entire reporting period. In this view use calendar_days(table.column) with the original date table and column. Group-local MIN/MAX and counts of distinct recorded dates can omit zero-sale days. The database has not been published.')
                    sample=[[('<blob: %d bytes>'%len(v) if isinstance(v,bytes) else v[:256] if isinstance(v,str) else v)
                             for v in row] for row in cur.fetchall()]
                    objects[name]=dict(columns=columns, sample=sample)
                finally:
                    # Python 3.9 registers None as a callback instead of disabling it.
                    db.set_authorizer(lambda *_: sqlite3.SQLITE_OK)
            if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
                raise ValueError('SQLite integrity check failed')
        # Publish only the fully checked database, never overwrite a concurrent creator.
        tools.path(path)
        if os.name == 'nt':
            os.rename(temporary,dest)
        else:
            os.link(temporary,dest)
        return dict(path=path,objects=objects,integrity='ok')
    except (csv.Error, sqlite3.Error, sqlite3.Warning, InvalidOperation) as exc:
        raise ValueError(str(exc)) from exc
    finally:
        Path(temporary).unlink(missing_ok=True)
