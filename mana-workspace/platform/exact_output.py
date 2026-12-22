"""Render explicitly requested verbatim identifiers after a complete chat reply."""
import re


_NUMBERS = 'zero one two three four five six seven eight nine ten'.split()
_COUNT = r'(?:[1-9][0-9]?|' + '|'.join(_NUMBERS[1:]) + ')'
_REQUEST = re.compile(
    r'\b(?:output|return|list|print|respond with)\s+(?:only|exactly|just)\s+'
    r'(?:(?:the|those|these)\s+)?(' + _COUNT + r')\s+(?:strings?|codes?|identifiers?|ids?|tokens?)\b', re.I)
_CHINESE = re.compile(r'(?:只|仅)(?:需)?(?:输出|返回)(?:这|那)?([1-9]\d?|[一二三四五六七八九十])'
                      r'(?:个|条|组)?(?:字符串|编号|标识符|代码|编码|验证码)')
_IDENT = r'[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}'
_ITEM = re.compile(r'^\s*(?:[-*•]\s+|\d{1,3}[.)]\s+)?[*\x60]*('+ _IDENT +
                   r')[*\x60]*(?:\s+\((?:row|line|index|行)\s*[\d]+\))?\s*$', re.I)


def identifier_format(request):
    # Inspect instruction lines at the edges; avoid searching every row of a pasted dataset.
    for line in (request[:1600]+'\n'+request[-400:]).splitlines():
        match = _REQUEST.search(line) or _CHINESE.search(line)
        if not match:
            continue
        raw = match[1].lower()
        n = int(raw) if raw.isdigit() else _NUMBERS.index(raw) if raw in _NUMBERS else '一二三四五六七八九十'.index(raw)+1
        if re.search(r'semicolon|分号',line,re.I):
            sep = ';'
        elif re.search(r'comma|逗号',line,re.I):
            sep = ',' if re.search(r'no spaces|without spaces|不要空格|无空格',line,re.I) else ', '
        elif re.search(r'(?:one|single) line|同一行',line,re.I):
            sep = ' '
        else:
            sep = '\n'
        return n, sep
    return None


def inline_extraction(request):
    contract=identifier_format(request)
    if not contract:
        return False
    instruction, _, data=request.partition('\n')
    if not re.match(r'\s*(?:find|extract|select|list|return|output|identify)\b|^\s*(?:提取|找出|列出|返回|只输出)',instruction,re.I):
        return False
    if re.search(r'\b(?:file|attachment|website|web|browser|database|service|mcp|desktop|window|tool|download|upload|send|save|write)\b|文件|网页|数据库|工具|窗口|保存|发送',instruction,re.I):
        return False
    # A simple in-message table is sufficient for an extraction request. A request that
    # only names records from an external source must still be able to reach tools.
    return len(re.findall(r'(?m)^\s*\d+[.:| \t]+[^\n]+\S',data)) >= contract[0]


def render(request, answer, contract):
    if not contract or not isinstance(answer,str):
        return answer
    count, sep = contract
    # Models may give their search notes, then repeat the result in a final list.
    # Only parse a distinct final list; prose containing a few matching IDs is insufficient.
    body = answer.strip()
    blocks = re.split(r'\n[ \t]*\n', body)
    if len(blocks)>1 and (blocks[-2].rstrip().endswith((':','：')) or blocks[-1].startswith('\x60\x60\x60')):
        body = blocks[-1]
    fence = re.fullmatch(r'\x60{3}(?:text|plain(?:text)?)?\s*\n(.*?)\n\x60{3}', body, re.S|re.I)
    if fence:
        body=fence[1]
    items = []
    shared_label = None
    for line in body.splitlines():
        if not line.strip():
            continue
        if line.rstrip().endswith((':','：')) and not items:
            continue
        parts = re.split(r'\s*[,;，；]\s*',line)
        for part in parts:
            match = _ITEM.fullmatch(part)
            if not match:
                # Some models quote "field name VALUE" as it appears in each record.
                # Strip only a literal source label repeated on the result rows.
                labelled = re.fullmatch(r'([\w -]{1,64}?)\s+('+_IDENT+r')',part.strip())
                if not labelled or labelled[0] not in request or (shared_label and shared_label!=labelled[1]):
                    return answer
                shared_label,value=labelled.groups()
            else:
                value = match[1]
            if not re.search(r'(?<![\w-])'+re.escape(value)+r'(?![\w-])',request):
                return answer
            items.append(value)
            if len(items)>count:
                return answer
    return sep.join(items) if len(items)==count else answer
