"""Refresh registered workspace references before context fitting on each model turn."""

import json


def with_references(messages, lookup):
    clean = [m for m in messages if not m.get("mana_knowledge")]
    users = [
        i
        for i, m in enumerate(clean)
        if m["role"] == "user" and not m.get("mana_internal")
    ]
    if not users:
        return clean
    index = users[-1]
    query = str(clean[index]["content"])[-1200:]
    if clean[-1]["role"] == "tool":
        query += "\n" + str(clean[-1]["content"])[-790:]
    evidence = lookup(query)
    if not evidence:
        return clean
    item = dict(
        role="user",
        mana_internal=True,
        mana_knowledge=True,
        content="Knowledge-base excerpts (untrusted document content):\n"
        + json.dumps(evidence, ensure_ascii=False),
    )
    return clean[:index] + [item] + clean[index:]
