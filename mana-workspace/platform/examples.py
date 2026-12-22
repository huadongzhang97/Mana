"""Install localized starter records once per workspace, without model or network calls."""

import hashlib
import json

GUIDES = {
    "en": (
        "Mana quick start", "Find a setting in the handbook",
        "How do I set RAM and VRAM limits?",
        [
            ("Memory limits.md", "Set RAM and VRAM limits in Settings → Local model memory. Drag each slider to a budget, save the limits, then reload your model to apply them."),
            ("Model folders.md", "In Model library, open Model folders and add the folder containing your weights. Refresh the list and choose Load model."),
            ("Knowledge in chat.md", "Select a knowledge base, upload a document and choose Upload and index. Use Link to this conversation to let chat retrieve relevant passages."),
        ],
    ),
    "zh-CN": (
        "Mana 入门手册", "从手册查找设置",
        "如何设置内存和显存上限？",
        [
            ("内存与显存.md", "打开「设置 → 本地模型内存」，分别拖动内存和显存滑块，保存上限。重新加载模型后，新预算生效。"),
            ("模型文件夹.md", "打开「模型库 → 模型文件夹」，添加存放权重的目录。刷新模型列表，选择模型并点击「加载模型」。"),
            ("对话中使用知识库.md", "选择知识库，上传文档并点击「上传并索引」。点击「绑定到当前对话」，回到对话即可根据相关段落提问。"),
        ],
    ),
}


def listed(store, tenant, kind, lang, profiles):
    if profiles:
        install(store, tenant, lang, profiles)
    return [row for row in store.list(tenant, kind) if row.get("sample_locale", lang) == lang]


def install(store, tenant, lang, profiles):
    key = "mana-starter-v1-" + lang
    kb_name, flow_name, question, docs = GUIDES[lang]
    kb = "guide-" + key
    flow = "flow-" + key
    original_nodes = [
        dict(id="question", kind="text", text=question, after=[], x=20, y=24),
        dict(id="passages", kind="search", text="", kb=kb, after=["question"], x=118, y=112),
    ]
    nodes = original_nodes + [dict(id="answer", kind="chat", text="", after=["question", "passages"], x=220, y=190)]
    with store.db() as db:
        marker = (tenant, "example-install", key)
        lookup = "SELECT body FROM objects WHERE tenant=? AND kind=? AND id=?"
        row = db.execute(lookup, marker).fetchone()
        if row and json.loads(row[0]).get("version") == 2:
            return
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute(lookup, marker).fetchone()
        store.put(tenant, "example-install", dict(id=key, version=2), db)
        if existing:
            record = db.execute(lookup, (tenant, "workflow", flow)).fetchone()
            if record:
                saved = json.loads(record[0])
                if saved.get("sample_locale") == lang and saved["nodes"] == original_nodes:
                    store.put(tenant, "workflow", dict(saved, nodes=nodes), db)
            return
        profile = next((name for name, p in profiles.items() if p["provider"] == "local"), next(iter(profiles)))
        store.put(tenant, "kb", dict(id=kb, name=kb_name, profile=profile, signature=None,
                                    sample_locale=lang, example_query=question), db)
        for name, text in docs:
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            store.put(tenant, "document", dict(id=kb + "-" + digest, kb=kb, name=name, chunks=1, digest=digest), db)
            db.execute("INSERT INTO chunks VALUES(?,?,?,?,?,?,NULL)", (tenant, kb, digest, 1, 0, text))
        store.put(tenant, "workflow", dict(id=flow, name=flow_name, nodes=nodes, sample_locale=lang), db)
