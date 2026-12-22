"""Exercise an isolated workspace service through HTTP and optionally a real browser."""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--browser", action="store_true")
    parser.add_argument("--require-key", action="store_true", help="Exercise the optional personal login")
    parser.add_argument("--port", type=int, help="Pass an explicit port instead of testing the default launch")
    parser.add_argument("--occupy-port", action="store_true", help="Hold the preferred port open to exercise fallback")
    parser.add_argument("--desktop", action="store_true", help="Verify the trusted desktop profile through the workspace API")
    parser.add_argument("--model-root", type=Path)
    parser.add_argument(
        "--model-name",
        help="Optionally generate eight tokens on a specific local model",
    )
    args = parser.parse_args()
    with ExitStack() as stack, tempfile.TemporaryDirectory() as data:
        root = Path(data)
        models = args.model_root.resolve() if args.model_root else root / "models"
        if not args.model_root:
            models.mkdir()
        blocked = None
        requested = args.port
        if args.occupy_port:
            blocked = stack.enter_context(
                socket.create_server(("127.0.0.1", requested if requested is not None else 18090))
            )
            if requested == 0:
                requested = blocked.getsockname()[1]
        command = (
            [str(args.binary.resolve())]
            if args.binary
            else [sys.executable, "-B", "-m", "mana.platform.cli"]
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        env.pop("MANA_MODEL_ROOTS", None)
        env.pop("MANA_ENGINE_MODEL_ROOTS", None)
        if args.binary:
            env["MANA_RUNTIME_ROOT"] = str(root / "empty-runtime")
            env["MANA_ENGINE_RUNTIME_ROOT"] = str(root / "empty-mana_engine")
        root_dir = Path(__file__).resolve().parents[1]
        with (root / "server.log").open("wb") as log:
            proc = subprocess.Popen(
                command
                + [
                    *(["--port", str(requested)] if requested is not None else []),
                    "--data-dir",
                    data,
                    *(["--require-key"] if args.require_key else []),
                    *(["--agent-profile", str(root_dir / "configs/agents/desktop.json")] if args.desktop else []),
                    "--parent-stdin",
                ],
                stdin=subprocess.PIPE,
                stdout=log,
                stderr=log,
                env=env,
                cwd=root_dir,
            )
            try:
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    output = (root / "server.log").read_text(encoding="utf-8", errors="replace")
                    if proc.poll() is not None:
                        raise RuntimeError(output[-3000:])
                    match = re.search(r"^Workspace: (http://127\.0\.0\.1:(\d+))$", output, re.MULTILINE)
                    if match:
                        origin = match[1]
                        if blocked and int(match[2]) == blocked.getsockname()[1]:
                            raise AssertionError("workspace advertised the occupied port")
                        break
                    time.sleep(0.2)
                else:
                    raise TimeoutError("workspace did not announce its listening address")
                print("Verified startup address:", origin, flush=True)
                with httpx.Client(base_url=origin, timeout=90, trust_env=False) as c:
                    deadline = time.monotonic() + 180
                    while time.monotonic() < deadline:
                        if proc.poll() is not None:
                            raise RuntimeError(
                                (root / "server.log").read_text(errors="replace")[
                                    -3000:
                                ]
                            )
                        try:
                            if c.get("/auth/methods").status_code == 200:
                                break
                        except httpx.ConnectError:
                            pass
                        time.sleep(0.2)
                    else:
                        raise TimeoutError("workspace startup")
                    key_path = root / "access.key"
                    assert key_path.exists() == args.require_key
                    banner = (root / "server.log").read_text(encoding="utf-8", errors="replace")
                    assert ("Local login key file:" in banner) == args.require_key
                    if args.require_key:
                        assert c.get("/api/me").status_code == 401
                        key = key_path.read_text().strip()
                        c.headers["authorization"] = "Bearer " + key

                    def send(method, path, **kwargs):
                        response = c.request(method, path, **kwargs)
                        response.raise_for_status()
                        return response.json()

                    account = send("GET", "/api/me")
                    assert account["admin"] and account["login_required"] == args.require_key
                    assert send("GET", "/api/models")["can_edit_folders"]
                    assert send("GET", "/api/model-folders")["roots"] == []
                    assert send("GET", "/api/models")["data"] == []
                    browsed = send("POST", "/api/model-folders/browse", json={"path": str(models)})
                    assert browsed["path"] == str(models)
                    send("POST", "/api/model-folders", json={"roots": [str(models)]})
                    assert send("GET", "/api/model-folders")["roots"] == [str(models)]
                    assert isinstance(send("GET", "/api/models")["data"], list)
                    tools = send("GET", "/api/admin/tools")
                    assert len(tools["tools"]) > 5, tools
                    assert {"desktop_observe","desktop_control"} <= set(tools["tools"])
                    assert ("browser_navigate" in tools["tools"]) == (not args.desktop)
                    kb = send("POST", "/api/knowledge", json={"name": "manual"})["id"]
                    doc = send(
                        "POST",
                        "/api/knowledge/" + kb + "/documents",
                        files={
                            "file": ("notes.txt", b"Saturn is the planet with rings.")
                        },
                    )
                    send("PUT", "/api/bindings/app/demo", json={"knowledge": [kb]})
                    hits = send(
                        "POST",
                        "/api/knowledge/" + kb + "/search",
                        json={"query": "which planet has rings?"},
                    )
                    assert hits[0]["file"] == doc["digest"]
                    assert send("GET", "/api/bindings/app/demo")["knowledge"] == [kb]
                    plan = send(
                        "POST",
                        "/api/workflows",
                        json={
                            "name": "test",
                            "nodes": [
                                {
                                    "id": "query",
                                    "kind": "search",
                                    "kb": kb,
                                    "text": "rings",
                                }
                            ],
                        },
                    )
                    run = send("POST", "/api/workflows/" + plan["id"] + "/run")["id"]
                    for _ in range(40):
                        item = next(
                            r for r in send("GET", "/api/runs") if r["id"] == run
                        )
                        if item["status"] == "done":
                            break
                        if item["status"] == "failed":
                            raise RuntimeError(item.get("error"))
                        time.sleep(0.25)
                    assert item["status"] == "done"
                    assert send("GET", "/api/admin/metrics")["activity"]
                    assert "/api/admin/tools" in send("GET", "/openapi.json")["paths"]
                    if args.model_name:
                        entry = next(
                            m
                            for m in send("GET", "/api/models")["data"]
                            if m["name"] == args.model_name and m["available"]
                        )
                        send(
                            "POST",
                            "/api/models/load",
                            json=dict(
                                id=entry["id"],
                                settings=dict(
                                    context=2048, ram_gib=8, gpu_gib=5, cpu_threads=4
                                ),
                            ),
                        )
                        for _ in range(360):
                            state = send("GET", "/api/status")
                            if state["state"] == "ready":
                                break
                            if state["state"] not in ("loading", "starting"):
                                logfile = Path(state.get("log") or root / "worker.log")
                                tail = (
                                    logfile.read_text(errors="replace")[-2300:]
                                    if logfile.is_file()
                                    else ""
                                )
                                raise RuntimeError(str(state.get("error")) + tail)
                            time.sleep(0.5)
                        else:
                            raise TimeoutError("native model startup")
                        answer = send(
                            "POST",
                            "/api/chat/completions",
                            json=dict(
                                app="demo",
                                model=entry["id"],
                                max_tokens=8,
                                messages=[
                                    dict(role="user", content="Which planet has rings?")
                                ],
                            ),
                        )
                        assert (
                            answer["sources"]
                            and answer["usage"]["completion_tokens"] > 0
                        ), answer
                        print(
                            "Generated",
                            answer["usage"]["completion_tokens"],
                            "tokens with",
                            entry["name"],
                            "and retrieved",
                            len(answer["sources"]),
                            "passages",
                        )
                        send("POST", "/api/models/unload", json={})
                    if args.browser:
                        from playwright.sync_api import sync_playwright, expect

                        with sync_playwright() as pw:
                            with pw.chromium.launch(
                                channel="msedge" if os.name == "nt" else None,
                                headless=True,
                            ) as browser:
                                context = browser.new_context(locale="en-US")
                                page = context.new_page()
                                errors = []
                                page.on(
                                    "pageerror", lambda error: errors.append(str(error))
                                )
                                page.goto(origin)
                                if args.require_key:
                                    expect(page.get_by_role("heading", name="Sign in to your workspace")).to_be_visible()
                                    page.locator("#ui-language").select_option("zh-CN")
                                    expect(page.get_by_role("heading", name="登录工作区")).to_be_visible()
                                    page.locator("#token").fill(key)
                                    page.locator("#keyform button").click()
                                expect(page.locator("#composer")).to_be_visible()
                                with page.context.new_page() as docs_page:
                                    docs_page.goto(origin + "/docs")
                                    expect(docs_page.locator(".swagger-ui .info .title")).to_contain_text("Mana")
                                    expect(docs_page.locator(".opblock-summary").first).to_be_visible()
                                expect(page.locator("#login")).to_be_hidden()
                                page.locator("#preferences").click()
                                assert page.locator("#logout").is_visible() == args.require_key
                                ram = page.locator("#ram-limit")
                                vram = page.locator("#vram-limit")
                                save = page.locator("#save-model-settings")
                                expect(ram).to_be_enabled()
                                expect(ram).to_have_value("0")
                                expect(vram).to_have_value("0")
                                hw = send("GET", "/api/system")
                                assert abs(float(ram.get_attribute("max")) - hw["memory"]["total_bytes"] / 2**30) < 1e-8
                                ram.press("ArrowRight")
                                gpu_limit = None
                                if hw["gpu"]:
                                    assert abs(float(vram.get_attribute("max")) - hw["gpu"]["total_bytes"] / 2**30) < 1e-8
                                    vram.press("ArrowRight")
                                    gpu_limit = .25
                                else:
                                    expect(vram).to_be_disabled()
                                save.click()
                                expect(page.locator("#model-settings-status")).to_have_text(re.compile(".+"))
                                memory_url = origin + "/api/settings/memory-limits"
                                assert page.request.get(memory_url).json() == {"ram_gib": .25, "gpu_gib": gpu_limit}
                                page.locator("#settings-dialog [data-close]").click()
                                page.locator("#preferences").click()
                                expect(ram).to_be_enabled()
                                expect(ram).to_have_value("0.25")
                                expect(vram).to_have_value("0.25" if gpu_limit else "0")
                                ram.press("Home")
                                if gpu_limit:
                                    vram.press("Home")
                                save.click()
                                expect(page.locator("#model-settings-status")).to_have_text(re.compile(".+"))
                                assert page.request.get(memory_url).json() == {"ram_gib": None, "gpu_gib": None}
                                page.locator("#settings-dialog [data-close]").click()
                                page.locator("#ui-language").select_option("en")
                                expect(page.locator('[data-tab="Files"], #task-nav')).to_have_count(0)
                                page.locator("#preferences").click()
                                page.locator("#file-storage summary").click()
                                expect(page.locator("#file-storage #upload")).to_be_visible()
                                page.locator("#settings-dialog [data-close]").click()
                                for label in ("Knowledge bases", "Workflows", "Administration", "Chat"):
                                    tab = page.locator("#tabs").get_by_role("button", name=label, exact=True)
                                    tab.click()
                                    expect(tab).to_have_class(re.compile(r"\bactive\b"))
                                    assert not page.evaluate(r"() => /\p{Script=Han}/u.test(document.body.innerText)")
                                page.locator("#ui-language").select_option("zh-CN")
                                expect(page.locator(".topbar #model-picker")).to_have_count(0)
                                page.locator("#preferences").click()
                                page.locator("#model-folders").click()
                                picker = page.get_by_role("dialog", name="模型文件夹")
                                shelf = root / "自选模型 library"
                                variant = shelf / "Qwen-folder-fixture"
                                variant.mkdir(parents=True)
                                (variant / "model.gguf").write_bytes(b"discovery fixture")
                                picker.locator("[data-path]").fill(str(shelf))
                                picker.locator("[data-add]").click()
                                expect(picker.locator("[data-roots]")).to_contain_text(str(shelf))
                                picker.locator("[data-save]").click()
                                expect(picker).to_have_count(0)
                                expect(page.locator("#model")).not_to_contain_text(variant.name)
                                page.locator("#settings-dialog [data-close]").click()
                                assert str(shelf) in send("GET", "/api/model-folders")["roots"]
                                page.locator('[data-tab="Model library"]').click()
                                invalid_model = page.locator("#installed-models .model-item").filter(has_text=variant.name)
                                expect(invalid_model).to_contain_text("GGUF 权重不完整")
                                expect(invalid_model.get_by_role("button", name="加载模型")).to_be_disabled()
                                page.get_by_role(
                                    "button", name="知识库", exact=True
                                ).click()
                                page.locator("#kb").select_option(kb)
                                page.locator("#query").fill("rings")
                                page.locator("#search").click()
                                expect(page.locator("#hits")).to_contain_text("Saturn")
                                page.locator("#query").fill("unfinished question")
                                for language in ("en", "zh-CN"):
                                    page.locator("#ui-language").select_option(language)
                                    expect(page.locator("html")).to_have_attribute("lang", language)
                                    expect(page.locator("#knowledge-view")).to_be_visible()
                                    expect(page.locator("#kb")).to_have_value(kb)
                                    expect(page.locator("#query")).to_have_value("unfinished question")
                                    expect(page.locator("#hits details[open]")).to_contain_text("Saturn")
                                page.get_by_role(
                                    "button", name="工作流", exact=True
                                ).click()
                                page.locator("#newflow").click()
                                page.locator("#palette").get_by_role(
                                    "button", name="文本", exact=True
                                ).click()
                                expect(page.locator("#board .step")).to_have_count(1)
                                page.locator("#saveflow").click()
                                expect(page.locator("#flows option")).to_have_count(4)
                                page.get_by_role(
                                    "button", name="管理", exact=True
                                ).click()
                                page.locator("#loadtools").click()
                                expect(
                                    page.locator("#tools input").first
                                ).to_be_visible()
                                if args.require_key:
                                    page.locator("#preferences").click()
                                    expect(ram).to_be_enabled()
                                    page.wait_for_load_state("networkidle")
                                    page.locator("#logout").click()
                                    expect(page.get_by_role("heading", name="登录工作区")).to_be_visible()
                                    assert page.request.get(origin + "/api/me").status == 401
                                assert not errors, errors
                    print(
                        "OK: authenticated model worker, tools, local embedding ingestion and search, bindings, workflow, usage, OpenAPI"
                        + (", browser UI" if args.browser else ""),
                        flush=True,
                    )
            finally:
                proc.stdin.close()
                proc.wait(120)


if __name__ == "__main__":
    main()
