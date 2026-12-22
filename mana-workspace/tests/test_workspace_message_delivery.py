"""Use the actual workspace HTTP service and composer with a controllable model worker."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest

from tests.test_personal_sharing import Worker, workspace

try:
    from playwright.sync_api import sync_playwright, Error, expect
except ImportError:
    sync_playwright = None


def controlled_worker():
    class Controlled(Worker):
        release = threading.Event()
        started = threading.Event()
        chats = []
        fail_first = False
        tasks = []
        guidance = []
        answers = []
        events = []
        loads = []
        info = {"id": "fixture", "name": "Fixture", "available": True, "capabilities": {"agent_tools": True}}
        other_models = []
        job = {"id": "fixture-job", "status": "running", "attempts": ["a"]}

        def do_GET(self):
            if self.path == "/api/status":
                self.send_body(json.dumps({"state": "ready", "model": self.info, "busy": getattr(self, "model_busy", False)}))
            elif self.path == "/api/models":
                self.send_body(json.dumps({"data": [self.info, *self.other_models]}))
            elif self.path == "/api/agent/activity":
                self.send_body(json.dumps({"id":"fixture-job","items":[{"device":"browser","tool":"browser_navigate","active":True}]}))
            elif self.path == "/api/agent/tools":
                self.send_body(json.dumps({"tools":["browser_navigate","desktop_windows"],"disabled":[]}))
            elif self.path.startswith("/api/agent/sessions/fixture-job/events?"):
                self.send_body(json.dumps({"events":self.events, "attempt":"a", "cursor":len(self.events)}))
            elif self.path == "/api/agent/sessions/fixture-job":
                self.send_body(json.dumps(dict(self.job, status="completed" if self.release.is_set() else self.job["status"])))
            elif self.path == "/api/agent/sessions/fixture-job/artifacts/a/file-"+"a"*32+".txt":
                self.send_body("report bytes","text/plain")
            else:
                super().do_GET()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/api/models/load":
                self.loads.append(body)
                self.info["settings"] = body["settings"]
                self.send_body(json.dumps({"state":"ready", "model":self.info}))
            elif self.path.endswith("/answer"):
                self.answers.append(body)
                question=next(q for q in self.job["interactions"] if q["id"]==body["id"])
                if question["kind"]=="question":
                    history=self.job.setdefault("conversation",[dict(attempt="a",questions=[])])
                    history[-1]["questions"].append(dict(id=question["id"],question=question["payload"]["question"],answer=body["text"]))
                self.job["interactions"] = [q for q in self.job["interactions"] if q["id"] != body["id"]]
                self.send_body('{"ok":true}')
            elif self.path=="/api/agent/sessions/fixture-job/cancel":
                self.job.update(status="cancelled",interactions=[])
                self.send_body('{"ok":true}')
            elif self.path.endswith("/steer"):
                self.guidance.append(body["text"])
                self.send_body('{"queued":true}')
            elif self.path in ("/api/agent/sessions", "/api/agent/sessions/fixture-job/continue"):
                self.tasks.append((self.path, body["task"]))
                self.send_body(json.dumps(self.job))
            elif self.path == "/v1/chat/completions":
                self.chats.append(body["messages"])
                if body["messages"][-1]["content"]=="Inspect with malformed selection":
                    from mana.agent.openai_protocol import parse_completion
                    malformed='<tool_call><function=use_workspace_tools><parameter=action>untrusted</parameter></function></tool_call>'
                    try:parse_completion(dict(text=malformed,agent_protocol='native'),body['tools'])
                    except ValueError as exc:
                        data=dict(error=str(exc),code="invalid_tool_call",model="fixture",
                                  usage=dict(prompt_tokens=3,completion_tokens=2,total_tokens=5))
                    else:raise AssertionError('Malformed selection was accepted')
                    if body.get("stream"):
                        self.send_body("data: "+json.dumps(data)+"\n\n","text/event-stream")
                    else:
                        self.send_response(503);self.send_header("Content-Type","application/json");self.end_headers()
                        self.wfile.write(json.dumps(data).encode())
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                def chunk(data):
                    self.wfile.write(("data: " + json.dumps(data) + "\n\n").encode())
                    self.wfile.flush()
                try:
                    if body.get("tools") and body["messages"][-1]["content"] in ("Inspect","Inspect this"):
                        assert body["tools"][0]["function"]["name"]=="use_workspace_tools"
                        chunk({"choices":[{"delta":{"tool_calls":[{"type":"function","function":{
                            "name":"use_workspace_tools","arguments":"{}"}}]}}]})
                        chunk({"choices":[{"delta":{},"finish_reason":"tool_calls"}],"model":"fixture",
                               "usage":{"prompt_tokens":3,"completion_tokens":1}})
                        self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                        return
                    chunk({"choices": [{"delta": {"content": "draft"}}]})
                    self.started.set()
                    self.release.wait(20)
                    if self.fail_first and len(self.chats) == 1:
                        chunk({"error": "injected worker failure"})
                        return
                    text = body["messages"][-1]["content"]
                    chunk({"choices": [{"delta": {}, "finish_reason": "stop"}], "model": "fixture",
                           "usage": {"prompt_tokens": 3, "completion_tokens": 1}, "mana_text": "Answer to " + text})
                    self.wfile.write(b"data: [DONE]\n\n")
                except (ConnectionError, OSError):
                    pass
            else:
                self.send_error(404)
    return Controlled


@unittest.skipUnless(sync_playwright, "requires Playwright and Chromium")
class MessageDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.worker = controlled_worker()
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.host = self.stack.enter_context(workspace(root, worker_type=self.worker))
        pw = self.stack.enter_context(sync_playwright())
        try:
            browser = self.stack.enter_context(pw.chromium.launch(channel="msedge" if os.name == "nt" else None))
        except Error as exc:
            if "Executable doesn't exist" in str(exc):
                self.skipTest("Chromium is unavailable")
            raise
        self.stack.callback(self.worker.release.set)
        self.page = browser.new_page(locale="en-US")
        self.page.goto(str(self.host.base_url))
        expect(self.page.locator("#model")).to_have_value("fixture")

    def send(self, text):
        self.page.locator("#prompt").fill(text)
        self.page.locator("#prompt").press("Enter")

    def test_published_attachment_download_survives_reload_and_rejects_drafts(self):
        self.send("Create and attach a file named report.txt.")
        expect(self.page.locator("#messages .task-stage")).to_be_visible()
        name='file-'+'a'*32+'.txt'
        self.worker.job['result']=dict(final_answer='Report ready.',artifacts=[
            dict(name=name,display_name='report.txt',bytes=12)])
        self.worker.release.set()
        link=self.page.locator('.delivered-file')
        expect(link).to_have_count(1)
        self.page.reload()
        expect(link).to_have_text("report.txtDownload")
        with self.page.expect_download() as received:
            link.click()
        self.assertEqual(received.value.suggested_filename,'report.txt')
        self.assertEqual(received.value.path().read_bytes(),b'report bytes')
        url=link.evaluate("a => a.href")
        self.assertEqual(self.page.request.get(url.replace('a'*32,'b'*32)).status,404)
        self.assertEqual(self.page.request.get(url.replace('/a/','/old/')).status,404)
        self.worker.job['result']['artifacts'][0]['bytes']=20
        self.assertEqual(self.page.request.get(url).status,502)

    def test_stop_stream_preserves_partial_reply_and_pauses_queue(self):
        self.send("First reply")
        expect(self.page.locator(".live-reply")).to_have_text("draft")
        self.page.locator("#prompt").fill("Later")
        self.page.locator("#send-followup").click()
        stop=self.page.get_by_role("button",name="Stop reply",exact=True)
        expect(stop).to_be_enabled()
        stop.click()
        expect(self.page.locator("#messages")).to_contain_text("Reply stopped")
        expect(self.page.locator("#messages .assistant")).to_contain_text("draft")
        expect(self.page.get_by_role("button",name="Send queued messages")).to_be_visible()
        self.page.reload()
        expect(self.page.locator("#messages")).to_contain_text("Reply stopped")
        self.assertEqual(len(self.worker.chats),1)

    def test_stop_pending_tool_task(self):
        self.worker.job.update(interactions=[{"kind":"question","status":"pending","id":"q",
                                               "payload":{"question":"Which file?"}}])
        self.send("Inspect")
        expect(self.page.get_by_label("Which file?")).to_be_visible()
        self.page.get_by_role("button",name="Stop task",exact=True).click()
        expect(self.page.locator("#messages")).to_contain_text("cancelled")
        expect(self.page.locator("#send")).to_have_attribute("aria-label","Send message")
        self.assertEqual(self.worker.job["status"],"cancelled")

    def test_history_opens_at_end_and_reader_can_jump_back(self):
        self.send("Long message\n"+"line of history\n"*120)
        expect(self.page.locator(".live-reply")).to_have_text("draft")
        scroll=self.page.locator("#thread-scroll")
        jump=self.page.get_by_role("button",name="Jump to latest message")
        scroll.evaluate("s=>s.scrollTop=0")
        expect(jump).to_be_visible()
        self.worker.release.set()
        expect(self.page.locator("#messages .assistant")).to_contain_text("Answer to")
        expect(jump).to_be_visible()
        self.assertLess(scroll.evaluate("s=>s.scrollTop"),20)
        jump.click()
        expect(jump).to_be_hidden()
        scroll.evaluate("s=>s.scrollTop=0")
        expect(jump).to_be_visible()
        self.page.reload()
        expect(self.page.locator("#messages .assistant")).to_contain_text("Answer to")
        expect(jump).to_be_hidden()
        self.page.wait_for_function("s=>s.scrollHeight-s.scrollTop-s.clientHeight<2",arg=scroll.element_handle())

    def test_settings_follow_selected_model_and_release_reload_after_busy_turn(self):
        self.worker.model_busy = True
        expect(self.page.locator(".topbar select#model, .topbar #model-picker")).to_have_count(0)
        self.page.locator("#preferences").click()
        panel = self.page.locator("#settings-dialog #model-settings")
        expect(panel.locator("#model")).to_have_value("fixture")
        expect(panel.locator("#ram-limit")).to_be_visible()
        expect(panel.locator("#vram-limit")).to_be_visible()
        panel.locator("#context-auto").check()
        expect(panel.locator("#context-minimum")).to_be_visible()
        expect(panel.locator("#loadmodel")).to_be_disabled()
        self.worker.model_busy = False
        expect(panel.locator("#loadmodel")).to_be_enabled(timeout=6000)

    def test_flash_1214_catalog_and_dspark(self):
        from mana.serving.library import CATALOG
        key = "DeepSeek-V4.1-Flash-1214"
        page = self.page
        item = next(row for row in CATALOG if row["model"] == key and row["variant"] == "UD-IQ2_XXS")
        model = dict(id="fixture", name=key+"-UD-IQ2_XXS", family="deepseek41", format="gguf",
                     bytes=item["weight_bytes"], available=True, speculative=False,
                     auxiliary=dict(**item["draft"], model=key, state="missing",repo=item["repo"]))
        page.route("**/api/models", lambda r:r.fulfill(json=dict(data=[model],can_edit_folders=True)))
        page.route("**/api/library", lambda r:r.fulfill(json=dict(catalog=CATALOG,roots=["disk"],transfer=dict(jobs=[]))))
        page.route("**/api/library/dependencies", lambda r:r.fulfill(json=dict(state="idle")))
        received=[]
        def accept(route):
            received.append(route.request.post_data_json)
            route.fulfill(json=dict(jobs=[]))
        page.route("**/api/library/download",accept)
        page.route("**/api/library/auxiliary",accept)
        page.reload()
        page.locator("#preferences").click()
        expect(page.get_by_role("switch",name="Enable DSpark")).to_be_disabled()
        page.keyboard.press("Escape")
        page.locator('[data-tab="Model library"]').click()
        page.locator(f'#catalog-models input[value="{key}"]').check()
        expect(page.locator("#download-draft-note")).to_contain_text("DSpark for "+key)
        expect(page.locator("#download-variant option")).to_have_count(4)
        page.locator("#download-variant").select_option(item["id"])
        expect(page.locator("#download-variant option:checked")).to_contain_text("279.84 GiB")
        with page.expect_response("**/api/library/download"):
            page.locator("#download-start").click()
        page.get_by_role("button",name="Download DSpark").click()
        expect(page.locator("#action-note")).to_contain_text("For "+key+" only.")
        with page.expect_response("**/api/library/auxiliary"):
            page.locator("#action-confirm").click()
        self.assertEqual(received,[dict(id=item["id"],root="disk"),dict(id="fixture",root="disk")])
        model.update(speculative=True)
        model["auxiliary"]["state"]="ready"
        page.reload()
        page.locator("#preferences").click()
        expect(page.get_by_role("switch",name="Enable DSpark")).to_be_enabled()
        page.goto(str(self.host.base_url).rstrip("/") + "/?lang=zh-CN")
        page.locator('[data-tab="Model library"]').click()
        page.locator(f'#catalog-models input[value="{key}"]').check()
        expect(page.locator("#download-draft-note")).to_contain_text("DSpark 辅助模型")
        page.locator('#catalog-models input[value="DeepSeek-V4.1-Flash-1017"]').check()
        expect(page.locator("#download-draft-note")).to_contain_text("1017")
        expect(page.locator("#download-draft-note")).not_to_contain_text("1214")

    def test_library_prepare_progress_and_missing_draft(self):
        page=self.page
        model=dict(id="fixture", name="Qwen4-35B-A3B", family="qwen", format="safetensors",
                   prepare_kind="qwen-bf16", bytes=2**33, available=False, speculative=False,
                   auxiliary=dict(kind="MTP", model="Qwen4-35B-A3B", state="missing",
                                  repo="test/qwen",size=2**31))
        gguf=dict(model,id="ref",name="Qwen4-35B-A3B-GGUF",available=True,format="gguf",prepare_kind=None)
        page.route("**/api/models", lambda r:r.fulfill(json=dict(data=[model,gguf],can_edit_folders=True)))
        job=dict(task_id="job",kind="prepare",key="fixture",id="fixture",state="preparing",
                 done=16,total=64,stage="packing",model="Qwen",variant="Prepare",root="disk")
        requests=[]
        catalog_requests=[]
        def route(r):
            path=r.request.url.split("/")[-1]
            if path=="dependencies": data=dict(state="idle")
            elif path=="library":
                catalog_requests.append(r)
                return
            elif path=="prepare-preview":
                data=dict(destinations=[dict(root="disk",free=1000,reserve=500,output="disk/prepared")],
                          references=[dict(name="Q4",id="ref")])
            else:
                if r.request.method=="POST":requests.append(r.request.post_data_json)
                data=dict(jobs=[job])
            r.fulfill(json=data)
        page.route("**/api/library*",route)
        page.route("**/api/library/**",route)
        page.reload()
        page.locator("#preferences").click()
        expect(page.locator("#speculative-decoding")).to_be_disabled()
        expect(page.locator("#speculative-help")).to_contain_text("MTP")
        page.keyboard.press("Escape")
        # The installed list can render before the destination folders are known.
        with page.expect_request("**/api/library"):
            page.locator('[data-tab="Model library"]').click()
        prepare=page.get_by_role("button",name="Prepare",exact=True)
        download=page.get_by_role("button",name="Download MTP").first
        expect(prepare).to_be_disabled()
        expect(download).to_be_disabled()
        self.assertEqual(len(catalog_requests),1)
        catalog_requests[0].fulfill(json=dict(catalog=[],roots=["disk"],transfer=dict(jobs=[])))
        expect(download).to_be_enabled()
        prepare.click()
        expect(page.locator("#action-reference")).to_have_value("ref")
        page.locator("#action-confirm").click()
        expect(page.locator("#download-jobs .transfer-detail")).to_contain_text("25%")
        expect(page.locator("#installed-models progress")).to_have_attribute("value","16")
        self.assertEqual(requests,[dict(id="fixture",root="disk",reference="ref")])
        page.get_by_role("button",name="Download MTP").first.click()
        expect(page.locator("#action-note")).to_contain_text("test/qwen")
        expect(page.locator("#reference-field")).to_be_hidden()
        with page.expect_response("**/api/library/auxiliary"):
            page.locator("#action-confirm").click()
        expect(page.locator("#library-action")).to_be_hidden()
        self.assertEqual(requests[-1],dict(id="fixture",root="disk"))

    def test_model_settings_expose_mtp_for_a_compatible_draft(self):
        self.worker.info.update(family="qwen", format="gguf", speculative=True,
                                settings={"context":8192,"gpu_mode":"single","speculative":False})
        self.worker.other_models.extend([
            dict(id="eagle",name="GPT OSS",family="gpt-oss",format="safetensors",speculative=True,
                 auxiliary=dict(kind="EAGLE3",state="ready")),
            dict(id="mini",name="MiniMax",family="minimax",format="gguf",speculative=True,
                 auxiliary=dict(kind="DFlash",state="ready",context_limit=2048)),
            dict(id="qwen-no-draft", name="Qwen without a draft", family="qwen", format="gguf", speculative=False),
            dict(id="dspark", name="DeepSeek with a draft", family="deepseek41", format="gguf", speculative=True),
            dict(id="dspark-no-draft", name="DeepSeek without a draft", family="deepseek41", format="gguf", speculative=False),
        ])
        self.page.reload()
        self.page.locator("#preferences").click()
        control = self.page.get_by_role("switch", name="Enable MTP")
        expect(control).to_be_visible()
        expect(control).not_to_be_checked()
        control.check()
        self.page.locator("#save-model-settings").click()
        expect(self.page.locator("#model-settings-status")).to_have_text("Saved for the next model load.")
        self.page.reload()
        self.page.locator("#preferences").click()
        expect(control).to_be_checked()
        self.page.locator("#loadmodel").click()
        expect(self.page.locator("#speculative-help")).to_have_text("MTP is active.")
        self.assertTrue(self.worker.loads[-1]["settings"]["speculative"])
        self.page.locator("#gpu-mode").select_option("layer")
        expect(control).to_be_disabled()
        expect(control).not_to_be_checked()
        with self.page.expect_response(lambda resp: resp.url.endswith("/api/models/load") and resp.request.method == "POST") as request:
            self.page.locator("#loadmodel").click()
        self.assertTrue(request.value.ok)
        expect(self.page.locator("#loadmodel")).to_be_disabled()
        self.assertFalse(self.worker.loads[-1]["settings"]["speculative"])
        self.page.locator("#gpu-mode").select_option("single")
        expect(control).to_be_checked()
        select = self.page.locator("#model")
        for ident in ("qwen-no-draft", "dspark-no-draft"):
            select.select_option(ident)
            expect(self.page.locator("#speculative-options")).to_be_hidden()
        select.select_option("eagle")
        self.page.get_by_role("switch", name="Enable EAGLE3").check()
        select.select_option("mini")
        self.page.get_by_role("switch", name="Enable DFlash").check()
        expect(self.page.locator("#speculative-help")).to_contain_text("2,048")
        with self.page.expect_response("**/api/models/load"):
            self.page.locator("#loadmodel").click()
        self.assertEqual(self.worker.loads[-1]["settings"]["context"],2048)
        self.assertTrue(self.worker.loads[-1]["settings"]["speculative"])
        select.select_option("dspark")
        expect(self.page.get_by_role("switch", name="Enable DSpark")).to_be_visible()
        expect(control).to_have_count(0)
        select.select_option("fixture")
        expect(control).to_be_checked()
        self.worker.info["speculative"] = False
        self.page.reload()
        self.page.locator("#preferences").click()
        expect(self.page.locator("#speculative-options")).to_be_hidden()

    def test_chat_approval_denial_and_child_question(self):
        self.worker.job.update(title="Inspect", interactions=[
            {"kind":"approval", "status":"pending", "id":"yes", "payload":{"tool":"read_file"}},
            {"kind":"approval", "status":"pending", "id":"no", "payload":{"tool":"write_file"}},
            {"kind":"question", "status":"pending", "id":"ask", "agent_id":"child",
             "agent_name":"Researcher", "payload":{"question":"Which file?"}}])
        self.send("Inspect")
        view = self.page.locator("#messages")
        expect(view.get_by_role("button", name="View agent task")).to_have_count(0)
        for tool, button in (("read_file", "Approve this action"), ("write_file", "Deny")):
            box = view.locator(".task-interaction", has_text=tool)
            box.get_by_role("button", name=button).click()
            expect(box).to_have_count(0)
        view.get_by_label("Which file?").fill("a.txt")
        # A background refresh must not clear a pending answer.
        self.worker.job["interactions"].append(
            {"kind": "approval", "status": "pending", "id": "late", "payload": {"tool": "late_tool"}})
        late = view.locator(".task-interaction", has_text="late_tool")
        expect(late).to_have_count(1)
        expect(view.get_by_label("Which file?")).to_have_value("a.txt")
        self.worker.job["interactions"] = [q for q in self.worker.job["interactions"] if q["id"] != "late"]
        expect(late).to_have_count(0)
        view.get_by_role("button", name="Send answer").click()
        expect(view.locator(".task-interaction")).to_have_count(0)
        self.assertEqual([(r["id"], r["approved"]) for r in self.worker.answers],
                         [("yes", True), ("no", False), ("ask", True)])
        self.assertEqual(self.worker.answers[-1]["agent_id"], "child")
        self.assertEqual(self.worker.answers[-1]["text"], "a.txt")
        expect(view.locator(".user-entry").last).to_contain_text("a.txt")

    def test_device_notice_returns_to_originating_chat(self):
        self.send("Inspect")
        expect(self.page.locator("#messages .task-stage")).to_be_visible()
        self.page.locator('[data-tab="Knowledge bases"]').click()
        banner = self.page.locator("#device-activity")
        expect(banner).to_contain_text("browser_navigate", timeout=10000)
        banner.click()
        expect(self.page.locator("#prompt")).to_be_visible()
        expect(self.page.locator("#messages .user-entry").first).to_contain_text("Inspect")

    def test_inline_tool_approval_survives_reload(self):
        self.worker.job.update(interactions=[{"kind":"approval","status":"pending","id":"device",
            "payload":{"tool":"desktop_windows","arguments":{"query":"Test window"}}}])
        self.send("Inspect")
        panel = self.page.locator("#messages .task-interaction")
        expect(panel).to_contain_text("Test window")
        self.page.reload()
        expect(panel).to_contain_text("desktop_windows")
        panel.get_by_role("button", name="Deny").click()
        expect(panel).to_have_count(0)
        self.assertFalse(self.worker.answers[-1]["approved"])
        self.worker.job["result"] = {"final_answer":"The action was declined."}
        self.worker.release.set()
        expect(self.page.locator("#messages")).to_contain_text("The action was declined.")
        self.assertEqual(len(self.worker.tasks), 1)

    def test_inline_grant_targets_only_the_current_task_device(self):
        self.worker.job.update(interactions=[{"kind":"approval","status":"pending","id":"click",
            "payload":{"tool":"desktop_click","arguments":{},"grant_family":"desktop","approval_mode":"auto"}}])
        self.send("Inspect")
        panel=self.page.locator("#messages .task-interaction")
        expect(panel).to_contain_text("Approval mode: Approve for me")
        panel.get_by_role("button",name="Allow desktop actions for this task").click()
        expect(panel).to_have_count(0)
        self.assertEqual(self.worker.answers[-1]['grant_family'],"desktop")

    def test_chinese_task_status_keeps_the_last_result_during_inference(self):
        self.page.locator("#ui-language").select_option("zh-CN")
        self.worker.job.update(activity=dict(stage="tool_start",tool="desktop_windows",target="Lark"))
        self.send("Inspect")
        status=self.page.locator("#messages .task-stage")
        expect(status).to_have_text("执行中 · 查找桌面窗口 · Lark")
        self.worker.job["activity"]=dict(stage="model_progress",phase="reasoning",step=2,
            previous=dict(tool="desktop_windows",target="Lark",ok=True,windows=1))
        expect(status).to_contain_text("正在分析工具结果")
        expect(status).to_contain_text("找到 1 个窗口")
        self.worker.job["activity"]=dict(stage="model_progress",phase="composing")
        expect(status).to_have_text("正在撰写回复…")

    def test_task_status_and_answer_in_copyable_chat_history(self):
        self.worker.job.update(activity=dict(stage="tool_start",tool="desktop_observe",target="Lark",read_text=True))
        self.send("Inspect")
        status=self.page.locator("#messages .task-stage")
        expect(status).to_have_text("Executing · Read window text · Lark")
        self.worker.job["activity"]=dict(stage="model_progress",phase="reasoning",step=2,characters=57,
            previous=dict(tool="desktop_observe",target="Lark",read_text=True,ok=True,lines=6))
        expect(status).to_have_text("Reviewing the tool result… · Last action · Completed · Read window text · Lark · 6 lines read")
        self.worker.job["activity"]=dict(stage="model_progress",phase="tool_request",tool="read_file")
        expect(status).to_have_text("Preparing tool call · Read file")
        self.worker.job["interactions"]=[dict(kind="question",status="pending",id="q",
            payload=dict(question="Which window?"))]
        box=self.page.locator("#messages .task-interaction")
        box.get_by_label("Which window?").fill("Use the second window.")
        box.get_by_role("button",name="Send answer").click()
        reply=self.page.locator("#messages .user-entry").filter(has_text="Use the second window.")
        expect(reply).to_have_count(1)
        self.worker.job["result"]=dict(final_answer="Finished.")
        self.worker.release.set()
        expect(self.page.locator("#messages")).to_contain_text("Finished.")
        self.page.reload()
        expect(reply).to_have_count(1)
        expect(self.page.locator("#messages .assistant").filter(has_text="Which window?")).to_have_count(1)
        self.page.context.grant_permissions(["clipboard-read","clipboard-write"])
        for row,expected in ((reply,"Use the second window."),(self.page.locator("#messages .user-entry").first,"Inspect")):
            row.get_by_role("button",name="Copy your message").click()
            self.assertEqual(self.page.evaluate("navigator.clipboard.readText()"),expected)
        from mana.platform.chat_context import working_messages
        chat=self.host.get("/api/chats/"+self.page.url.split("#chat/")[1]).json()
        self.assertEqual([m['content'] for m in working_messages(chat)],["Inspect","Which window?","Use the second window.","Finished."])

    def test_invalid_selection_hands_off_original_turn_once(self):
        prompt="Inspect with malformed selection"
        self.send(prompt)
        expect(self.page.locator("#messages .task-stage")).to_be_visible()
        self.assertEqual(self.worker.tasks,[("/api/agent/sessions",prompt)])
        self.assertEqual(len(self.worker.chats),1)

    def test_invalid_selection_json_and_replay(self):
        import uuid
        key,turn=str(uuid.uuid4()),str(uuid.uuid4())
        route="/api/chats/"+key+"/turns"
        prompt="Inspect with malformed selection"
        body=dict(id=turn,model="fixture",content=prompt,conversation=key,workspace_tools=True)
        response=self.host.post(route,json=body)
        self.assertEqual(response.status_code,200,response.text[:160])
        self.assertEqual(response.json()['turns'][0]['usage']['completion_tokens'],2)
        self.assertEqual(self.host.post(route,json=body).status_code,200)
        self.assertEqual(self.worker.tasks,[("/api/agent/sessions",prompt)])

    def test_fifo_and_promote_to_current_reply(self):
        self.send("Original")
        expect(self.page.locator(".live-reply")).to_have_text("draft")
        self.send("Correction")
        self.send("Second")
        self.send("Third")
        rows = self.page.locator("#message-outbox .outbox-row")
        expect(rows).to_have_count(3)
        rows.first.get_by_role("button", name="Steer").click()
        expect(rows).to_have_count(2)
        self.assertEqual(len(self.worker.chats), 1)
        self.worker.release.set()
        expect(self.page.locator("#messages .assistant")).to_have_count(3, timeout=15000)
        self.assertEqual([m[-1]["content"] for m in self.worker.chats],
                         ["Original", "Original\n\nCorrection", "Second", "Third"])
        key = self.page.url.split("#chat/")[1]
        turns = self.host.get("/api/chats/" + key).json()["turns"]
        self.assertEqual([t["user"] for t in turns], ["Original", "Second", "Third"])
        self.assertEqual(turns[0]["guidance"], ["Correction"])
        self.assertIn("Correction", turns[0]["answer"]["content"])
        history = [m for m in self.worker.chats[2] if m["role"] != "system"]
        self.assertEqual(history[0]["content"], "Original\n\nCorrection")
        self.assertEqual(history[1]["content"], turns[0]["answer"]["content"])

    def test_direct_navigation_uses_agent_but_question_about_url_stays_in_chat(self):
        self.worker.release.set()
        self.send("How do I open https://example.com?")
        expect(self.page.locator("#messages")).to_contain_text("Answer to How do I open")
        self.assertEqual(self.worker.tasks, [])
        self.worker.release.clear()
        self.send("打开 https://example.com 并告诉我标题")
        expect(self.page.locator("#messages .task-stage")).to_be_visible()
        self.assertEqual(len(self.worker.chats), 1)
        self.assertEqual(self.worker.tasks[-1][1], "打开 https://example.com 并告诉我标题")
        self.worker.release.set()

    def test_failure_pauses_queue_and_refresh_preserves_order(self):
        self.worker.fail_first = True
        self.send("First")
        expect(self.page.locator(".live-reply")).to_have_text("draft")
        self.send("Keep this")
        self.send("Remove this")
        rows = self.page.locator("#message-outbox .outbox-row")
        expect(rows).to_have_count(2)
        rows.last.get_by_role("button", name="Remove").click()
        self.worker.release.set()
        resume = self.page.get_by_role("button", name="Send queued messages")
        expect(resume).to_be_visible()
        self.page.reload()
        expect(resume).to_be_visible()
        self.assertEqual(len(self.worker.chats), 1)
        resume.click()
        expect(self.page.locator("#messages .assistant")).to_have_count(2)
        self.assertEqual([m[-1]["content"] for m in self.worker.chats], ["First", "First", "Keep this"])

    def test_persisted_guidance_default_and_agent_continuation(self):
        default = self.page.locator("#delivery-default")
        self.page.locator("#preferences").click()
        expect(default).to_have_value("queue")
        with self.page.expect_response(lambda r: r.url.endswith("/api/settings/message-delivery") and r.ok):
            default.select_option("steer")
        self.page.reload()
        self.send("Inspect this")
        self.page.locator("#messages .task-stage").wait_for()
        mode = self.page.locator("#delivery-override")
        expect(mode).to_have_value("steer")
        self.send("Read only")
        expect(self.page.locator("#messages .user").last).to_have_text("Read only")
        self.assertEqual(self.worker.guidance, ["Read only"])
        mode.select_option("queue")
        self.send("Summarize")
        self.assertEqual(self.worker.tasks, [("/api/agent/sessions", "Inspect this")])
        self.worker.release.set()
        expect(self.page.locator("#messages .user").last).to_have_text("Summarize", timeout=10000)
        expect(mode).to_be_hidden()
        self.assertEqual(self.worker.tasks, [("/api/agent/sessions", "Inspect this")])
        self.assertEqual(self.worker.chats[-1][-1]["content"], "Summarize")
        self.page.reload()
        expect(self.page.locator("#messages .user").last).to_have_text("Summarize")
