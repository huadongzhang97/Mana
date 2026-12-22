"""Check the single workspace in both languages with the actual application routes."""
from contextlib import ExitStack
from pathlib import Path
import os
import tempfile
import unittest

from tests.test_personal_sharing import workspace

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipUnless(sync_playwright, "requires Playwright and Chromium")
class InterfaceLanguageTests(unittest.TestCase):
    def test_narrow_workspace_canvas_and_dialog_scrolling(self):
        with ExitStack() as stack:
            host = stack.enter_context(workspace(Path(stack.enter_context(tempfile.TemporaryDirectory()))))
            pw = stack.enter_context(sync_playwright())
            try:
                browser = stack.enter_context(pw.chromium.launch(channel="msedge" if os.name=="nt" else None))
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    self.skipTest("Chromium is unavailable")
                raise
            page = browser.new_page(locale="zh-CN", viewport={"width":360, "height":740})
            page.goto(str(host.base_url))
            page.locator("#open-side").click()
            page.locator('[data-tab="Workflows"]').click()
            expect(page.locator("#board .step").last).to_be_in_viewport(ratio=1)
            expect(page.locator("#edges > path")).to_have_count(3)
            self.assertTrue(page.evaluate("""async () => {
                const loaded=await document.fonts.load('15px "Mana UI SC"', '工作流');
                return loaded.length===1 && loaded[0].status==='loaded';
            }"""))
            page.locator("#newflow").click()
            expect(page.locator(".canvas-empty")).to_be_visible()
            for _ in range(4):
                page.locator("#palette button").first.click()
            expect(page.locator("#canvas-nav")).to_be_visible()
            expect(page.locator("#board .step").last).to_be_in_viewport(ratio=1)
            page.locator("#canvas-left").click()
            expect(page.locator("#board .step").first).to_be_in_viewport(ratio=1)
            page.locator("#open-side").click()
            page.locator("#preferences").click()
            body = page.locator(".settings-body")
            body.evaluate("e=>e.scrollTop=e.scrollHeight")
            self.assertTrue(body.evaluate("""e => e.scrollTop>0 &&
                e.getBoundingClientRect().top >= e.previousElementSibling.getBoundingClientRect().bottom &&
                e.getBoundingClientRect().bottom <= e.nextElementSibling.getBoundingClientRect().top"""))
            page.locator("#settings-dialog [data-close]").click()
            page.locator("#open-side").click()
            page.locator("#preferences").click()
            expect(page.locator("#settings-dialog .dialog-head")).to_be_in_viewport(ratio=1)
            self.assertEqual(body.evaluate("e=>e.scrollTop"), 0)

    def test_network_access_key_controls(self):
        from secrets import token_urlsafe
        from mana.platform.sharing import lan_addresses
        with ExitStack() as stack:
            host = stack.enter_context(workspace(Path(stack.enter_context(tempfile.TemporaryDirectory()))))
            pw = stack.enter_context(sync_playwright())
            try:
                browser = stack.enter_context(pw.chromium.launch(channel="msedge" if os.name=="nt" else None))
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    self.skipTest("Chromium is unavailable")
                raise
            page = browser.new_page(locale="en-US")
            page.goto(str(host.base_url))
            page.locator("#preferences").click()
            page.locator("#share-api").check()
            expect(page.locator("#regenerate-api-key")).to_be_enabled()
            original = page.locator("#api-key").input_value()
            page.locator("#regenerate-api-key").click()
            expect(page.locator("#api-key")).not_to_have_value(original)
            if lan_addresses():
                page.locator("#share-lan").check()
                page.locator("#edit-lan-key").click()
                custom = "My network " + token_urlsafe(12)
                page.locator("#custom-lan-key").fill(custom)
                page.locator("#lan-key-form button[type=submit]").click()
                expect(page.locator("#lan-key")).to_have_value(custom)
                expect(page.locator("#lan-key-form")).to_be_hidden()
                page.locator("#regenerate-lan-key").click()
                expect(page.locator("#lan-key")).not_to_have_value(custom)
            page.locator("#settings-dialog [data-close]").click()
            page.locator("#ui-language").select_option("zh-CN")
            page.locator("#preferences").click()
            expect(page.locator("#regenerate-api-key")).to_have_text("随机生成新密钥")
            if lan_addresses():
                expect(page.locator("#edit-lan-key")).to_have_text("手动设置密钥")

    def test_memory_skills_and_channel_controls(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            host = stack.enter_context(workspace(root))
            pw = stack.enter_context(sync_playwright())
            try:
                browser = stack.enter_context(pw.chromium.launch(channel="msedge" if os.name=="nt" else None))
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    self.skipTest("Chromium is unavailable")
                raise
            page = browser.new_page(locale="en-US")
            page.goto(str(host.base_url))
            page.locator("#preferences").click()
            page.get_by_text("Cross-chat memory",exact=True).click()
            page.locator("#personal-note").fill("Weekly reports in English")
            page.locator("#personal-note-form button").first.click()
            expect(page.locator("#personal-notes")).to_contain_text("Weekly reports in English")
            page.locator("#personal-notes").get_by_role("button",name="Edit").click()
            page.locator("#personal-note").fill("Weekly reports in French")
            page.locator("#personal-note-form button").first.click()
            expect(page.locator("#personal-notes")).to_contain_text("Weekly reports in French")
            page.get_by_text("Reusable skills",exact=True).click()
            page.locator("#skill-name").fill("Plan a report")
            page.locator("#skill-trigger").fill("weekly report")
            page.locator("#skill-steps").fill("Summarize this week in three points.")
            page.locator("#personal-skill-form button").first.click()
            expect(page.locator("#personal-skills")).to_contain_text("Plan a report")
            page.locator("#channels-panel summary").click()
            page.locator("#channel-provider").select_option("feishu")
            expect(page.locator("#channel-sender")).to_be_visible()
            expect(page.locator("#channel-secret-label")).to_have_text("App secret")
            page.locator("#settings-dialog [data-close]").click()
            page.locator("#ui-language").select_option("zh-CN")
            page.locator("#preferences").click()
            expect(page.locator("#channels-panel summary")).to_have_text("消息渠道")
            expect(page.locator("#personal-skills")).to_contain_text("Plan a report")
            page.get_by_text("跨会话记忆",exact=True).click()
            page.locator("#personal-notes").get_by_role("button",name="删除").click()
            expect(page.locator("#personal-notes")).to_contain_text("尚未保存偏好")

    def test_external_model_settings_chat_and_restore(self):
        from http.server import ThreadingHTTPServer
        from threading import Thread
        from tests.test_external_model import Endpoint

        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            endpoint = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Endpoint))
            endpoint.requests = []
            thread = Thread(target=endpoint.serve_forever, daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(endpoint.shutdown)
            host = stack.enter_context(workspace(root))
            pw = stack.enter_context(sync_playwright())
            try:
                browser = stack.enter_context(pw.chromium.launch(channel="msedge" if os.name == "nt" else None))
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    self.skipTest("Chromium is unavailable")
                raise
            page = browser.new_page(locale="en-US")
            page.goto(str(host.base_url))
            page.locator("#preferences").click()
            source = page.locator("#model-source")
            expect(source).to_have_value("local")
            source.select_option("external")
            page.locator("#external-url").fill(f"http://127.0.0.1:{endpoint.server_port}/v1")
            page.locator("#external-id").fill("fixture")
            page.locator("#external-key").fill("ui-fixture-key")
            page.locator("#external-form button[type=submit]").click()
            expect(page.locator("#external-status")).to_contain_text("fixture")
            expect(page.locator("#model-settings-form")).to_be_hidden()
            page.locator("#settings-dialog [data-close]").click()
            page.locator("#prompt").fill("Check my remote connection")
            page.locator("#prompt").press("Enter")
            expect(page.locator("#messages")).to_contain_text("fixture answer")
            self.assertTrue(any(auth == "Bearer ui-fixture-key" for _,auth,_ in endpoint.requests))
            page.reload()
            page.locator("#ui-language").select_option("zh-CN")
            page.locator("#preferences").click()
            expect(source).to_have_value("external")
            expect(page.locator("#external-status")).to_contain_text("fixture")
            expect(page.locator("#external-key")).to_have_value("")
            expect(source.locator("option:checked")).to_contain_text("API")
            source.select_option("local")
            expect(page.locator("#model-settings-form")).to_be_visible()
            expect(page.locator("#external-form")).to_be_hidden()
            self.assertEqual(host.get("/api/models").json()["api_connection"]["source"],"local")

    def test_workspace_language_agent_and_light_theme(self):
        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            host = stack.enter_context(workspace(root))
            pw = stack.enter_context(sync_playwright())
            try:
                browser = stack.enter_context(pw.chromium.launch(channel="msedge" if os.name == "nt" else None))
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    self.skipTest("Chromium is unavailable")
                raise
            page = browser.new_page(locale="en-US", color_scheme="dark")
            file_requests = []
            page.on("request", lambda r: file_requests.append(r.method) if r.url.endswith("/api/files") else None)
            page.goto(str(host.base_url))
            expect(page.locator("#preferences")).to_be_visible()
            expect(page.locator("html")).to_have_attribute("lang", "en")
            self.assertNotRegex(page.locator("body").inner_text(), r"[\u3400-\u9fff]")
            self.assertIn("light", page.locator("html").evaluate("e => getComputedStyle(e).colorScheme"))
            expect(page.locator("link[rel=icon]")).to_have_attribute("href", "/assets/icon.png")
            page.locator("#ui-language").select_option("zh-CN")
            expect(page.locator("html")).to_have_attribute("lang", "zh-CN")
            expect(page.locator('#task-nav, #tasks-dialog, [data-tab="Files"]')).to_have_count(0)
            expect(page.locator("#attach")).to_be_visible()
            self.assertEqual(file_requests, [])
            page.locator("#preferences").click()
            storage = page.locator("#file-storage")
            storage.locator("summary").click()
            expect(storage).to_contain_text("暂无已存储的文件")
            storage.locator("#media").set_input_files({"name":"sample.txt","mimeType":"text/plain","buffer":b"sample"})
            storage.locator("#upload").click()
            link = storage.get_by_role("link", name="sample.txt")
            expect(link).to_be_visible()
            self.assertEqual(page.request.get(link.evaluate("a => a.href")).body(), b"sample")
            storage.locator("#files button").click()
            expect(link).to_have_count(0)
            page.locator("#settings-dialog [data-close]").click()
            page.reload()
            expect(page.locator("html")).to_have_attribute("lang", "zh-CN")
            page.locator("#ui-language").select_option("en")
            expect(page.locator("#prompt")).to_have_attribute("placeholder", "Ask anything")
            expect(page.locator("#agent")).to_have_count(0)
            self.assertEqual(page.url.rstrip("/"), str(host.base_url).rstrip("/"))
