"""Switch sharing on from the host UI and sign in through the LAN UI."""
import os
from pathlib import Path
import tempfile
import unittest

from tests.test_personal_sharing import lan_addresses, workspace

try:
    from playwright.sync_api import Error, expect, sync_playwright
except ImportError:
    sync_playwright = None


@unittest.skipUnless(sync_playwright, "requires Playwright and Chromium")
class SharingInterfaceTests(unittest.TestCase):
    def test_settings_in_both_languages_and_lan_login(self):
        with tempfile.TemporaryDirectory() as tmp, workspace(Path(tmp)) as client, sync_playwright() as pw:
            try:
                browser = pw.chromium.launch(channel="msedge" if os.name == "nt" else None,
                                             args=["--no-proxy-server"])
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    self.skipTest("Chromium is unavailable")
                raise
            with browser:
                page = browser.new_page(locale="en-US")
                page.goto(str(client.base_url))
                settings = page.locator("#preferences")
                expect(settings).to_have_text("Settings")
                settings.click()
                api = page.get_by_role("switch", name="Enable model API")
                expect(api).not_to_be_checked()
                api.check()
                expect(page.locator("#api-urls")).to_have_value(str(client.base_url).rstrip("/") + "/v1")
                expect(page.locator("#api-key")).to_have_attribute("type", "password")
                page.locator("#show-api-key").click()
                expect(page.locator("#api-key")).to_have_attribute("type", "text")
                page.locator("#settings-dialog [data-close]").click()
                page.locator("#ui-language").select_option("zh-CN")
                expect(settings).to_have_text("设置")
                settings.click()
                expect(page.get_by_role("switch", name="开放模型 API")).to_be_checked()
                expect(page.locator("#api-key")).to_have_attribute("type", "password")
                lan = page.get_by_role("switch", name="允许局域网访问")
                expect(lan).not_to_be_checked()
                if lan_addresses():
                    lan.check()
                    expect(page.locator("#lan-details")).to_be_visible()
                    url = page.locator("#lan-urls").input_value().splitlines()[0]
                    with browser.new_context(locale="en-US") as peer:
                        guest = peer.new_page()
                        guest.goto(url)
                        expect(guest.locator("#token")).to_be_visible()
                        guest.locator("#token").fill(page.locator("#lan-key").input_value())
                        guest.locator("#keyform button").click()
                        expect(guest.locator("#composer")).to_be_visible()
                        guest.locator("#preferences").click()
                        expect(guest.locator("#access-settings")).to_be_hidden()
                    lan.uncheck()
                    expect(page.locator("#lan-details")).to_be_hidden()
                page.get_by_role("switch", name="开放模型 API").uncheck()
                expect(page.locator("#api-details")).to_be_hidden()
                self.assertEqual(client.get("/v1/models").status_code, 404)
