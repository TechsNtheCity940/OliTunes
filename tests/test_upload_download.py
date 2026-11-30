"""Run after building web/. Requires Playwright and its Chromium installation."""
import os
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from threading import Thread

from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from web_app import app


class BrowserWorkflow(unittest.TestCase):
    @unittest.skipUnless(find_spec("basic_pitch") and find_spec("onnxruntime"),
                         "Requires the Basic Pitch preview dependencies")
    def test_basic_pitch_upload_and_download_without_edits(self):
        server = make_server("127.0.0.1", 0, app, threaded=True)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as driver:
                browser = driver.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH") or None)
                page = browser.new_page()
                page.goto(f"http://127.0.0.1:{server.server_port}")
                page.get_by_label("Transcription engine").select_option("basic-pitch")
                page.locator("input[type=file]").set_input_files(ROOT / "examples/practice-riff.wav")
                with page.expect_response(lambda response: response.request.method == "POST"
                                          and response.url.endswith("/api/songs")) as submitted:
                    page.get_by_role("button", name="Generate tab").click()
                queued = submitted.value.json()
                page.get_by_role("link", name="Download .txt").wait_for(timeout=60_000)
                result = page.request.get(f"{submitted.value.url}/{queued['id']}").json()
                self.assertEqual(result["score"]["engine"], "basic-pitch")
                self.assertTrue(result["score"]["notes"])
                with page.expect_download() as download:
                    page.get_by_role("link", name="Download .txt").click()
                self.assertEqual(download.value.suggested_filename, "practice-riff.txt")
                self.assertEqual(download.value.path().read_bytes(), result["text"].encode())
                self.assertEqual(page.locator("pre").text_content(), result["text"])
                browser.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_upload_preview_edit_and_download(self):
        server = make_server("127.0.0.1", 0, app, threaded=True)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as driver:
                browser = driver.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH") or None)
                page = browser.new_page()
                page.goto(f"http://127.0.0.1:{server.server_port}")
                page.locator("input[type=file]").set_input_files(ROOT / "examples/practice-riff.wav")
                page.get_by_role("button", name="Generate tab").click()
                tab = page.locator("pre")
                self.assertIn("Measure 1", tab.inner_text())
                page.get_by_label("Note", exact=True).select_option(index=1)
                page.get_by_label("Fret", exact=True).fill("12")
                page.get_by_role("button", name="Save correction").click()
                page.wait_for_function('document.querySelector("pre").textContent.includes("E|12")')
                with page.expect_download() as download:
                    page.get_by_role("link", name="Download .txt").click()
                self.assertEqual(download.value.suggested_filename, "practice-riff.txt")
                self.assertEqual(download.value.path().read_bytes(), tab.text_content().encode())
                browser.close()
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
