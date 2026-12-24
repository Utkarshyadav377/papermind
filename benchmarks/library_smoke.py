"""Exercise the browser against a disposable library and local generation model."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import sleep

from playwright.sync_api import sync_playwright
import uvicorn

from papermind.web import create_app
from tests.test_library import sample


def exercise(browser, url):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(url)
    page.click("nav [data-view=library]")
    for title in ("First study", "Second study"):
        page.set_input_files("#file", dict(name="test.pdf", mimeType="application/pdf",
                                           buffer=sample(title)))
        page.wait_for_selector(f"#items h3:text('{title}')")
    page.once("dialog", lambda dialog: dialog.accept("Reading list"))
    page.click("#create")
    page.select_option("#folder", "")
    page.locator("article select").first.select_option("0")
    page.reload()
    page.click("nav [data-view=library]")
    page.select_option("#folder", "Reading list")
    assert page.locator("#items article").count() == 1
    page.select_option("#folder", "")
    with page.expect_download() as download:
        page.locator("text=BibTeX").first.click()
    assert "Ada Smith" in Path(download.value.path()).read_text()
    page.locator("text=Read PDF").first.click()
    page.wait_for_selector("#pageImage:visible")
    page.click("#next")
    page.wait_for_selector("#pageNumber:text('2 / 2')")
    page.keyboard.press("Escape")
    for width in (320, 390, 1380):
        page.set_viewport_size(dict(width=width, height=840))
        assert page.evaluate("document.body.scrollWidth") <= width
    page.click("#compare")
    page.fill("#topic", "What does the model use?")
    page.click("#compareForm button")
    page.wait_for_selector("#sides > div:nth-child(2) .answer", timeout=180000)
    assert page.locator("#sides blockquote").count() == 2, page.inner_text("#sides")
    page.locator("text=View citation in PDF").first.click()
    page.wait_for_selector("#pageNumber:text('Quote')")
    assert not errors, errors
    print("Browser import, collection, export, navigation, comparison and citation checks passed")


def main():
    with TemporaryDirectory() as root, sync_playwright() as pw:
        server = uvicorn.Server(uvicorn.Config(create_app(root), host="127.0.0.1", port=0))
        thread = Thread(target=server.run)
        thread.start()
        try:
            while not server.started and thread.is_alive():
                sleep(.1)
            port = server.servers[0].sockets[0].getsockname()[1]
            browser = pw.chromium.launch(channel="chrome", headless=True)
            exercise(browser, f"http://127.0.0.1:{port}")
            browser.close()
        finally:
            server.should_exit = True
            thread.join()


if __name__ == "__main__":
    main()
