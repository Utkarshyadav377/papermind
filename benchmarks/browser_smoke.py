"""Optional end-to-end check against a running ten-paper demo and Google Chrome."""
from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1380, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto("http://127.0.0.1:8000")
        page.wait_for_selector("#status.ready")
        for width in [1380, 390, 320]:
            page.set_viewport_size(dict(width=width, height=844))
            assert page.evaluate("document.body.scrollWidth") <= width
        page.locator(".cards button").first.click()
        page.click("#send")
        page.wait_for_selector(".answer blockquote", timeout=180000)
        page.locator(".answer blockquote a").first.click()
        assert page.evaluate("document.querySelector(location.hash).tagName") == "ARTICLE"
        page.click("nav [data-view=library]")
        assert page.locator("#items article").count() >= 10
        page.fill("#filter", "contract")
        page.click("text=Ask this paper")
        selected = page.input_value("#paper")
        assert selected
        page.fill("#question", "contract summaries")
        page.click("#searchMode")
        page.click("#settings")
        page.select_option("#method", "keyword")
        page.click("text=Done")
        page.click("#send")
        page.wait_for_selector("article .pin")
        page.locator("article .pin").first.click()
        page.click("nav [data-view=saved]")
        assert page.locator("#items article").count() == 1
        page.select_option("#paper", "", force=True)
        page.click("#history")
        page.click("#queries button")
        assert page.input_value("#question") == "contract summaries"
        assert page.input_value("#paper") == selected
        page.click("#send")
        page.wait_for_selector("article .pin")
        page.click("#send")
        page.wait_for_selector("text=Cache hit")
        assert not errors, errors
        browser.close()
        print("PaperMind browser smoke test passed")


if __name__ == "__main__":
    main()
