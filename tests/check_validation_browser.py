"""Check the installed Studio after reopening the recorded design and validating it."""
from http.server import ThreadingHTTPServer
from threading import Thread

from playwright.sync_api import expect, sync_playwright

from photonsmith.server import Handler


def exercise(browser, url, width):
    page = browser.new_page(viewport={"width": width, "height": 920}, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url)
    evidence = page.locator("#validation-evidence")
    expect(evidence).to_have_attribute("data-outcome", "recorded")
    expect(page.locator("#power-checks")).to_be_hidden()
    with page.expect_response("**/api/validate", timeout=60000) as response:
        page.locator("#validate").press("Enter")
    result = response.value.json()
    assert result["passed"]
    expect(evidence).to_have_attribute("data-outcome", "pass")
    expect(page.locator("#power-checks li")).to_have_count(3)
    for index, check in enumerate(result["power_checks"].values()):
        expect(page.locator("#power-checks li").nth(index)).to_contain_text(check["observable"])
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#wavelength").press("ArrowRight")
    expect(evidence).to_have_attribute("data-outcome", "empty")
    expect(page.locator("#power-checks")).to_be_hidden()
    assert not errors, errors
    page.close()
    print(f"Checked archived evidence, all-channel verification and keyboard invalidation at {width}px")


def main():
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome")
                try:
                    for width in (390, 1280):
                        exercise(browser, f"http://127.0.0.1:{server.server_port}", width)
                finally:
                    browser.close()
        finally:
            server.shutdown()
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
