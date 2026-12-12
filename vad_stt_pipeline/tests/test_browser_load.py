from playwright.sync_api import sync_playwright
import time

def test_page():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        logs = []
        page.on("console", lambda msg: logs.append(f"[{msg.type}] {msg.text}"))
        page.on("pageerror", lambda err: logs.append(f"[PAGE ERROR] {err}"))
        
        print("Navigating to http://127.0.0.1:8000/ ...")
        page.goto("http://127.0.0.1:8000/")
        
        # Wait up to 10 seconds for Silero VAD to initialize
        for _ in range(20):
            time.sleep(0.5)
            text = page.locator("#modelStatus").inner_text()
            if "Ready" in text:
                break
        
        print("Model status:", page.locator("#modelStatus").inner_text())
        print("STT status:", page.locator("#sttStatus").inner_text())
        print("Classifier status:", page.locator("#classifierStatus").inner_text())
        print("Mic status:", page.locator("#micStatus").inner_text())
        print("Start button disabled:", page.locator("#startBtn").is_disabled())
        
        # Check logs
        print("Browser console logs:", logs)
        
        assert "Ready" in page.locator("#modelStatus").inner_text(), "Silero VAD failed to initialize!"
        assert not page.locator("#startBtn").is_disabled(), "Start button should be enabled once model is ready!"
        print("BROWSER PAGE LOAD & VAD INIT VERIFICATION: PASSED!")
        browser.close()

if __name__ == "__main__":
    test_page()
