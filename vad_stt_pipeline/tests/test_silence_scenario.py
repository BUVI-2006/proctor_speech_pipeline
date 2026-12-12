from playwright.sync_api import sync_playwright

def test_silence_scenario():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(permissions=["microphone"])
        page = context.new_page()

        page.goto("http://127.0.0.1:8000/")
        page.wait_for_selector("#modelStatus:has-text('Silero VAD: Ready')", timeout=15000)

        # Feed 100 pure silence chunks (100 * 32ms = 3.2 seconds of silence)
        result = page.evaluate("""async () => {
            document.getElementById('startBtn').click();
            for (let i = 0; i < 40; i++) {
                if (!document.getElementById('stopBtn').disabled) break;
                await new Promise(r => setTimeout(r, 100));
            }

            for (let i = 0; i < 100; i++) {
                await window.handleChunkTest(new Float32Array(512).fill(0));
            }

            document.getElementById('stopBtn').click();
            await new Promise(r => setTimeout(r, 400));

            const rep = window.getLatestReport();
            return {
                speech_segments_detected: rep.statistics.speech_segments_detected,
                speech_segments_sent_to_stt: rep.statistics.speech_segments_sent_to_stt,
                rejected_vad_chunks: rep.statistics.rejected_vad_chunks,
                successful_transcriptions: rep.statistics.successful_transcriptions
            };
        }""")

        print("Silence Scenario Result:", result)
        assert result["speech_segments_detected"] == 0, f"Expected 0 speech segments in silence, got {result['speech_segments_detected']}"
        assert result["speech_segments_sent_to_stt"] == 0, f"Expected 0 STT requests in silence, got {result['speech_segments_sent_to_stt']}"
        assert result["rejected_vad_chunks"] >= 90, f"Expected at least 90 rejected chunks, got {result['rejected_vad_chunks']}"
        print("SILENCE REJECTION SCENARIO TEST: PASSED!")
        browser.close()

if __name__ == "__main__":
    test_silence_scenario()
