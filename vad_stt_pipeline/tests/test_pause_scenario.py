import os
import json
import time
from playwright.sync_api import sync_playwright

def test_pauses():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(permissions=["microphone"])
        page = context.new_page()

        page.goto("http://127.0.0.1:8000/")
        page.wait_for_selector("#modelStatus:has-text('Silero VAD: Ready')", timeout=15000)

        wav_path = os.path.join(os.path.dirname(__file__), "fixtures", "test_speech.wav")
        with open(wav_path, "rb") as f:
            wav_bytes = list(f.read())

        result = page.evaluate("""async (wavBytesArray) => {
            const bytes = new Uint8Array(wavBytesArray);
            const dataView = new DataView(bytes.buffer, 44);
            const numSamples = (bytes.length - 44) / 2;
            const float32 = new Float32Array(numSamples);
            for (let i = 0; i < numSamples; i++) {
                float32[i] = dataView.getInt16(i * 2, true) / 32768.0;
            }

            document.getElementById('startBtn').click();
            for (let i = 0; i < 40; i++) {
                if (!document.getElementById('stopBtn').disabled) break;
                await new Promise(r => setTimeout(r, 100));
            }

            // Utterance 1 (first half of audio)
            const CHUNK_SIZE = 512;
            const half = Math.floor(float32.length / (2 * CHUNK_SIZE));
            for (let i = 0; i < half; i++) {
                const chunk = float32.subarray(i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE);
                await window.handleChunkTest(chunk);
            }

            // Short intra-sentence pause: 6 chunks = 192ms (< minSilenceMs of 500ms)
            // This should NOT split the utterance!
            for (let i = 0; i < 6; i++) {
                await window.handleChunkTest(new Float32Array(512).fill(0));
            }

            // Continue same utterance (second half of audio)
            const totalChunks = Math.floor(float32.length / CHUNK_SIZE);
            for (let i = half; i < totalChunks; i++) {
                const chunk = float32.subarray(i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE);
                await window.handleChunkTest(chunk);
            }

            // Longer pause: 25 chunks = 800ms (> minSilenceMs of 500ms)
            // This SHOULD trigger utterance completion!
            for (let i = 0; i < 25; i++) {
                await window.handleChunkTest(new Float32Array(512).fill(0));
            }

            await new Promise(r => setTimeout(r, 2000));
            document.getElementById('stopBtn').click();
            await new Promise(r => setTimeout(r, 400));

            const rep = window.getLatestReport();
            return {
                speech_segments_detected: rep.statistics.speech_segments_detected,
                speech_segments_sent_to_stt: rep.statistics.speech_segments_sent_to_stt,
                segments_count: rep.segments.length,
                transcripts: rep.segments.map(s => s.transcript)
            };
        }""", wav_bytes)

        print("Pause Scenario Result:", result)
        assert result["speech_segments_detected"] == 1, f"Short pause within sentence should not split utterance! Got {result['speech_segments_detected']} segments."
        print("PAUSE HANDLING SCENARIO TEST: PASSED!")
        browser.close()

if __name__ == "__main__":
    test_pauses()
