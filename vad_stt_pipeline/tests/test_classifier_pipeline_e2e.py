import os
import json
import time
from playwright.sync_api import sync_playwright

def test_classifier_pipeline():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(permissions=["microphone"])
        page = context.new_page()

        logs = []
        page.on("console", lambda msg: logs.append(f"[{msg.type}] {msg.text}"))
        page.on("pageerror", lambda err: logs.append(f"[PAGE ERROR] {err}"))

        print("1. Opening http://127.0.0.1:8000/ ...")
        page.goto("http://127.0.0.1:8000/")

        # Wait for all services to connect
        page.wait_for_selector("#modelStatus:has-text('Silero VAD: Ready')", timeout=15000)
        page.wait_for_selector("#sttStatus:has-text('STT: Connected')", timeout=15000)
        page.wait_for_selector("#classifierStatus:has-text('Classifier: Connected')", timeout=15000)
        print("   Silero VAD: Ready")
        print("   STT Server: Connected")
        print("   Classifier Server: Connected")

        # Load test_speech.wav
        wav_path = os.path.join(os.path.dirname(__file__), "fixtures", "test_speech.wav")
        with open(wav_path, "rb") as f:
            wav_bytes = list(f.read())

        print("2. Simulating recording session: silence (rejected) followed by speech (sent to STT + EfficientAT)...")
        result = page.evaluate("""async (wavBytesArray) => {
            const bytes = new Uint8Array(wavBytesArray);
            const dataView = new DataView(bytes.buffer, 44);
            const numSamples = (bytes.length - 44) / 2;
            const float32 = new Float32Array(numSamples);
            for (let i = 0; i < numSamples; i++) {
                float32[i] = dataView.getInt16(i * 2, true) / 32768.0;
            }

            // Click Start Recording
            document.getElementById('startBtn').click();
            for (let i = 0; i < 40; i++) {
                if (!document.getElementById('stopBtn').disabled) break;
                await new Promise(r => setTimeout(r, 100));
            }

            // 1. Feed 50 silence chunks (50 * 32ms = 1600ms of non-speech)
            // Non-speech flow is deleted: these chunks must be rejected by VAD and NOT sent to EfficientAT or STT!
            for (let i = 0; i < 50; i++) {
                await window.handleChunkTest(new Float32Array(512).fill(0));
            }

            // 2. Feed speech chunks from test_speech.wav
            // VAD approves speech -> Emits confirmed speech segment to BOTH STT and YAMNet!
            const CHUNK_SIZE = 512;
            const numChunks = Math.floor(float32.length / CHUNK_SIZE);
            for (let i = 0; i < numChunks; i++) {
                const chunk = float32.subarray(i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE);
                await window.handleChunkTest(chunk);
            }

            // 3. Feed 25 silence chunks (800ms) to trigger speech pause threshold
            for (let i = 0; i < 25; i++) {
                await window.handleChunkTest(new Float32Array(512).fill(0));
            }

            // Wait for both STT and Classification network requests to complete
            await new Promise(r => setTimeout(r, 3000));

            // Stop recording
            document.getElementById('stopBtn').click();
            await new Promise(r => setTimeout(r, 500));

            const rep = window.getLatestReport();
            const rows = Array.from(document.querySelectorAll('#transcriptBody tr')).map(tr => ({
                id: tr.id,
                text: tr.innerText,
                badge: tr.querySelector('.badge') ? tr.querySelector('.badge').innerText : '',
            }));

            return {
                report: rep,
                rows: rows
            };
        }""", wav_bytes)

        report = result["report"]
        rows = result["rows"]
        segments = report.get("segments", [])

        print(f"\nTotal segments captured: {len(segments)}")
        non_speech_segs = [s for s in segments if s.get("vad_decision") == "NON-SPEECH"]
        speech_segs = [s for s in segments if s.get("vad_decision") == "SPEECH"]

        print(f"Non-speech segments sent: {len(non_speech_segs)} (Expected: 0)")
        print(f"Speech segments sent: {len(speech_segs)} (Expected: >= 1)")
        print(f"Rejected non-speech chunks: {report['statistics']['rejected_non_speech_chunks']}")

        # Verification 1: Non-speech flow is deleted - 0 non-speech segments exist or reached EfficientAT
        assert len(non_speech_segs) == 0, f"Expected 0 NON-SPEECH segments emitted to EfficientAT, got {len(non_speech_segs)}"
        assert report["statistics"]["rejected_non_speech_chunks"] >= 50, "Expected silence chunks to be rejected by VAD"

        # Verification 2: ONLY VAD-approved SPEECH segments were emitted
        assert len(speech_segs) >= 1, "Expected at least 1 SPEECH segment emitted"

        # Verification 3: Confirmed SPEECH segment was sent to BOTH STT and EfficientAT
        sp = speech_segs[0]
        print(f"\nSpeech segment #1 details:")
        print(f"   VAD Decision: {sp.get('vad_decision')}")
        print(f"   Sent to STT: {sp.get('sent_to_stt')}")
        print(f"   STT Status: {sp.get('stt_status')}")
        print(f"   Transcript: {sp.get('transcript')}")
        print(f"   Sent to Classifier: {sp.get('sent_to_classifier')}")
        print(f"   Classifier Status: {sp.get('classifier_status')}")
        print(f"   Predictions: {sp.get('classification_predictions')}")

        assert sp.get("vad_decision") == "SPEECH", "Segment must be VAD-approved SPEECH"
        assert sp.get("stt_status") == "SUCCESS", "Speech segment should be transcribed successfully by STT"
        assert len(sp.get("transcript", "")) > 0, "Speech segment should have transcript"
        assert sp.get("classifier_status") == "SUCCESS", "Speech segment should be classified successfully by EfficientAT"
        assert len(sp.get("classification_predictions", [])) > 0, "Speech segment should have EfficientAT audio event predictions"

        # Verification 4: Predictions classify acoustic classes in the speech segment (speech and background events)
        labels = [p["label"].lower() for p in sp.get("classification_predictions", [])]
        print(f"Detected audio classes in speech segment: {labels}")
        assert any("speech" in l or "narration" in l for l in labels), "Expected speech-related label in predictions"

        print("\n=================================================================")
        print(" SPEECH-ONLY VAD -> STT + EFFICIENTAT INTEGRATION TEST: PASSED! ")
        print("=================================================================\n")
        browser.close()

if __name__ == "__main__":
    test_classifier_pipeline()
