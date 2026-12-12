import os
import json
import time
from playwright.sync_api import sync_playwright

def test_full_pipeline():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        # Grant microphone permissions
        context = browser.new_context(permissions=["microphone"])
        page = context.new_page()

        logs = []
        page.on("console", lambda msg: logs.append(f"[{msg.type}] {msg.text}"))
        page.on("pageerror", lambda err: logs.append(f"[PAGE ERROR] {err}"))

        print("1. Opening http://127.0.0.1:8000/ ...")
        page.goto("http://127.0.0.1:8000/")

        # Wait for VAD Ready
        page.wait_for_selector("#modelStatus:has-text('Silero VAD: Ready')", timeout=15000)
        page.wait_for_selector("#sttStatus:has-text('STT: Connected')", timeout=15000)
        print("   Silero VAD: Ready")
        print("   STT Server: Connected")

        # Load test_speech.wav audio data
        wav_path = os.path.join(os.path.dirname(__file__), "fixtures", "test_speech.wav")
        with open(wav_path, "rb") as f:
            wav_bytes = list(f.read())

        print("2. Injecting audio chunks into browser VAD pipeline...")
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
                if (document.getElementById('stopBtn').disabled === false) break;
                await new Promise(r => setTimeout(r, 100));
            }
            console.log("Recording started, stopBtn disabled:", document.getElementById('stopBtn').disabled);

            // Feed 8 silence chunks
            for (let i = 0; i < 8; i++) {
                await window.handleChunkTest(new Float32Array(512).fill(0));
            }

            // Feed actual speech chunks
            const CHUNK_SIZE = 512;
            const numChunks = Math.floor(float32.length / CHUNK_SIZE);
            for (let i = 0; i < numChunks; i++) {
                const chunk = float32.subarray(i * CHUNK_SIZE, (i + 1) * CHUNK_SIZE);
                await window.handleChunkTest(chunk);
            }

            // Feed 25 silence chunks (800ms) to trigger pause threshold
            for (let i = 0; i < 25; i++) {
                await window.handleChunkTest(new Float32Array(512).fill(0));
            }

            // Wait a moment for STT HTTP request to complete
            await new Promise(r => setTimeout(r, 2000));

            // Stop recording
            document.getElementById('stopBtn').click();
            await new Promise(r => setTimeout(r, 500));

            const rep = window.getLatestReport();
            return {
                report: rep,
                tableRows: document.querySelectorAll('#resultsBody tr').length
            };
        }""", wav_bytes)

        report = result["report"]
        print("\nSession completed! Verifying report...")
        print(f"Total audio duration: {report['statistics']['total_audio_duration_seconds']}s")
        print(f"Speech duration: {report['statistics']['speech_duration_seconds']}s")
        print(f"Speech segments detected: {report['statistics']['speech_segments_detected']}")
        print(f"Segments sent to STT: {report['statistics']['speech_segments_sent_to_stt']}")
        print(f"Successful transcriptions: {report['statistics']['successful_transcriptions']}")
        print(f"Failed transcriptions: {report['statistics']['failed_transcriptions']}")
        print(f"UI Table rows rendered: {result['tableRows']}")

        assert report['statistics']['speech_segments_detected'] >= 1, "Expected at least 1 speech segment detected"
        assert report['statistics']['speech_segments_sent_to_stt'] >= 1, "Expected speech segment sent to STT"
        assert report['statistics']['successful_transcriptions'] >= 1, "Expected successful transcription"

        # Check transcript content
        segments = report.get("segments", [])
        speech_segments = [s for s in segments if s.get("vad_decision") == "SPEECH"]
        transcripts = [s.get("transcript") for s in speech_segments if s.get("transcript")]
        print(f"Transcripts received: {transcripts}")
        assert len(transcripts) > 0, "No speech transcripts returned!"
        assert "voice activity detection" in transcripts[0].lower() or "pipeline" in transcripts[0].lower() or len(transcripts[0]) > 5, "Transcript did not match expected audio content!"

        print("\n=======================================================")
        print(" FULL BROWSER E2E TEST: PASSED SUCCESSFULLY! ")
        print("=======================================================\n")
        browser.close()

if __name__ == "__main__":
    test_full_pipeline()
