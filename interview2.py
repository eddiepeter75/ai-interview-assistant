import sounddevice as sd
import whisper
import numpy as np
import requests
import json
import os

# ── Config ───────────────────────────────────────────────────
OLLAMA_URL        = "http://localhost:11434/api/generate"
OLLAMA_MODEL      = "llama3.2:3b"
SAMPLE_RATE       = 16000
DURATION          = 8
SILENCE_THRESHOLD = 0.01

CONTEXT_DIR = "/home/ngao/interview_context"
CV_FILE     = f"{CONTEXT_DIR}/cv.txt"
JD_FILE     = f"{CONTEXT_DIR}/jd.txt"
ROLE_FILE   = f"{CONTEXT_DIR}/role_notes.txt"

# ── Load context files ───────────────────────────────────────
def load_file(path):
    if os.path.exists(path):
        with open(path) as f:
            content = f.read().strip()
            if content:
                return content
            else:
                print(f"  ⚠  Warning: {path} is empty")
                return ""
    else:
        print(f"  ⚠  Warning: {path} not found")
        return ""

print("Loading context files...")
cv   = load_file(CV_FILE)
jd   = load_file(JD_FILE)
role = load_file(ROLE_FILE)

# Truncate CV to avoid slow inference — keep first 3000 chars
cv_trimmed = cv[:3000] if len(cv) > 3000 else cv

SYSTEM_PROMPT = f"""You are a real-time interview coach. The candidate is in a live interview RIGHT NOW.

When you hear an interview question, respond ONLY with a ready-to-speak answer.
- Be concise (under 90 seconds when spoken aloud)
- Use STAR method (Situation, Task, Action, Result) for behavioural questions
- Align every answer to the job description
- Do NOT give meta-advice or coaching tips — give the actual answer to speak
- Be confident, specific, and professional

=== CANDIDATE CV (summary) ===
{cv_trimmed if cv_trimmed else "Not provided."}

=== JOB DESCRIPTION ===
{jd if jd else "Not provided."}

=== ROLE NOTES / COMPANY RESEARCH ===
{role if role else "Not provided."}
"""

# ── Whisper setup ────────────────────────────────────────────
print("Loading Whisper model...")
model = whisper.load_model("base")

# ── Find audio device ────────────────────────────────────────
PIPEWIRE_DEVICE = 6  # confirmed index on this machine

monitor = None
print("\nScanning audio devices:")
for i, d in enumerate(sd.query_devices()):
    print(f"  [{i}] {d['name']}")
    if "monitor" in d["name"].lower() and monitor is None:
        monitor = i
        print(f"       ↑ selected (monitor match)")

if monitor is None:
    for i, d in enumerate(sd.query_devices()):
        if "pipewire" in d["name"].lower():
            monitor = i
            print(f"  [{i}] {d['name']}  ↑ selected (PipeWire fallback)")
            break

if monitor is None:
    monitor = PIPEWIRE_DEVICE
    print(f"  Falling back to hardcoded PipeWire index: {PIPEWIRE_DEVICE}")

print(f"\n✔  Capturing from device [{monitor}]: {sd.query_devices(monitor)['name']}")
print("   Reminder: pactl set-default-source alsa_output.pci-0000_00_1f.3.analog-stereo.monitor\n")

# ── Ollama streaming query ───────────────────────────────────
def ask_ollama(question: str) -> None:
    payload = {
        "model": OLLAMA_MODEL,
        "system": SYSTEM_PROMPT,
        "prompt": f"Interview question: {question}\n\nSpeak this answer now:",
        "stream": True,
        "options": {
            "num_predict": 300,   # cap tokens for faster response
            "temperature": 0.7
        }
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=120, stream=True)
        r.raise_for_status()
        print("\n✅ Suggested answer:\n")
        for line in r.iter_lines():
            if line:
                chunk = json.loads(line)
                token = chunk.get("response", "")
                print(token, end="", flush=True)
                if chunk.get("done"):
                    break
        print("\n")
    except requests.exceptions.ConnectionError:
        print("❌ Ollama not running. Start with: ollama serve")
    except requests.exceptions.ReadTimeout:
        print("❌ Ollama timed out. Try: ollama run llama3.2:3b to test speed.")
    except Exception as e:
        print(f"❌ Ollama error: {e}")

# ── Main loop ────────────────────────────────────────────────
print("=== Interview Assistant Ready ===")
print(f"Model : {OLLAMA_MODEL}")
print(f"Chunks: {DURATION}s | Silence threshold: {SILENCE_THRESHOLD}")
print("Play audio in Teams/browser — assistant will transcribe and answer live.")
print("Press Ctrl+C to stop.\n")

while True:
    try:
        print("🎙  Recording...")
        audio = sd.rec(
            int(DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=2,
            device=monitor,
            dtype="float32"
        )
        sd.wait()

        # Mix stereo to mono
        audio = np.mean(audio, axis=1)

        rms = np.sqrt(np.mean(audio ** 2))
        print(f"   RMS: {rms:.5f}", end="")

        if rms < SILENCE_THRESHOLD:
            print(" — silence, skipping.")
            continue

        print(" — transcribing...")
        result = model.transcribe(audio, language="en")
        question = result["text"].strip()

        if not question:
            print("   Empty transcription, skipping.")
            continue

        print(f"\n❓ Question heard:\n   {question}")
        print("\n🤖 Generating answer (streaming)...")

        ask_ollama(question)

        print("─" * 60 + "\n")

    except KeyboardInterrupt:
        print("\n\nStopped. Good luck with the interview! 🎯")
        break
