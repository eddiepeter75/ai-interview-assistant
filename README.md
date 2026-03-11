# AI Interview Assistant

A real-time AI-powered interview assistant that runs 100% locally.

## How It Works
Browser/Teams audio → PipeWire monitor → Python → Whisper transcription → Ollama answer generation

## Stack
- Python 3
- OpenAI Whisper (local transcription)
- Ollama + LLaMA 3.2 (local LLM)
- PipeWire (Linux audio routing)
- sounddevice, numpy, requests

## Setup

### 1. Install dependencies
```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install openai-whisper sounddevice numpy requests
```

### 2. Install Ollama and pull model
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:1b
```

### 3. Set up audio routing (Linux/PipeWire)
```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
pactl set-default-source alsa_output.pci-0000_00_1f.3.analog-stereo.monitor
```

### 4. Add your context files
```
interview_context/
  cv.txt        ← your CV
  jd.txt        ← job description
  role_notes.txt ← company research and talking points
```

### 5. Run
```bash
python3 interview2.py
```

## Features
- Voice activity detection — records until natural silence, not fixed windows
- Whisper `small` model for accent robustness
- Streams answers token by token via Ollama
- STAR method answers aligned to your CV and the JD
- Runs fully offline — no data leaves your machine

## Notes
- Tested on Kali Linux with PipeWire
- Requires audio to be playing in Teams/browser for monitor source to activate
- Low RAM machines: use `llama3.2:1b` and set `keep_alive: -1` in Ollama
