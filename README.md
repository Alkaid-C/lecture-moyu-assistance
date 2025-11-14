# Askr Moyu Assistant

**Version: Do Not Go Gentle (v1.0.0)**

A real-time lecture transcription and AI summarization system designed to help you meaningfully engage in lectures even when distracted. Built for focused learning and reducing distractions (摸鱼必备神器).

## Overview

Askr Moyu Assistant provides progressive assistance to help students and professionals stay engaged during lectures or presentations, particularly useful for people who struggle with sustained attention or experience frequent distractions.

**Three Layers of Help:**

1. **Short Distraction (1-2 minutes)**: Real-time ASR transcripts allow quick catch-up on missed content
2. **Extended Distraction (5+ minutes)**: AI-generated summaries provide paragraph-level overviews of lecture topics
3. **Emergency Assistance**: Question hint system repeats the current question and provides answer hints when called upon unexpectedly

## Key Features

- Real-time speech recognition with FunASR SenseVoiceSmall (multi-language support: Chinese, English, Japanese, Cantonese)
- Intelligent sentence segmentation with two-stage VAD algorithm
- Speaker verification using pyannote.audio voice biometrics (512-dim embeddings)
- AI-powered topic boundary detection (Ollama) and paragraph summarization (Claude Sonnet 4.5)
- Question hint generation for emergency situations
- Session resume capability (1-hour timeout for reconnection)
- Performance metrics and session history tracking
- Web-based React interface with WebSocket real-time communication

## Use Case

Designed for lecture or lecture-like settings with:
- One major speaker (lecturer/presenter) contributing most information
- Audience members whose individual identities are not distinguished
- Students who need to catch up after brief or extended periods of distraction
- Emergency support when unexpectedly called upon to answer questions

## Privacy & Data Retention

**⚠️ Important Privacy Notice**

This system processes and potentially stores sensitive audio and transcription data from lectures. Please be aware of the following:

**What is Always Stored:**
- AI-generated summaries (abstracted high-level content)
- Question hints (AI-generated assistance)
- Lecture context (if you provide it)
- Performance statistics (non-sensitive metadata)

**What You Can Control** (via `config.py` - `PrivacyConfig`):
- **Original Audio Files** (`store_audio_files`): Default `False` - Audio .wav files are NOT saved by default
- **Word-by-Word Transcripts** (`store_transcription`): Default `True` - Full verbatim transcripts are saved by default

**Privacy Recommendations:**
- When recording lectures: Obtain permission from instructors/speakers before use
- For sensitive content: Disable both `store_audio_files` and `store_transcription` in config.py
- Review and delete session history regularly from `/data/pcdata/transcription/session_history/`
- Be mindful that AI summaries may still contain sensitive information even when verbatim transcripts are disabled

**Legal Compliance:**
Users are responsible for ensuring compliance with local recording laws, institutional policies, and obtaining necessary consent before recording lectures or meetings.

## Prerequisites

- **Python**: 3.12
- **Operating System**: Linux only (not tested on Windows/macOS)
- **Hardware**: GPU with CUDA support (required for real-time ASR and speaker verification)
- **API Access**:
  - Claude API key (export ANTHROPIC_API_KEY environment variable)
  - Ollama server running locally (default: http://localhost:19000)

## Installation

### 1. Install Python Dependencies

Extract the following dependencies and install via pip:

```bash
pip install fastapi==0.104.0 uvicorn==0.24.0 websockets \
    numpy soundfile \
    funasr torch torchaudio \
    pyannote.audio \
    webrtcvad \
    anthropic httpx json-repair
```

**Full dependency list extracted from code:**

Core Framework:
- `fastapi` (0.104.0+)
- `uvicorn` (0.24.0+)
- `websockets`

Data Processing:
- `numpy`
- `soundfile`

ASR & Speaker Recognition:
- `funasr` (FunASR library)
- `torch`, `torchaudio`
- `pyannote.audio`
- `webrtcvad` (2.0.10+)

AI Services:
- `anthropic` (Claude API client)
- `httpx` (async HTTP for Ollama)
- `json-repair`

### 2. Download Models Manually

**IMPORTANT**: The system loads models from local directories and does NOT automatically pull from Hugging Face.

#### a. FunASR SenseVoiceSmall Model

Download the model manually and extract to `/data/pcdata/transcription/models/SenseVoiceSmall`:

```bash
# Create model directory
mkdir -p /data/pcdata/transcription/models/SenseVoiceSmall

# Download from ModelScope or Hugging Face
# Example using git-lfs:
git lfs install
git clone https://www.modelscope.cn/iic/SenseVoiceSmall.git /data/pcdata/transcription/models/SenseVoiceSmall
```

Alternative: Download from Hugging Face: `iic/SenseVoiceSmall`

#### b. pyannote.audio Speaker Model

Download the wespeaker model to the local cache directory. The model path is:
`pyannote/wespeaker-voxceleb-resnet34-LM`

Set environment variables to use local cache:
```bash
export HF_HOME=/data/pcdata/transcription/models
export TRANSFORMERS_CACHE=/data/pcdata/transcription/models
export HUGGINGFACE_HUB_CACHE=/data/pcdata/transcription/models/hub
```

Download the model using Hugging Face CLI or manually:
```python
from pyannote.audio import Model

model = Model.from_pretrained(
    "pyannote/wespeaker-voxceleb-resnet34-LM",
    cache_dir="/data/pcdata/transcription/models",
    trust_remote_code=True
)
```

### 3. Configure Ollama

Install and start Ollama with a reasoning model (default: gpt-oss:20b):

```bash
# Install Ollama (refer to official docs)
# Pull the model
ollama pull gpt-oss:20b

# Start Ollama server on custom port
OLLAMA_HOST=0.0.0.0:19000 ollama serve
```

### 4. Set API Keys

```bash
export ANTHROPIC_API_KEY=your_claude_api_key_here
```

## Configuration

All configuration is centralized in `config.py`. Key settings:

**Server:**
- `host`: "0.0.0.0"
- `port`: 19100

**ASR:**
- `model`: "/data/pcdata/transcription/models/SenseVoiceSmall" (local path)
- `device`: "cuda:0"

**Speaker Verification:**
- `model`: "pyannote/wespeaker-voxceleb-resnet34-LM"
- `threshold`: 0.70 (cosine similarity threshold, 0.65-0.75 recommended)
- `max_voiceprint_samples`: 16 (FIFO limit)

**AI Services:**
- `ollama_host`: "http://localhost:19000"
- `ollama_model`: "gpt-oss:20b"
- `claude_model`: "claude-sonnet-4-5-20250929"
- `summary_force_threshold`: 80 sentences (force summary generation)
- `summary_min_length`: 20 sentences (minimum before boundary detection)

**Paths:**
- `base_folder`: "/data/pcdata/transcription"
- Session history and voiceprints stored under base folder

**Privacy & Data Retention:**
- `store_audio_files`: `False` (disable saving original .wav audio files)
- `store_transcription`: `True` (enable saving word-by-word transcripts)
- **Note**: AI summaries and question hints are always stored regardless of these settings

**VAD Tuning:**
- `aggressiveness`: 2 (0-3, higher = more aggressive filtering)
- `silence_threshold_sec`: 0.60 (baseline silence duration for segmentation)
- `latency_factor`: 0.2 (Stage 1 dynamic threshold scaling)
- `weight_factor`: 0.25 (Stage 2 backoff algorithm weight)

**Multi-Language Prompts:**

Edit `prompts.json` to customize AI prompts for different languages (English, Chinese, Japanese).

## Quick Start

### 1. Start the Server

```bash
python server.py
```

The server will:
- Load ASR and speaker models (may take 10-30 seconds)
- Start background workers (summarization, orphaned session cleanup)
- Listen on http://0.0.0.0:19100

### 2. Access the Web Interface

Open your browser and navigate to:
```
http://localhost:19100/
```

### 3. Basic Workflow

**First Time Setup (Optional):**
1. Click "Record Voice Sample" and speak for 10-20 seconds
2. Click "Upload" to add the sample
3. Repeat 2-3 times for better accuracy
4. Click "Save Speaker" and enter your name

**Starting a Session:**
1. Click "Begin Session"
2. Configure settings in the modal:
   - **Lecture Context**: Optional. Provide lecture title, topic, or outline to improve AI accuracy
   - **Speaker**: Select your saved voiceprint for speaker verification (or leave empty)
   - **Language**: Choose language or "Auto Detect"
   - **Enable AI Summary**: Check to enable topic segmentation and summarization
3. Click "Start Session"
4. Grant microphone permission when prompted

**During the Lecture:**
- Transcripts appear in real-time in the left panel
- Summaries appear in the right panel when topic boundaries are detected
- If distracted and called upon to answer: Click "Question Hint" for emergency assistance

**Ending the Session:**
- Click "End Session"
- Files are saved to `/data/pcdata/transcription/session_history/YYYYMMDD_HHMM/`

**Disconnection Recovery:**
- If browser disconnects, refresh the page within 1 hour
- Click "Resume Session" to continue from where you left off

## File Organization

```
/data/pcdata/transcription/
├── session_history/
│   └── YYYYMMDD_HHMM/          # Session ID (timestamp)
│       ├── audio/
│       │   ├── 0.wav           # Individual sentences (16kHz mono WAV)
│       │   ├── 1.wav           # ⚠️ Only stored if store_audio_files=True
│       │   └── ...
│       └── text/
│           ├── context.txt     # Lecture background (if provided) - Always stored
│           ├── transcript.txt  # Timestamped full transcript - Only if store_transcription=True
│           ├── summary.txt     # Paragraph summaries - Always stored
│           └── perf.txt        # Performance statistics - Always stored
└── voiceprints/
    ├── speaker_001/
    │   └── embeddings.npy      # Speaker embeddings (N x 512 float32)
    ├── speaker_002/
    │   └── embeddings.npy
    └── alias.json              # {"Display Name": "speaker_001"}
```

## Architecture

The system uses an event-driven async I/O architecture with WebSocket-based real-time communication:

**Backend (Python):**
- FastAPI application with WebSocket endpoint
- Modular design (6 modules, ~2,800 lines):
  - `config.py`: Configuration management and logging
  - `asr.py`: VAD, ASR engine, speaker verification
  - `utils.py`: File operations and speaker management
  - `ai_service.py`: Ollama and Claude API integration
  - `session.py`: Session state management
  - `server.py`: WebSocket handlers and FastAPI app

**Frontend (React):**
- Single-page application (embedded in `index.html`)
- No build step required (React UMD + Babel Standalone)
- WebSocket binary protocol for audio streaming

**Audio Processing Pipeline:**
```
Browser Microphone (adaptive sample rate)
    → Resample to 16kHz → 240ms chunks
    → Server VAD Processor → Sentence segmentation
    → ASR Engine (FunASR) → Transcription
    → Speaker Verifier → Identity verification
    → AI Workers → Topic boundary detection + summarization
```

For detailed architecture documentation, see [architecture.md](./architecture.md).

## Advanced Features

### Lecture Context

Providing lecture context significantly improves AI accuracy for:
- Topic boundary detection (reduces false positives)
- Summary generation (better contextual understanding)
- Question hint generation (more relevant answers)

Example context:
```
Course: Introduction to Machine Learning
Topic: Neural Networks - Backpropagation Algorithm
Outline:
1. Forward pass computation
2. Loss function calculation
3. Gradient descent optimization
4. Chain rule application in backpropagation
```

### Speaker Verification

**Enrollment:**
- Collect 3-5 voice samples (10-20 seconds each)
- System uses internal VAD preprocessing + peak normalization
- Top-3 similarity averaging for robust verification

**Verification:**
- Real-time speaker identification during transcription
- "Major_Speaker" (lecturer) vs "Other_Speaker" (audience)
- Confidence scores displayed in transcript panel

**Best Practices:**
- Record samples in quiet environment
- Use natural speaking voice
- Add samples from historical transcripts with 60-75% confidence

### Question Hint System

**Dual-Trigger Mechanism:**
1. **Priority**: ASR completion (immediate generation after sentence ends)
2. **Fallback**: 1-second timeout (forced generation if ASR takes too long)

**Usage:**
1. Click "Question Hint" button when called upon unexpectedly
2. System sends 1 second of silence frames to trigger VAD completion
3. Claude analyzes all summaries + recent sentences to identify question and provide answer hints
4. Hint appears as green card in Summary panel

**Context Used:**
- All previous paragraph summaries
- All queued sentences (not yet summarized)
- Lecture context (if provided)

## Troubleshooting

**Issue: Models fail to load**
- Verify model files exist at configured paths
- Check CUDA availability: `python -c "import torch; print(torch.cuda.is_available())"`
- Review logs for specific error messages

**Issue: Poor ASR accuracy**
- Ensure microphone quality is adequate
- Check language setting matches lecture language
- Verify sample rate is 16kHz (resampling occurs automatically)

**Issue: Speaker verification always shows "Other_Speaker"**
- Lower threshold in config.py (try 0.65 instead of 0.70)
- Add more voice samples (aim for 5-8 samples)
- Ensure voice samples are recorded in similar acoustic environment

**Issue: Summaries not generating**
- Verify Ollama server is running: `curl http://localhost:19000/api/version`
- Check Claude API key is set: `echo $ANTHROPIC_API_KEY`
- Review logs for API timeout or rate limit errors
- Ensure queue reaches minimum length (20 sentences by default)

**Issue: WebSocket disconnects frequently**
- Check network stability
- Increase heartbeat interval in index.html (default: 25 seconds)
- Review browser console for error messages

**Issue: High latency in transcription**
- Ensure GPU is being used (check `nvidia-smi`)
- Reduce VAD `silence_threshold_sec` for faster segmentation (trade-off: may split mid-sentence)
- Consider using smaller Ollama model if boundary detection is slow

## Performance

Typical performance on recommended hardware (CUDA GPU):

- **ASR Inference**: 0.2-0.5 seconds per sentence
- **Speaker Verification**: 0.05-0.15 seconds
- **Topic Boundary Detection**: 2-5 seconds (Ollama, depends on model size)
- **Summary Generation**: 1-3 seconds (Claude API with caching)
- **End-to-End Latency**: 0.5-1.5 seconds (VAD detection to transcript display)

Performance metrics are saved to `perf.txt` in each session folder.

## License

This project is licensed under the GNU General Public License v3.0 (GPLv3).

See [LICENSE](./LICENSE) for full license text.

## Version History

**Do Not Go Gentle (v1.0.0)** - Initial release
- Real-time ASR with multi-language support
- AI-powered summarization and question hints
- Speaker verification system
- Session resume capability
- Web-based interface
