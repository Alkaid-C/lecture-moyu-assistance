# Askr Moyu Assistant

**English | [中文](./README_zh.md)**

**Version: Do Not Go Gentle (v1.0.0)**

A real-time lecture transcription and AI summarization system designed to help you meaningfully engage in lectures even when distracted.

---

## Overview

**What it does:** Provides real-time transcripts and AI-powered summaries to help you catch up after distractions.

**Who it's for:** Students and professionals who attend lectures or presentations and occasionally lose focus.

**Technology:** WebSocket + GPU-accelerated ASR + AI

---

## Key Features

### 1. Progressive Assistance Based on Distraction Length

**Short Distraction (1-2 minutes)**
- Real-time word-by-word transcripts appear on your screen
- Simply scroll back to see what you missed
- No AI processing needed - instant catch-up

**Extended Distraction (5+ minutes)**
- AI automatically detects topic boundaries in the lecture
- Generates paragraph-level summaries of each topic section
- Read condensed summaries instead of full transcripts to quickly understand what happened

**Emergency Assistance**
- If the lecturer unexpectedly calls on you to answer a question
- Click "Question Hint" button to get AI-generated answer hints
- System analyzes recent lecture content and the question to provide guidance

### 2. Speaker Identification

- Distinguish between the main speaker (lecturer) and other speakers (audience members)
- Record voice samples once, system remembers your voice across sessions
- Transcripts show who said what for better context

### 3. Session Recovery

- Accidentally closed your browser? No problem
- System keeps your session alive for 1 hour after disconnection
- Resume and continue from exactly where you left off

### 4. Multi-Language Support

- Supports Chinese, English, Japanese, and Cantonese
- Automatic language detection available
- AI summaries generated in the lecture's language

### 5. Privacy Controls

- Choose what gets saved: audio files, transcripts, or summaries only
- Control your data retention with simple configuration settings
- Review and delete session history at any time

---

## Use Case

This system is designed for **lecture-style settings** where:
- One person (lecturer/presenter) delivers most of the information
- You need to stay engaged but occasionally get distracted
- You want to catch up quickly without rewinding recordings
- You might unexpectedly be called upon to answer questions

**Typical users:**
- University students in lectures or seminars
- Professionals in training sessions or presentations
- Anyone who struggles with sustained attention in long talks
- People attending online or in-person educational events

**Privacy Notice:** This system records and processes audio, transcripts, and generates AI summaries. You have full control over what data is stored. Always obtain permission before recording lectures or meetings. See the Privacy & Data Retention section below for details.

---

## Quick Start

### 1. Installation

#### Prerequisites

- **Python 3.12**
- **Linux operating system** (tested on Ubuntu; Windows/macOS not tested)
- **NVIDIA GPU with CUDA support** (required for real-time performance)
  - Minimum: 6GB VRAM
  - Recommended: 8GB+ VRAM
- **Claude API key** (sign up at anthropic.com)
- **Ollama** (for local AI inference)

#### Install Dependencies

```bash
pip install fastapi==0.104.0 uvicorn==0.24.0 websockets \
    numpy soundfile \
    funasr torch torchaudio \
    pyannote.audio \
    webrtcvad \
    anthropic httpx json-repair
```

#### Download AI Models

**Step 1: Set up model directories**

Create directories for storing models (you can change the base path in `config.py` via `PATH_CFG.base_folder` and `PATH_CFG.model_cache_dir`):

```bash
mkdir -p /data/pcdata/transcription/models
```

**Step 2: Set environment variables for model caching**

```bash
export HF_HOME=/data/pcdata/transcription/models
export TRANSFORMERS_CACHE=/data/pcdata/transcription/models
export HUGGINGFACE_HUB_CACHE=/data/pcdata/transcription/models/hub
```

Add these to your `~/.bashrc` or `~/.zshrc` to make them permanent.

**Step 3: Download ASR model (SenseVoiceSmall)**

Download to the path specified in `config.py` (`ASR_CFG.model`, default: `/data/pcdata/transcription/models/SenseVoiceSmall`):

```bash
# Using git-lfs from ModelScope
git lfs install
git clone https://www.modelscope.cn/iic/SenseVoiceSmall.git /data/pcdata/transcription/models/SenseVoiceSmall
```

Alternative: Download from Hugging Face: `iic/SenseVoiceSmall`

**Step 4: Download speaker verification model**

Run this Python code once to download the model (it uses `SPEAKER_CFG.model`):

```python
from pyannote.audio import Model

model = Model.from_pretrained(
    "pyannote/wespeaker-voxceleb-resnet34-LM",
    cache_dir="/data/pcdata/transcription/models",
    trust_remote_code=True
)
```

#### Install and Configure Ollama

Ollama provides local AI inference for topic boundary detection (model specified in `AI_CFG.ollama_model`):

```bash
# Install Ollama (see https://ollama.ai for platform-specific instructions)

# Download the reasoning model (default: gpt-oss:20b)
ollama pull gpt-oss:20b

# Start Ollama server on the configured port (AI_CFG.ollama_host)
OLLAMA_HOST=0.0.0.0:19000 ollama serve
```

Keep this running in a separate terminal or run as a background service.

#### Set API Key

```bash
export ANTHROPIC_API_KEY=your_api_key_here
```

Add to your shell profile to make it permanent.

---

### 2. Required Configuration

Before first use, you **must** configure these settings in `config.py`:

**Verify model paths match your setup:**
- `ASR_CFG.model` - Path to SenseVoiceSmall model
- `PATH_CFG.model_cache_dir` - Where models are cached

**Verify Ollama connection:**
- `AI_CFG.ollama_host` - Must match your Ollama server address (default: `http://localhost:19000`)
- `AI_CFG.ollama_model` - Model name you downloaded (default: `gpt-oss:20b`)

**Optional: Change server port:**
- `SERVER_CFG.port` - Default is `19100`, change if port is already in use

All other settings have reasonable defaults and can be tuned later.

---

### 3. Start the Server

```bash
# From the project directory
python server.py
```

You should see:
```
Loading ASR model...
Loading speaker model...
Server started on http://0.0.0.0:19100
```

Model loading takes 10-30 seconds on first startup.

---

### 4. First-Time Setup

#### Access the Web Interface

Open your browser and go to:
```
http://localhost:19100
```

#### (Optional) Record Your Voice

If you want speaker identification:

1. Click **"Record Voice Sample"** button
2. Speak naturally for 10-20 seconds (read a paragraph or describe something)
3. Click **"Upload"** to save the sample
4. Repeat 2-3 times for better accuracy
5. Click **"Save Speaker"** and enter your name
6. Your voiceprint is now saved

You can skip this step if you don't need speaker identification.

---

## How to Use

### Starting a Lecture Session

1. **Click "Begin Session"** button at the top
2. A settings modal appears with these options:

   **Lecture Context (Optional)**
   - Provide background information about the lecture to improve AI accuracy
   - Example: "CS101 - Introduction to Algorithms, Topic: Binary Search Trees"
   - This helps the AI better understand topic boundaries and generate relevant summaries

   **Speaker Selection (Optional)**
   - Choose your saved voiceprint from the dropdown
   - If selected, transcripts will show "You" vs "Other_Speaker"
   - Leave empty if you don't need speaker identification

   **Language**
   - Select the lecture language: Chinese, English, Japanese, Cantonese, or Auto Detect
   - Auto Detect works well but may have slight delays

   **Enable AI Summary (Checkbox)**
   - Check this to enable automatic topic detection and summarization
   - Uncheck if you only want transcripts without AI processing
   - **Important:** AI processing requires both Ollama and Claude API to be configured

3. **Click "Start Session"**
4. Grant microphone permission when your browser asks
5. You'll see "Recording..." indicator - the session is now active

### During the Lecture

**Left Panel: Real-Time Transcripts**
- Shows word-by-word transcription as the lecture happens
- Each line shows: speaker name, timestamp, and what was said
- Automatically scrolls to show latest content
- Scroll up anytime to review what you missed

**Right Panel: AI Summaries** (if enabled)
- AI analyzes transcript continuously in the background
- When a topic boundary is detected, a summary paragraph appears
- Each summary includes:
  - Topic title
  - Paragraph summarizing key points from that section
  - Timestamp range
- Read summaries to catch up on extended distractions

**Question Hint Button** (Emergency Use)
- Click this when you're unexpectedly called on to answer a question
- System analyzes all summaries + recent sentences
- Generates a hint card showing:
  - What the question likely is
  - Suggested answer points
- Appears as a green card in the Summary panel

### Ending the Session

1. **Click "End Session"** button
2. Session data is saved to storage (location: `PATH_CFG.session_history_folder`)
3. Files saved depend on your privacy settings (see Configuration section)

### Session Recovery (Disconnection)

If your browser crashes or you accidentally close the tab:

1. Reopen the web interface within 1 hour
2. You'll see a "Resume Session" option
3. Click it to reconnect to your active session
4. Any summaries generated while you were disconnected will be sent to you

After 1 hour of disconnection, the session is automatically ended and saved.

### Managing Voice Samples

**View Saved Speakers**
- Dropdown menu shows all saved speaker profiles
- Each profile has a unique ID and display name

**Add More Samples to Existing Speaker**
- Select the speaker from dropdown
- Record and upload new samples
- Improves recognition accuracy (recommended: 5-8 total samples)

**Delete a Speaker**
- Currently requires manual file deletion from `PATH_CFG.voiceprints_folder`
- Each speaker has a folder named `speaker_XXX`

---

## Privacy & Data Retention

### What You Can Control

The system provides two privacy toggles in `config.py` (`PRIVACY_CFG`):

**1. Original Audio Files** (`store_audio_files`)
- **Default: `False`** (audio NOT saved)
- When `True`: Individual .wav files saved to `session_history/{session_id}/audio/`
- When `False`: Audio processed in memory only, discarded after transcription
- **Use case for enabling:** Need to review audio quality or debug recognition errors

**2. Word-by-Word Transcripts** (`store_transcription`)
- **Default: `True`** (transcripts saved)
- When `True`: Full verbatim transcripts saved to `session_history/{session_id}/text/transcript.txt`
- When `False`: Only AI summaries and question hints are saved
- **Use case for disabling:** Maximum privacy while keeping high-level summaries

### What is Always Stored

These files are saved **regardless of privacy settings**:
- **AI-generated summaries** (`summary.txt`) - Abstracted topic overviews, not verbatim
- **Question hints** - AI-generated assistance, not original speech
- **Lecture context** (`context.txt`) - Background info you provided
- **Performance statistics** (`perf.txt`) - Technical metadata, no content

### Recommendations

**For sensitive lectures:**
- Set both `store_audio_files=False` and `store_transcription=False`
- Only summaries will be saved (no verbatim content)
- Be aware summaries may still contain sensitive information

**For personal review:**
- Keep `store_transcription=True` to review full transcripts later
- Set `store_audio_files=False` to save disk space

**Legal compliance:**
- Always obtain permission from instructors before recording lectures
- Check your institution's recording policies
- Be aware of local recording consent laws

### Data Location and Deletion

All session data is stored in: `PATH_CFG.session_history_folder` (default: `/data/pcdata/transcription/session_history/`)

Each session creates a folder: `YYYYMMDD_HHMM/` (e.g., `20250315_1430/`)

To delete session data: Simply delete the session folder.

---

## Configuration

All settings are in `config.py`. Open the file and modify the configuration classes.

### Server Settings (`SERVER_CFG`)

```python
@dataclass
class ServerConfig:
    host: str = "0.0.0.0"  # Network interface to bind
    port: int = 19100       # Server port
```

**When to change:**
- `port`: If 19100 is already in use by another application
- `host`: Keep `"0.0.0.0"` to accept connections from any network interface

---

### ASR Settings (`ASR_CFG`)

```python
@dataclass
class ASRConfig:
    model: str = "/data/pcdata/transcription/models/SenseVoiceSmall"
    device: str = "cuda:0"
    cache_dir: Optional[str] = None
```

**Parameters:**
- `model`: Local path to ASR model directory (must exist before starting server)
- `device`:
  - `"cuda:0"` - Use first GPU (recommended)
  - `"cuda:1"` - Use second GPU (if you have multiple GPUs)
  - `"cpu"` - CPU-only mode (very slow, not recommended for real-time use)
- `cache_dir`: FunASR cache directory (usually leave as `None` to use default)

**When to change:**
- `model`: If you stored the model in a different location
- `device`: If using multi-GPU system or CPU-only mode

---

### Speaker Verification Settings (`SPEAKER_CFG`)

```python
@dataclass
class SpeakerConfig:
    model: str = "pyannote/wespeaker-voxceleb-resnet34-LM"
    device: str = "cuda:0"
    threshold: float = 0.70
    max_voiceprint_samples: int = 16
```

**Parameters:**
- `model`: HuggingFace model ID (do not change unless using different model)
- `device`: GPU to use (same as `ASR_CFG.device`)
- `threshold`: **Cosine similarity threshold for speaker matching**
  - Range: 0.0 to 1.0
  - Default: 0.70 (balanced)
  - Higher = more strict (fewer false positives, more false negatives)
  - Lower = more lenient (more false positives, fewer false negatives)
- `max_voiceprint_samples`: Maximum voice samples to keep per speaker (older samples discarded when limit reached)

**When to change:**
- `threshold`:
  - **Too many false "Other_Speaker"?** Lower to 0.65-0.68
  - **Too many false "You"?** Raise to 0.72-0.75
- `max_voiceprint_samples`: Increase if you want to collect more voice samples per person (uses more memory)

---

### AI Service Settings (`AI_CFG`)

```python
@dataclass
class AIConfig:
    ollama_host: str = "http://localhost:19000"
    ollama_model: str = "gpt-oss:20b"
    ollama_timeout: int = 30
    summary_check_interval: int = 5
    summary_force_threshold: int = 80
    summary_min_length: int = 20
    anthropic_api_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    claude_model: str = "claude-sonnet-4-5-20250929"
    max_tokens: int = 1024
```

**Ollama Settings:**
- `ollama_host`: URL where Ollama server is running (include port)
- `ollama_model`: Model name for topic boundary detection
  - Must be a reasoning-capable model (tested: `gpt-oss:20b`)
  - Larger models = better accuracy, slower performance
- `ollama_timeout`: Seconds to wait for Ollama response before giving up

**Summary Generation Settings:**
- `summary_check_interval`: How often (seconds) to check if a topic boundary exists
  - Lower = more responsive, higher CPU usage
  - Higher = less responsive, lower CPU usage
- `summary_min_length`: Minimum sentences before attempting boundary detection
  - Prevents summarizing too-short segments
  - Recommended: 15-25 sentences
- `summary_force_threshold`: Force summary after this many sentences even without detected boundary
  - Prevents unbounded transcript accumulation
  - Recommended: 60-100 sentences

**Claude Settings:**
- `anthropic_api_key`: API key (loaded from environment variable by default)
- `claude_model`: Model ID for summarization
  - Sonnet 4.5 recommended for quality
  - Haiku available for faster/cheaper processing
- `max_tokens`: Maximum length of generated summaries

**When to change:**
- `ollama_host`: If running Ollama on different machine or port
- `ollama_model`: If using different local reasoning model
- `summary_min_length`: Lower (15) for shorter lectures, higher (30) for very long lectures
- `summary_force_threshold`: Lower (60) if you want more frequent summaries

---

### File Path Settings (`PATH_CFG`)

```python
@dataclass
class PathConfig:
    base_folder: str = "/data/pcdata/transcription"
    model_cache_dir: str = "/data/pcdata/transcription/models"
```

**Parameters:**
- `base_folder`: Root directory for all application data
  - Subdirectories created automatically:
    - `session_history/` - Session transcripts and summaries
    - `voiceprints/` - Speaker voice samples
- `model_cache_dir`: Where AI models are cached

**When to change:**
- `base_folder`: If you want to store data on different drive/partition
- `model_cache_dir`: If you want models stored separately from session data

**Important:** After changing paths, you must move existing data manually or start fresh.

---

### Privacy Settings (`PRIVACY_CFG`)

```python
@dataclass
class PrivacyConfig:
    store_audio_files: bool = False
    store_transcription: bool = True
```

See "Privacy & Data Retention" section above for detailed explanation.

**Quick reference:**
- **Maximum privacy:** Both `False` (only summaries saved)
- **Balanced:** `store_audio_files=False`, `store_transcription=True` (default)
- **Full archival:** Both `True` (everything saved)

---

### Audio Processing Settings (`AUDIO_CFG`)

```python
@dataclass
class AudioConfig:
    sample_rate: int = 16000
    max_buffer_seconds: int = 60
```

**Parameters:**
- `sample_rate`: Audio sampling rate in Hz
  - **Do not change** - ASR model requires 16kHz
- `max_buffer_seconds`: Maximum audio buffer duration before forced processing
  - Prevents memory overflow during very long silence periods

**When to change:**
- `max_buffer_seconds`: Lower (30) if experiencing memory issues on low-RAM systems

---

### Voice Activity Detection Settings (`VAD_CFG`)

Advanced settings for tuning sentence segmentation behavior. Most users should **not** modify these.

```python
@dataclass
class VADConfig:
    aggressiveness: int = 2
    frame_duration_ms: int = 30
    silence_threshold_sec: float = 0.60
    min_sentence_duration_sec: float = 0.5
    max_sentence_duration_sec: int = 24
    padding_ms: int = 180
    relax_min_silence_frames: int = 1
    force_split_at_sec: int = 18
    max_frames: int = 1000
    latency_factor: float = 0.2
    weight_factor: float = 0.25
```

**Key Parameters:**

**`aggressiveness` (0-3)**
- How aggressively to filter out non-speech audio
- 0 = least aggressive (keeps more audio, may include breathing/noise)
- 3 = most aggressive (stricter voice detection, may cut off soft speech)
- Default: 2 (balanced)

**`silence_threshold_sec`**
- How long a silence must last before considering it a sentence boundary
- Lower = faster sentence segmentation, may split mid-sentence
- Higher = more complete sentences, higher latency
- Default: 0.60 seconds

**`latency_factor` (Stage 1 algorithm)**
- Scaling factor for dynamic silence threshold
- Lower = more aggressive splitting (lower latency)
- Higher = more conservative splitting (more complete sentences)
- Range: 0.1 - 0.5
- Default: 0.2

**`weight_factor` (Stage 2 algorithm)**
- Preference weight for later silence points in long sentences
- Higher = prefer splitting later (more complete sentences)
- Lower = prefer splitting earlier (lower latency)
- Range: 0.0 - 0.5
- Default: 0.25

**When to change:**

**If transcripts split mid-sentence too often:**
- Increase `silence_threshold_sec` to 0.70-0.80
- Increase `weight_factor` to 0.30-0.35

**If latency is too high:**
- Decrease `silence_threshold_sec` to 0.50-0.55
- Decrease `latency_factor` to 0.15

**If background noise causes issues:**
- Increase `aggressiveness` to 3
- Increase `min_sentence_duration_sec` to 0.8-1.0

---

### Multi-Language AI Prompts

System prompts for AI services are stored in `prompts.json` with support for English, Chinese, and Japanese.

**To customize prompts:**
1. Open `prompts.json` in a text editor
2. Modify the prompt text under the desired language key:
   - `boundary_detection` - Prompt for topic boundary detection (Ollama)
   - `summarization` - Prompt for summary generation (Claude)
   - `question_hint` - Prompt for question hint generation (Claude)
3. Save and restart the server

**Example structure:**
```json
{
  "boundary_detection": {
    "english": "Your custom prompt here...",
    "chinese": "你的自定义提示词...",
    "japanese": "カスタムプロンプト..."
  }
}
```

---

## Technical Overview

### System Architecture

**Backend (Python FastAPI)**
- Async WebSocket server for real-time bidirectional communication
- Modular design with 6 core modules (~2,800 lines total):
  - `config.py` - Centralized configuration and logging
  - `asr.py` - Voice activity detection, ASR, speaker verification
  - `utils.py` - File I/O and speaker management
  - `ai_service.py` - Ollama and Claude API integration
  - `session.py` - Session state and orchestration
  - `server.py` - WebSocket handlers and HTTP endpoints

**Frontend (React 18)**
- Single-page application with no build step required
- Uses React UMD + Babel Standalone for in-browser JSX compilation
- Hybrid state management (useState + useRef) to handle audio callback closures

**Audio Processing Pipeline**
1. Browser captures microphone input (adaptive sample rate)
2. Frontend resamples to 16kHz mono, sends 240ms chunks via WebSocket
3. Backend VAD processor buffers and segments into sentences
4. ASR engine transcribes each sentence
5. Speaker verifier identifies speaker (if enabled)
6. Background AI workers detect topic boundaries and generate summaries

**Intelligent Sentence Segmentation**
- Two-stage algorithm balances latency and accuracy:
  - **Stage 1:** Dynamic silence threshold based on sentence duration
  - **Stage 2:** Weighted backoff to prefer later silence points for natural boundaries

**Performance Optimizations**
- All blocking operations (ASR, speaker verification) run in thread pools
- Claude API uses prompt caching (1-hour TTL) to reduce costs
- Bounded buffers prevent memory growth
- Async I/O throughout for high concurrency

For detailed architecture documentation, see [architecture.md](./architecture.md).

---

## Troubleshooting

### Server Won't Start

**"Model not found" error:**
1. Verify model path in `config.py` matches where you downloaded models
2. Check `ASR_CFG.model` exists: `ls /data/pcdata/transcription/models/SenseVoiceSmall`
3. Ensure environment variables are set (HF_HOME, etc.)

**"CUDA not available" error:**
1. Check GPU: `nvidia-smi`
2. Verify PyTorch CUDA: `python -c "import torch; print(torch.cuda.is_available())"`
3. Install CUDA-enabled PyTorch if needed

**"Port already in use" error:**
- Change `SERVER_CFG.port` in `config.py` to different port (e.g., 19101)

---

### Transcription Issues

**No transcripts appearing:**
1. Check browser console for WebSocket connection errors
2. Verify microphone permission was granted
3. Ensure you clicked "Start Session" (not just "Begin Session")
4. Try speaking louder - audio may be too quiet

**Transcripts very delayed (>5 seconds):**
1. Ensure GPU is being used: check `ASR_CFG.device = "cuda:0"`
2. Monitor GPU usage: `nvidia-smi` should show python process
3. Lower `VAD_CFG.silence_threshold_sec` to 0.50 for faster splitting
4. Check system load - other GPU processes may be competing

**Sentences split in wrong places:**
1. Increase `VAD_CFG.silence_threshold_sec` to 0.70-0.80
2. Increase `VAD_CFG.weight_factor` to 0.30
3. If lecturer speaks very slowly, decrease `VAD_CFG.min_sentence_duration_sec` to 0.3

**Poor transcription accuracy:**
1. Verify correct language selected (or use Auto Detect)
2. Ensure microphone quality is adequate
3. Check for background noise interference
4. Increase `VAD_CFG.aggressiveness` to 3 to filter noise

---

### Speaker Verification Issues

**Always shows "Other_Speaker" instead of "You":**
1. Lower `SPEAKER_CFG.threshold` to 0.65 (in `config.py`)
2. Record more voice samples (aim for 5-8 total)
3. Ensure samples recorded in similar acoustic environment as lectures
4. Speak naturally when recording samples (don't whisper or shout)

**Incorrectly identifies other speakers as "You":**
1. Raise `SPEAKER_CFG.threshold` to 0.72-0.75
2. Re-record voice samples in quieter environment
3. Ensure samples are 10-20 seconds each (not too short)

---

### AI Summary Issues

**No summaries generating:**
1. Check Ollama is running: `curl http://localhost:19000/api/version`
2. Verify Claude API key: `echo $ANTHROPIC_API_KEY`
3. Ensure "Enable AI Summary" was checked when starting session
4. Check logs for API errors (timeout, rate limits)
5. Wait for minimum sentence count (default: 20 sentences before first boundary check)

**Summaries too frequent:**
1. Increase `AI_CFG.summary_min_length` to 30-40
2. Provide better lecture context to reduce false boundary detections

**Summaries too infrequent:**
1. Decrease `AI_CFG.summary_min_length` to 15
2. Decrease `AI_CFG.summary_force_threshold` to 60

**Summaries not relevant/accurate:**
1. Provide detailed lecture context when starting session
2. Use better Ollama model for boundary detection (larger parameter count)
3. Check that lecture language matches AI prompt language

---

### Connection Issues

**WebSocket disconnects frequently:**
1. Check network stability
2. Increase heartbeat interval in browser console
3. Review browser console for specific error messages
4. Ensure firewall allows WebSocket connections

**Cannot resume session after disconnect:**
1. Check if more than 1 hour passed (sessions expire after 1 hour)
2. Verify server didn't restart (sessions lost on restart)
3. Check server logs for session cleanup messages

---

### Question Hint Issues

**"Question Hint" button does nothing:**
1. Wait 2-3 seconds - hint generation takes time
2. Check browser console for errors
3. Ensure Claude API key is valid and has credits
4. Check if recent sentences exist (can't generate hint with no context)

**Hint not relevant to actual question:**
1. Provide detailed lecture context at session start
2. Ensure recent sentences were transcribed correctly
3. System relies on detecting question in recent speech - may not work if question was asked long ago

---

## Performance

Typical performance on GPU-equipped system:

| Operation | Time | Notes |
|-----------|------|-------|
| ASR Inference | 0.2-0.5s | Per sentence |
| Speaker Verification | 0.05-0.15s | Per sentence |
| Topic Boundary Detection | 2-5s | Depends on Ollama model size |
| Summary Generation | 1-3s | Claude API with caching |
| End-to-End Latency | 0.5-1.5s | VAD detection → transcript display |

Tested on: NVIDIA RTX 3090 (24GB VRAM)

Performance metrics are logged to `perf.txt` in each session folder.

---

## License

This project is licensed under the GNU General Public License v3.0 (GPLv3).

See [LICENSE](./LICENSE) for full license text.

**What this means:**
- You can freely use, modify, and distribute this software
- If you distribute modified versions, you must release source code under GPLv3
- No warranty provided - use at your own risk

---

## Version History

### Do Not Go Gentle (v1.0.0) - Initial Release

**What's included:**
- Real-time lecture transcription with multi-language support
- AI-powered topic detection and summarization
- Emergency question hint system
- Speaker identification and voice biometrics
- Session recovery after disconnections
- Privacy controls for data retention
- Web-based interface with live updates

**Known limitations:**
- Linux only (not tested on Windows/macOS)
- Requires NVIDIA GPU (CPU mode too slow for real-time use)
- 1-hour session timeout after disconnection
- Speaker verification supports one enrolled speaker per session

**Version name:** "Do Not Go Gentle" references Dylan Thomas's poem - encouraging active engagement rather than passive observation during lectures.

