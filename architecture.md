# Architecture Documentation

## Overview

Real-time lecture transcription and intelligent summarization system built as a modular FastAPI WebSocket server with embedded React frontend. The system performs live speech recognition, speaker verification, topic-based segmentation, and AI-powered summarization.

**Architecture**: Event-driven async I/O with WebSocket-based real-time communication
**Deployment**: Single-user internal network environment requiring GPU
**Codebase**: Modularized Python server (6 modules, 2,768 lines) with embedded SPA
**Type Safety**: Comprehensive type hints with `from __future__ import annotations` throughout

## Module Structure

The codebase is organized into 6 focused modules:

```
config.py (186 lines)
  └── Configuration, logging, prompts

asr.py (575 lines)
  └── VADProcessor, ASR engine, SpeakerVerifier
      └── Depends on: config

utils.py (160 lines)
  └── Speaker management, file utilities
      └── Depends on: config, asr (runtime import)

ai_service.py (323 lines)
  └── Ollama boundary detection, Claude summarization
      └── Depends on: config
      └── TYPE_CHECKING import: session (for type hints only)

session.py (429 lines)
  └── ClientSession, PerformanceMetrics, CallbackRegistry
      └── Depends on: config, asr, utils
      └── Exports: callback_registry (breaks circular import)

server.py (1,095 lines)
  └── FastAPI app, WebSocket handlers, AI workers
      └── Depends on: ALL modules above
      └── Registers callbacks at startup
```

**Dependency Injection Pattern**: `session.py` uses `CallbackRegistry` to avoid circular imports. Server functions (`generate_and_send_hint`, `handle_end_session`) are registered as callbacks at startup.

## System Architecture

```
Browser (React SPA)
    |
    | WebSocket (Binary Protocol)
    v
FastAPI Server (server.py)
    |-- WebSocket Handler (single client enforcement)
    |-- Audio Processing Pipeline
    |   |-- VAD Processor (asr.py - sentence segmentation)
    |   |-- ASR Engine (asr.py - FunASR SenseVoiceSmall)
    |   |-- Speaker Verifier (asr.py - pyannote.audio)
    |-- AI Analysis Workers (server.py)
    |   |-- Summarization Worker (ai_service.py - Ollama + Claude)
    |   |-- Question Hint Generator (ai_service.py - Claude)
    |-- Session Management (session.py)
        |-- Active Session (ClientSession)
        |-- Orphaned Session (1 hour timeout for reconnection)
        |-- File Storage (utils.py - audio WAV + transcripts/summaries)
```

## Core Components

### Configuration (config.py)

All configuration uses `@dataclass` pattern with centralized logging and prompt management:

- **ServerConfig**: host="0.0.0.0", port=19100
- **ASRConfig**: model="iic/SenseVoiceSmall", device="cuda:0"
- **SpeakerConfig**: model="pyannote/wespeaker-voxceleb-resnet34-LM", threshold=0.70, max_voiceprint_samples=16
- **AIConfig**: ollama_model="gpt-oss:20b", claude_model="claude-sonnet-4-5-20250929"
- **PathConfig**: base_folder="/data/pcdata/transcription"
- **AudioConfig**: sample_rate=16000, max_buffer_seconds=60
- **VADConfig**: aggressiveness=2, silence_threshold_sec=0.60, latency_factor=0.2, weight_factor=0.25

**Prompts**: All AI prompts externalized in `prompts.json` with multi-language support (English, Chinese, Japanese).

**Logging**: Structured JSON logging with `log_info()`, `log_warning()`, `log_error()` helpers.

### VADProcessor (asr.py)

Server-side Voice Activity Detection with intelligent sentence segmentation.

**State**:
- `speech_frames`: deque(maxlen=1000)
- `is_speaking`, `silence_count`
- `first_speech_frame_idx`, `last_speech_frame_idx`

**Two-Stage Splitting Algorithm**:

**Stage 1 - Dynamic Silence Threshold**:
```python
ratio = min(buffer_duration / max_duration, 1.0)
dynamic_threshold = silence_threshold × (1 - latency_factor × ratio)
```
Reduces latency as buffer fills (20% reduction at full buffer).

**Stage 2 - Weighted Silence Midpoint**:
```python
score = silence_duration × (1 + weight_factor × position_ratio)
```
Finds optimal split point using weighted scoring, preferring later silence segments.

**Key Methods**:
- `process_frame(audio_chunk)` → Optional[Tuple[np.ndarray, Dict]]
- `find_split_point_relaxed()` → Optional[int]

### CallbackRegistry (session.py)

**Dependency Injection Pattern** to eliminate circular imports between `session.py` and `server.py`.

**Design**:
```python
class CallbackRegistry:
    hint_generator: Optional[Callable[[ClientSession, WebSocket], Awaitable[None]]]
    session_ender: Optional[Callable[[ClientSession], Awaitable[Dict[str, Any]]]]

    def set_hint_generator(self, fn) -> None
    def set_session_ender(self, fn) -> None
```

**Usage**:
- `session.py`: Invokes `callback_registry.hint_generator(session, websocket)` instead of runtime import
- `server.py`: Registers callbacks at startup:
  ```python
  callback_registry.set_hint_generator(generate_and_send_hint)
  callback_registry.set_session_ender(handle_end_session)
  ```

**Benefits**:
- Eliminates circular dependency
- Clean unidirectional import flow
- Testable in isolation
- Type-safe with comprehensive type hints

### ClientSession (session.py)

Per-connection state management.

**State** (all attributes fully type-annotated):
- `websocket`: WebSocket connection
- `audio_buffer`: deque - 60 seconds circular buffer
- `vad_processor`: VADProcessor instance
- `session_id`: Optional[str], `session_folder`: Optional[str], `session_start_time`: Optional[str]
- `summary_enabled`: bool
- `speaker_id`: Optional[str], `voiceprint_embeddings`: List[Any]
- `asr_deque`: deque(maxlen=200) - transcript queue for summarization
- `summary_list`: List[Dict[str, Any]] - generated summaries
- `lecture_context`: Optional[str] - domain knowledge for AI prompts
- `need_hint`: bool, `hint_request_time`: Optional[float]
- `performance`: PerformanceMetrics
- `language`: str - for prompt selection

**Key Methods**:
- `process_audio_chunk(audio_samples, language)` → Optional[Dict[str, Any]]
- `transcribe_sentence(audio, language, vad_meta)` → Optional[Dict[str, Any]]
- `_transcribe_sentence_sync()` → Optional[Dict[str, Any]] - runs in thread pool via `asyncio.to_thread()`

### PerformanceMetrics (session.py)

Performance tracking with type-safe recording methods.

**Tracked Metrics**:
- Sentence statistics (count, duration, character length, relaxed VAD triggers)
- Processing times (ASR, speaker verification, boundary detection)
- Queue management (max length, remaining after summaries)
- Question hint wait times

**Key Methods** (all return `None`):
- `record_sentence(duration, char_length, relaxed)` → None
- `record_asr_time(elapsed)` → None
- `record_speaker_time(elapsed)` → None
- `record_boundary_time(elapsed)` → None
- `to_pref_text()` → str - generates performance report

### SpeakerVerifier (asr.py)

Speaker identification via embedding similarity with robust preprocessing.

**Components**:
- `model`: pyannote.audio Inference (512-dim embeddings)
- `vad`: webrtcvad.Vad(aggressiveness=3) - internal VAD for preprocessing
- `threshold`: 0.70
- `min_speech_samples`: 8000 (500ms minimum)

**Internal VAD Preprocessing**:
```python
_preprocess_audio_with_vad(audio_float32) -> np.ndarray
```
1. Peak normalization to -0.5 dBFS (0.95 amplitude)
2. Frame-by-frame VAD filtering (30ms frames)
3. Returns only pure speech segments
4. Minimum 500ms speech required

**Top-3 Averaging Strategy**:
```python
if len(embeddings) >= 3:
    similarities.sort(reverse=True)
    final_similarity = sum(similarities[:3]) / 3.0
else:
    final_similarity = max(similarities)
```
Reduces false positives from single noisy samples.

**Key Methods**:
- `extract_embedding(audio)` → torch.Tensor (512-dim)
- `verify_speaker(audio, embeddings)` → Tuple[str, float]

### AI Service (ai_service.py)

Ollama and Claude API integration with comprehensive type hints.

**Key Functions**:
- `check_topic_boundary_ollama(sentences, context, lecture_context, language)` → Tuple[Optional[int], str]
  - Returns: (boundary index 1..N or None, confidence level)
  - Uses `prompts.json` with language selection
  - Timeout: 40s

- `generate_summary_claude(sentences, context, lecture_context, language)` → str
  - Claude API with prompt caching (1h TTL)
  - 3 retry attempts with exponential backoff
  - Returns summary or "[总结生成失败]"

- `generate_question_hint(session)` → str
  - No caching (prioritizes response speed)
  - Returns question+answer or error message

- `should_cut_by_queue_fill(confidence, current_len, max_queue_size)` → bool
  - Discrete threshold strategy for boundary decisions

**TYPE_CHECKING Pattern**:
```python
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from session import ClientSession  # Type hints only, no runtime import
```

### Utilities (utils.py)

Speaker management and file operations with type-safe interfaces.

**Speaker Management**:
- `load_speaker_embeddings(speaker_id, session)` → bool
  - Runtime import of `speaker_verifier` to avoid circular dependency
  - Loads embeddings from `.npy` files

- `save_speaker_embeddings(speaker_id, embeddings)` → bool
- `generate_new_speaker_id()` → str
- `resolve_speaker_alias(name)` → str
- `update_alias(alias, speaker_id)` → None
- `get_speaker_alias(speaker_id)` → Optional[str]

**File Management**:
- `ensure_folders()` → None - creates necessary directories
- `temporary_wav_file(audio, sample_rate)` → Generator[str, None, None]
  - Context manager for temporary WAV files with automatic cleanup

## Data Flow

### Audio Processing Pipeline

```
Browser Microphone (adaptive sample rate)
    | Resample to 16kHz
    | Buffer 3840 samples (240ms)
    v
session.py: ClientSession.process_audio_chunk()
    | Server Audio Buffer (60s circular buffer)
    | Extract 480 samples (30ms frames)
    v
asr.py: VADProcessor.process_frame()
    | Speech detection + intelligent segmentation
    | Two-stage splitting algorithm
    v
session.py: ClientSession.transcribe_sentence()
    | asyncio.to_thread() for blocking operations
    v
asr.py: transcribe_audio() [FunASR]
    | Save to audio/{index}.wav (utils.py)
    | Noise filtering (duration/chars < 0.5 → discard)
    v
asr.py: SpeakerVerifier.verify_speaker()
    | Peak normalization + internal VAD
    | Embedding extraction (512-dim)
    | Top-3 similarity averaging
    v
session.py: Return transcription result
    | WebSocket JSON response (server.py)
    | Append to text/transcript.txt
    | Enqueue to asr_deque (if summary enabled)
    | Trigger callback_registry.hint_generator if need_hint=True
```

### AI Summarization Pipeline

```
server.py: summarization_worker(session)
    | 1s check interval, single lock enforcement
    | Check queue length
    | >= 80: force_generate_summary()
    | >= 20 && len%5==0: check boundary
    v
ai_service.py: check_topic_boundary_ollama()
    | Model: gpt-oss:20b (configurable)
    | Input: sentences + lecture_context from prompts.json
    | Output: {boundary: 1..N or null, confidence: high/mid/low}
    | Timeout: 40s
    v
ai_service.py: should_cut_by_queue_fill()
    | Discrete threshold strategy based on queue_ratio
    | Decides if boundary warrants split
    v
server.py: generate_and_send_summary()
    | Split asr_deque at boundary
    v
ai_service.py: generate_summary_claude()
    | Model: claude-sonnet-4-5-20250929
    | System prompt (cached, 1h TTL, includes lecture_context)
    | Previous summaries (cached, 1h TTL)
    | Current sentences (not cached)
    | Max tokens: from config
    | 3 retry attempts with exponential backoff (3 * 2^attempt seconds)
    v
server.py: Send summary to client
    | Append to session.summary_list
    | Update last_sent_summary_index
```

**Discrete Threshold Strategy**:
```python
queue_fill_ratio = current_len / 80

if ratio < 0.7:
    allow_split = (confidence == "high")
elif ratio < 0.9:
    allow_split = (confidence in {"high", "mid"})
else:
    allow_split = (confidence in {"high", "mid", "low"})
```

### Question Hint Data Flow

```
User clicks "Question Hint"
    | 1. Send 1s silence frames (trigger VAD completion)
    | 2. Send question_hint message
    v
server.py: route_message() handles 'question_hint'
    | Set session.need_hint = True
    | Record hint_request_time
    | Create task: delayed_hint_check(session, websocket)
    v
Dual Trigger Mechanism
    | Priority: ASR completion in process_audio_chunk()
    |   → callback_registry.hint_generator(session, websocket)
    | Fallback: 1s timeout in delayed_hint_check()
    |   → generate_and_send_hint(session, websocket)
    v
server.py: generate_and_send_hint()
    | Calls ai_service.generate_question_hint(session)
    v
ai_service.py: generate_question_hint()
    | Claude API (no caching - prioritizes speed)
    | Input: lecture_context + all summaries + all asr_deque
    | Task: identify question + provide answer
    | Temperature: 0.1
    | 3 retry attempts
    v
server.py: Send hint to client
    | WebSocket JSON response (green card in Summary panel)
    | Record performance.hint_wait_times
```

## WebSocket Protocol

### Binary Message Structure

```
+-------------------+-------------------+------------------------+
| 4 bytes           | N bytes           | M bytes                |
| Header Length     | JSON Header       | PCM int16 Audio        |
| (little-endian)   | (UTF-8)           | (raw bytes)            |
+-------------------+-------------------+------------------------+
```

**Decoding**:
```python
header_length = struct.unpack('<I', data[:4])[0]
header_bytes = data[4:4+header_length]
header = json.loads(header_bytes.decode('utf-8'))
audio_bytes = data[4+header_length:]
audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
```

### Key Message Types

**Client → Server**:
- `audio_chunk`: Real-time audio stream (3840 samples, 240ms)
- `begin_session`: Start session with {summary, speaker, context}
- `resume_session`: Restore orphaned session
- `end_session`: Finalize session
- `question_hint`: Emergency question detection
- `add_voicesample_by_audio`, `add_voicesample_by_index`: Voice sample management
- `save_voiceprint`: Save embeddings with alias
- `load_speaker`, `clear_speaker`, `list_speaker`: Speaker management

**Server → Client**:
- `session_status`: Connection initialization (has_active_session, session_id, disconnected_seconds)
- `transcription`: ASR result {text, speaker, confidence, timestamp, duration, asr_time, speaker_time}
- `summary`: Paragraph summary {summary, timestamp, sentence_count, index}
- `question_hint`: {content, timestamp} - question+answer or "No clear question detected"
- `speaker_list`, `voiceprint_response`: Speaker management responses
- `ping`: Heartbeat (30s interval)

## File Organization

```
/data/pcdata/transcription/
├── session_history/
│   └── YYYYMMDD_HHMM/          # Session ID
│       ├── audio/
│       │   ├── 0.wav           # 16kHz float32 WAV files
│       │   ├── 1.wav
│       │   └── ...
│       └── text/
│           ├── context.txt     # Lecture background (if provided)
│           ├── transcript.txt  # Real-time transcript log
│           ├── summary.txt     # Final summary compilation
│           └── perf.txt        # Performance statistics
└── voiceprints/
    ├── speaker_001/
    │   └── embeddings.npy      # (N, 512) float32 array
    ├── speaker_002/
    │   └── embeddings.npy
    └── alias.json              # {"Display Name": "speaker_001"}
```

## Session Lifecycle

```
No Session
    | begin_session
    v
Active Session <─────┐
    |                 | resume_session
    | disconnect      |
    v                 |
Orphaned Session ────┘
(1h timeout)
    | timeout or end_session
    v
Session Ended
```

### Orphaned Session Management

**Disconnect** (server.py: handle_disconnect_cleanup()):
1. Send 1s silence frames (trigger VAD completion)
2. Lock `session_module.orphaned_session_lock`
3. Save session → `session_module.orphaned_session`
4. Record `session_module.last_disconnect_time`
5. Summarization worker continues (handles exceptions)

**Reconnect** (server.py: handle_resume_session()):
1. New connection → handle_websocket_connect() sends `session_status`
2. Client displays "Resume Session" button
3. User clicks → send `resume_session`
4. Lock `orphaned_session_lock`
5. Rebind websocket
6. Load `text/context.txt` → restore `lecture_context`
7. Resend unsent summaries (where index > last_sent_summary_index)
8. Clear orphaned state

**Cleanup Worker** (session.py: orphaned_session_cleanup_worker()):
- Runs every 60s in background
- Checks if `orphaned_session` exists and timeout exceeded (3600s)
- Calls `callback_registry.session_ender(orphaned_session)` to end session
- Clears orphaned state

## Technology Stack

### Backend

| Component | Technology | Model/Version |
|-----------|-----------|---------------|
| Web Framework | FastAPI | 0.104.0+ |
| ASGI Server | Uvicorn | 0.24.0+ |
| Async Runtime | asyncio | Python stdlib |
| ASR | FunASR SenseVoiceSmall | iic/SenseVoiceSmall |
| Speaker Verification | pyannote.audio | pyannote/wespeaker-voxceleb-resnet34-LM |
| Topic Boundary | Ollama | gpt-oss:20b (configurable) |
| Summarization | Claude | claude-sonnet-4-5-20250929 |
| VAD | webrtcvad | 2.0.10+ |
| Audio I/O | soundfile | 0.12.0+ |

### Frontend

- **Framework**: React 18 (UMD build, no compilation)
- **State Management**: useState + useRef hybrid (avoids closure traps)
- **Styling**: Tailwind CSS (CDN)
- **Transpiler**: Babel Standalone (in-browser JSX)

### Audio Processing

**Frontend**:
```
navigator.mediaDevices.getUserMedia()
    → AudioContext (adaptive sample rate)
    → ScriptProcessorNode (4096 buffer)
    → Resample to 16kHz (linear interpolation)
    → Accumulate 3840 samples (240ms)
    → Binary WebSocket message
```

**Backend**:
- VAD: webrtcvad (aggressiveness=2, 30ms frames)
- Format: PCM int16, 16kHz mono
- Buffer: 60s circular buffer (deque maxlen=960000)

## Performance Optimizations

### Async I/O Patterns

**Thread Pool Offloading**:
```python
result = await asyncio.to_thread(
    self._transcribe_sentence_sync,
    audio_float32, audio_path, audio_index, language, timestamp, duration
)
```
Prevents blocking event loop for ASR and speaker verification.

**Background Workers**:
- `summarization_worker(session)`: 1s check interval
- `orphaned_session_cleanup_worker()`: 60s check interval
- `heartbeat()`: 30s ping interval

### Prompt Caching

**Claude API Caching Strategy**:
```python
system_blocks = [{
    "type": "text",
    "text": system_msg,  # Includes lecture_context
    "cache_control": {"type": "ephemeral", "ttl": "1h"}
}]

user_blocks = [
    {
        "type": "text",
        "text": "Previously generated topical summaries:\n" + context_str,
        "cache_control": {"type": "ephemeral", "ttl": "1h"}
    },
    {
        "type": "text",
        "text": "\nCurrent topical block to summarize:\n" + sentences_str
        # NOT cached - changes every time
    }
]
```

Benefits: Reduced API costs and faster response times.

### Memory Management

**Bounded Buffers**:
- `audio_buffer`: deque(maxlen=960000) - 60 seconds
- `asr_deque`: deque(maxlen=200) - transcript queue
- `speech_frames`: deque(maxlen=1000) - VAD frames

**FIFO Voice Sample Limit**: Max 16 embeddings per speaker (automatic eviction).

**Temporary File Cleanup**:
```python
@contextlib.contextmanager
def temporary_wav_file(audio, sample_rate):
    temp_path = None
    try:
        temp_path = create_temp_wav()
        yield temp_path
    finally:
        os.unlink(temp_path)
```

## Key Features

### Lecture Context Integration

Optional domain knowledge injection for improved AI accuracy.

**Storage**: `text/context.txt` in session folder
**Usage**: Appended to all AI system prompts:
- Ollama boundary detection
- Claude summarization
- Claude question hint

**Prompt Pattern**:
```
Lecture Background (for domain context):
{lecture_context}

Note: This background provides domain knowledge and structure.
Prioritize what was actually said in the transcript over the background outline.
```

### Speaker Verification

**Voice Sample Collection**:
- 20-second recording with auto-stop
- Circular buffer accumulation
- Add from live recording or historical audio index

**Preprocessing**:
- Internal VAD (aggressiveness=3)
- Peak normalization (-0.5 dBFS)
- Minimum 500ms speech required

**Verification**:
- Top-3 similarity averaging (if >= 3 samples)
- Threshold: 0.70
- Output: "Major_Speaker" or "Other_Speaker"

**Storage**:
- Format: `.npy` files (N x 512 float32)
- Size: ~2KB per sample
- Limit: 16 samples per speaker (FIFO)
- Alias mapping: `alias.json`

### Question Hint System

Emergency assistant for distracted students.

**Dual-Trigger Mechanism**:
1. Priority: ASR completion → immediate generation
2. Fallback: 1s timeout → forced generation

**Context**: lecture_context + all summaries + all queued sentences
**Output**: Question identification + answer, or "No clear question detected"
**Caching**: Disabled (prioritizes response speed)

## Concurrency Control

**Global State Protection**:
- `session.orphaned_session_lock`: asyncio.Lock (protects global orphaned session state)
  - Used in: handle_disconnect_cleanup(), handle_resume_session(), orphaned_session_cleanup_worker()
- `server.summarization_lock`: asyncio.Lock (ensures single summary generation at a time)
  - Used in: summarization_worker() to prevent concurrent summary requests

**Single Client Enforcement** (server.py):
- New connection kicks old connection (close code 1000)
- `current_websocket` and `current_client_session` globals track active connection
- Implemented in: handle_websocket_connect()

## Error Handling

### Exception Handling

**ASR Processing** (session.py: _transcribe_sentence_sync()):
- Try-catch with error response dict
- Speaker verification skipped on ASR failure
- Returns error status with traceback info

**Summarization Worker** (server.py: summarization_worker()):
- Try-catch with logging
- Continues running on exception (no crash)
- Prevents worker death from transient errors

**Claude API** (ai_service.py):
- 3 retry attempts with exponential backoff (3 * 2^attempt seconds)
- Handles RateLimitError, APITimeoutError, APIError
- Returns fallback strings on complete failure

**WebSocket** (server.py: websocket_endpoint()):
- WebSocketDisconnect → triggers handle_disconnect_cleanup()
- JSONDecodeError, ValueError → sends error response
- All exceptions → ensures cleanup via finally block

### Noise Filtering

```python
visible_chars = len(''.join(text.split()))
if duration > 0 and visible_chars < (duration / NOISE_THRESHOLD):
    # Discard (NOISE_THRESHOLD = 0.5 chars/second)
    return None
```

### Logging

**Format**: Structured JSON (config.py)
```python
def log_warning(event: str, **kwargs) -> None:
    logger.warning(f"{event} | {json.dumps(kwargs, ensure_ascii=False)}")
```

**Helper Functions**:
- `log_info(event, **kwargs)` → None
- `log_warning(event, **kwargs)` → None
- `log_error(event, **kwargs)` → None

**Levels**: WARNING and ERROR enabled (INFO and DEBUG commented out)

**Logger**: `logging.getLogger("ServerNG")` exported from config.py

## Frontend Architecture

### State Management Pattern

**Hybrid useState + useRef**:
```javascript
const [recording, setRecording] = useState(false);
const recordingRef = useRef(false);

const startRecording = () => {
    setRecording(true);           // Triggers re-render
    recordingRef.current = true;  // For callbacks
};

processor.onaudioprocess = (e) => {
    if (recordingRef.current) {  // Uses latest value
        // Process audio
    }
};
```

Refs avoid closure traps in audio processing callbacks.

### Audio Processing

**Resampling** (linear interpolation):
```javascript
const ratio = sourceSampleRate / 16000;
const resampledLength = Math.floor(data.length / ratio);
for (let i = 0; i < resampledLength; i++) {
    const srcIndex = i * ratio;
    const index = Math.floor(srcIndex);
    const fraction = srcIndex - index;
    resampled[i] = data[index] * (1 - fraction) + data[index + 1] * fraction;
}
```

**Transmission**: 3840 samples (240ms) per WebSocket message

## Performance Metrics

**Tracked Metrics** (saved to `perf.txt`):
- Sentence count, duration, character count
- Relaxed VAD trigger statistics
- ASR/speaker/boundary processing times (avg, max)
- Maximum queue length
- Summary remaining counts
- Question hint wait times

**Output Format**:
```
Session Performance Statistics
==============================
Sentence count: 127
Average sentence duration (s): 3.542
ASR time stats: avg=0.234s, max=0.567s
Maximum sentences in queue: 79
```

## Type Safety and Architecture Patterns

### Comprehensive Type Hints

All modules use `from __future__ import annotations` for forward reference support.

**Type Coverage**:
- ✅ All function signatures have return type annotations
- ✅ All class attributes have type annotations
- ✅ All function parameters have type annotations
- ✅ Generic types used appropriately (List[Dict[str, Any]], Optional[str], etc.)

**Examples**:
```python
# session.py
async def process_audio_chunk(self, audio_samples: np.ndarray, language: str = "auto") -> Optional[Dict[str, Any]]:
    ...

# server.py
async def handle_begin_session(session: ClientSession, speaker: Optional[str], summary: bool, context: Optional[str] = None) -> Dict[str, Any]:
    ...

# utils.py
def temporary_wav_file(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Generator[str, None, None]:
    ...
```

### Dependency Management Patterns

**1. TYPE_CHECKING Guard** (ai_service.py):
```python
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from session import ClientSession  # Import only for type checkers
```
- Used for type hints without runtime circular dependency
- Static type checkers evaluate the block, runtime does not

**2. Runtime Import** (utils.py):
```python
def load_speaker_embeddings(speaker_id: str, session) -> bool:
    # Import at runtime to avoid circular dependency
    from asr import speaker_verifier
    ...
```
- Used when runtime access is needed but creates circular dependency
- Well-documented with comments explaining rationale

**3. Dependency Injection via Callbacks** (session.py + server.py):
```python
# session.py - define registry
class CallbackRegistry:
    hint_generator: Optional[Callable[[ClientSession, WebSocket], Awaitable[None]]]
    session_ender: Optional[Callable[[ClientSession], Awaitable[Dict[str, Any]]]]

callback_registry = CallbackRegistry()

# server.py - register at startup
callback_registry.set_hint_generator(generate_and_send_hint)
callback_registry.set_session_ender(handle_end_session)

# session.py - invoke via callback
if self.need_hint and callback_registry.hint_generator:
    asyncio.create_task(callback_registry.hint_generator(self, self.websocket))
```
- Eliminates circular imports completely
- Enables independent module testing
- Type-safe with proper callable signatures

### Module Dependency Graph

```
         ┌──────────┐
         │ config.py│ (Base layer - no dependencies)
         └─────┬────┘
               │
        ┌──────┴──────┬──────────────┐
        ▼             ▼              ▼
    ┌───────┐    ┌─────────┐   ┌──────────┐
    │asr.py │    │utils.py │   │ai_service│
    │       │◄───┤(runtime)│   │.py       │
    └───┬───┘    └────┬────┘   └────┬─────┘
        │             │              │
        └──────┬──────┴──────┬───────┘
               ▼             ▼
          ┌────────────────────┐
          │   session.py       │
          │ (callback_registry)│
          └─────────┬──────────┘
                    │ imports callback_registry
                    ▼
             ┌─────────────┐
             │  server.py  │
             │(registers   │
             │ callbacks)  │
             └─────────────┘
```

**Key Principles**:
- Unidirectional dependency flow (top to bottom)
- Base layer (config) has zero dependencies
- Server layer depends on all others
- Callback registry breaks potential cycles

### Architecture Improvements from Modularization

**Before** (Single file, 3675 lines):
- ❌ All components in one file
- ❌ Difficult to test individual components
- ❌ Unclear dependency relationships
- ❌ Hard to navigate and maintain
- ❌ Runtime circular import hacks

**After** (6 modules, 2768 lines):
- ✅ Clear separation of concerns
- ✅ Each module has single responsibility
- ✅ Explicit dependency graph
- ✅ Type-safe interfaces
- ✅ No circular imports
- ✅ Independently testable
- ✅ Better code organization

**Module Responsibilities**:
- `config.py`: Configuration, logging, prompts (186 lines)
- `asr.py`: Audio processing, VAD, speaker verification (575 lines)
- `utils.py`: File operations, speaker management (160 lines)
- `ai_service.py`: LLM API integration (323 lines)
- `session.py`: Session state management (429 lines)
- `server.py`: WebSocket handlers, FastAPI app (1095 lines)
