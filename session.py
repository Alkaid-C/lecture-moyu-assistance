"""Session management and performance tracking for lecture caption sessions.

This module manages client session state for real-time lecture captioning, including:
- Audio buffering and VAD processing pipeline
- Speaker verification and voiceprint management
- ASR sentence queue and summary generation state
- Performance metrics collection and reporting
- Orphaned session recovery (handles disconnection/reconnection)

The module uses a callback registry pattern to break circular dependencies with
the server module, allowing session logic to remain independent of server implementation.

Key Components:
    - CallbackRegistry: Dependency injection for server callbacks
    - PerformanceMetrics: Statistical tracking (ASR time, queue size, VAD stats)
    - ClientSession: Main session state manager
    - Orphaned session management: 1-hour timeout for reconnection support

Example:
    >>> from session import ClientSession, callback_registry
    >>> # Server registers callbacks at startup
    >>> callback_registry.set_hint_generator(generate_hint_function)
    >>> # Create session for new WebSocket connection
    >>> session = ClientSession(websocket)
    >>> # Process audio stream
    >>> result = await session.process_audio_chunk(audio_data, language="zh")
"""

from __future__ import annotations

import os
import time
import asyncio
from typing import Optional, Dict, Any, List, Callable, Awaitable
from datetime import datetime
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import soundfile as sf
from fastapi import WebSocket

from config import (
    PATH_CFG, PRIVACY_CFG, AUDIO_CFG, SAMPLE_RATE, NOISE_THRESHOLD,
    ORPHAN_TIMEOUT_SECONDS, log_info, log_warning, log_error
)
from asr import VADProcessor, transcribe_audio
import asr
from utils import temporary_wav_file


# ================== Callback Registry (breaks circular import) ==================

class CallbackRegistry:
    """Dependency injection registry to break circular imports between session and server.

    Allows the session module to invoke server functions without directly importing
    the server module. The server registers its callback functions at startup, and
    the session module invokes them when needed.

    This pattern prevents circular dependency: server imports session, but session
    doesn't import server. Instead, server registers callbacks here.

    Attributes:
        hint_generator: Callback for generating question hints when needed.
        session_ender: Callback for ending a session and saving files.

    Example:
        >>> # In server.py startup
        >>> from session import callback_registry
        >>> callback_registry.set_hint_generator(generate_and_send_hint)
        >>> callback_registry.set_session_ender(handle_end_session)
        >>>
        >>> # In session.py during processing
        >>> if self.need_hint and callback_registry.hint_generator:
        ...     await callback_registry.hint_generator(self, self.websocket)
    """

    def __init__(self) -> None:
        self.hint_generator: Optional[Callable[[ClientSession, WebSocket], Awaitable[None]]] = None
        self.session_ender: Optional[Callable[[ClientSession], Awaitable[Dict[str, Any]]]] = None

    def set_hint_generator(self, fn: Callable[[ClientSession, WebSocket], Awaitable[None]]) -> None:
        """Register callback for generating question hints.

        Args:
            fn: Async function that takes (session, websocket) and sends a hint.
        """
        self.hint_generator = fn

    def set_session_ender(self, fn: Callable[[ClientSession], Awaitable[Dict[str, Any]]]) -> None:
        """Register callback for ending sessions.

        Args:
            fn: Async function that takes a session and returns end-of-session data.
        """
        self.session_ender = fn


callback_registry = CallbackRegistry()


# ================== 性能统计 ==================

@dataclass
class PerformanceMetrics:
    """Performance statistics collector for session monitoring and analysis.

    Tracks comprehensive performance metrics including VAD statistics, processing times,
    and queue behavior. Used for system optimization and performance debugging.

    Attributes:
        sentence_count: Total number of sentences processed by VAD.
        total_sentence_duration: Cumulative duration (seconds) of all sentences.
        total_sentence_chars: Total character count across all sentences.
        relaxed_trigger_count: Number of sentences segmented using Stage 2 (relaxed VAD).
        relaxed_total_duration: Cumulative duration of relaxed-trigger sentences.
        relaxed_total_chars: Character count of relaxed-trigger sentences.
        asr_times: List of ASR inference times (seconds) for each sentence.
        speaker_times: List of speaker verification times (seconds).
        boundary_times: List of topic boundary detection times (seconds).
        max_queue_length: Maximum sentence queue size reached during session.
        summary_remaining_counts: Queue sizes remaining after each summary generation.
        hint_wait_times: Wait times (seconds) for question hint generation.

    Example:
        >>> metrics = PerformanceMetrics()
        >>> metrics.record_sentence(duration=2.5, char_length=45, relaxed=False)
        >>> metrics.record_asr_time(0.234)
        >>> print(metrics.to_pref_text())  # Generate report
    """

    sentence_count: int = 0
    total_sentence_duration: float = 0.0
    total_sentence_chars: int = 0
    relaxed_trigger_count: int = 0
    relaxed_total_duration: float = 0.0
    relaxed_total_chars: int = 0
    asr_times: List[float] = field(default_factory=list)
    speaker_times: List[float] = field(default_factory=list)
    boundary_times: List[float] = field(default_factory=list)
    max_queue_length: int = 0
    summary_remaining_counts: List[int] = field(default_factory=list)
    hint_wait_times: List[float] = field(default_factory=list)

    def record_sentence(self, duration: float, char_length: int, relaxed: bool) -> None:
        self.sentence_count += 1
        self.total_sentence_duration += duration
        self.total_sentence_chars += char_length
        if relaxed:
            self.relaxed_trigger_count += 1
            self.relaxed_total_duration += duration
            self.relaxed_total_chars += char_length

    def record_queue_length(self, current_len: int) -> None:
        if current_len > self.max_queue_length:
            self.max_queue_length = current_len

    def record_summary_remaining(self, remaining: int) -> None:
        self.summary_remaining_counts.append(remaining)

    def record_asr_time(self, elapsed: Optional[float]) -> None:
        if elapsed is not None:
            self.asr_times.append(elapsed)

    def record_speaker_time(self, elapsed: Optional[float]) -> None:
        if elapsed is not None:
            self.speaker_times.append(elapsed)

    def record_boundary_time(self, elapsed: Optional[float]) -> None:
        if elapsed is not None:
            self.boundary_times.append(elapsed)

    def record_hint_wait(self, elapsed: Optional[float]) -> None:
        if elapsed is not None:
            self.hint_wait_times.append(elapsed)

    @staticmethod
    def _safe_average(total: float, count: int) -> float:
        return total / count if count else 0.0

    @staticmethod
    def _format_time_stats(values: List[float]) -> str:
        if not values:
            return "N/A"
        avg = sum(values) / len(values)
        max_val = max(values)
        return f"avg={avg:.3f}s, max={max_val:.3f}s"

    def _format_remaining_queue(self) -> str:
        if not self.summary_remaining_counts:
            return "N/A"
        avg = sum(self.summary_remaining_counts) / len(self.summary_remaining_counts)
        max_val = max(self.summary_remaining_counts)
        return f"avg={avg:.2f}, max={max_val}"

    def to_pref_text(self) -> str:
        avg_duration = self._safe_average(self.total_sentence_duration, self.sentence_count)
        avg_chars = self._safe_average(float(self.total_sentence_chars), self.sentence_count)
        avg_relaxed_duration = self._safe_average(self.relaxed_total_duration, self.relaxed_trigger_count)
        avg_relaxed_chars = self._safe_average(float(self.relaxed_total_chars), self.relaxed_trigger_count)

        lines = [
            "Session Performance Statistics",
            "==============================",
            f"Sentence count: {self.sentence_count}",
            f"Average sentence duration (s): {'{:.3f}'.format(avg_duration) if self.sentence_count else 'N/A'}",
            f"Average sentence length (chars): {'{:.1f}'.format(avg_chars) if self.sentence_count else 'N/A'}",
            f"Relaxed VAD trigger count: {self.relaxed_trigger_count}",
            f"Average relaxed sentence duration (s): {'{:.3f}'.format(avg_relaxed_duration) if self.relaxed_trigger_count else 'N/A'}",
            f"Average relaxed sentence length (chars): {'{:.1f}'.format(avg_relaxed_chars) if self.relaxed_trigger_count else 'N/A'}",
            f"ASR time stats: {self._format_time_stats(self.asr_times)}",
            f"Speaker verification time stats: {self._format_time_stats(self.speaker_times)}",
            f"Ollama boundary detection time stats: {self._format_time_stats(self.boundary_times)}",
            f"Maximum sentences in queue: {self.max_queue_length}",
            f"Remaining queue after summaries: {self._format_remaining_queue()}",
            "Question hint wait times (seconds):"
        ]

        if not self.hint_wait_times:
            lines.append("  None")
        else:
            for idx, wait in enumerate(self.hint_wait_times, start=1):
                lines.append(f"  Hint #{idx}: {wait:.3f}")

        return "\n".join(lines) + "\n"



# ================== ClientSession ==================
class ClientSession:
    """Client session state manager for real-time lecture captioning.

    Manages the complete lifecycle of a client session including audio buffering,
    VAD processing, ASR transcription, speaker verification, and summary generation.
    Each WebSocket connection has one ClientSession instance.

    The session coordinates the audio processing pipeline:
    1. Buffer incoming audio chunks (240ms each)
    2. Extract VAD frames (30ms) and detect sentence boundaries
    3. Transcribe complete sentences via ASR
    4. Verify speaker identity against voiceprint
    5. Queue sentences for summarization
    6. Track performance metrics

    Attributes:
        websocket: WebSocket connection to the client.
        vad_processor: VAD processor instance for sentence segmentation.
        audio_buffer: Circular buffer for incoming audio samples.
        session_id: Unique identifier for this session.
        session_folder: Filesystem path for session artifacts.
        session_start_time: ISO timestamp of session creation.
        summary_enabled: Whether AI summarization is active.
        speaker_id: Enrolled speaker ID for verification.
        voiceprint_embeddings: List of speaker embedding tensors.
        asr_deque: Sentence queue (maxlen=200) for summarization.
        summary_list: Generated paragraph summaries.
        need_hint: Flag indicating student needs a question hint.
        lecture_context: Optional lecture title/topic for AI context.
        language: Language code for ASR and AI prompts.
        performance: Performance metrics collector.

    Example:
        >>> session = ClientSession(websocket)
        >>> session.session_id = "20250101_120000_abc"
        >>> session.summary_enabled = True
        >>> # Process audio stream
        >>> async for audio_chunk in websocket:
        ...     result = await session.process_audio_chunk(audio_chunk, language="zh")
        ...     if result:
        ...         await websocket.send_json(result)
    """

    def __init__(self, websocket: WebSocket) -> None:
        self.websocket: WebSocket = websocket
        self.vad_processor: VADProcessor = VADProcessor()
        self.audio_buffer: deque = deque(maxlen=AUDIO_CFG.max_buffer_size)

        self.session_id: Optional[str] = None
        self.session_folder: Optional[str] = None
        self.session_start_time: Optional[str] = None
        self.summary_enabled: bool = False

        self.frame_count: int = 0
        self.is_speaking: bool = False

        self.speaker_id: Optional[str] = None
        self.voiceprint_embeddings: List[Any] = []

        self.asr_deque: deque = deque(maxlen=200)
        self.summary_list: List[Dict[str, Any]] = []
        self.asr_index_counter: int = 0
        self.last_sent_summary_index: int = -1
        self.last_checked_queue_length: int = 0  # 记录上次检查边界时的队列长度,防止重复调用

        self.need_hint: bool = False
        self.hint_request_time: Optional[float] = None

        self.lecture_context: Optional[str] = None
        self.language: str = "auto"  # Store language for prompt selection

        self.performance: PerformanceMetrics = PerformanceMetrics()

        log_info("session_created")

    async def process_audio_chunk(self, audio_samples: np.ndarray, language: str = "auto") -> Optional[Dict[str, Any]]:
        """Process incoming audio chunk through the VAD pipeline.

        Main entry point for audio processing. Buffers audio samples, extracts VAD frames,
        and transcribes complete sentences when detected. Automatically triggers question
        hint generation if needed.

        Args:
            audio_samples: Audio chunk as int16 NumPy array (typically 3840 samples = 240ms @16kHz).
            language: Language code for ASR ("auto", "zh", "en", "ja", etc.).

        Returns:
            Optional[Dict[str, Any]]: Transcription result if a sentence was completed, None otherwise.
                Result dict contains:
                - "type": "transcription"
                - "status": "success" or "error"
                - "text": Transcribed text
                - "speaker": "Major_Speaker" or "Other_Speaker"
                - "confidence": Speaker verification confidence (0.0-1.0)
                - "timestamp": Unix timestamp
                - "duration": Sentence duration (seconds)
                - "asr_time": ASR inference time (seconds)
                - "speaker_time": Speaker verification time (seconds)
                - "index": Sentence index in session

        Note:
            Automatically triggers hint generation callback if need_hint flag is set.
        """
        # Store language for prompt selection
        self.language = language

        if not hasattr(self, '_chunk_count'):
            self._chunk_count = 0

        self._chunk_count += 1

        if self._chunk_count % 50 == 0:
            log_info("audio_chunks_received", count=self._chunk_count,
                    buffer_size=len(self.audio_buffer))

        self.audio_buffer.extend(audio_samples)
        
        while len(self.audio_buffer) >= 480:
            frame = np.array([self.audio_buffer.popleft() for _ in range(480)], dtype=np.int16)
            sentence_output = self.vad_processor.process_frame(frame)

            if sentence_output is not None:
                sentence_audio, vad_meta = sentence_output
                log_info("complete_sentence_detected", duration_sec=len(sentence_audio)/SAMPLE_RATE)
                result = await self.transcribe_sentence(sentence_audio, language, vad_meta)

                if self.need_hint and callback_registry.hint_generator:
                    self.need_hint = False
                    asyncio.create_task(callback_registry.hint_generator(self, self.websocket))

                return result
        
        return None

    async def transcribe_sentence(self, audio: np.ndarray, language: str = "auto", vad_meta: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Transcribe a complete sentence using ASR (async wrapper for thread pool execution).

        Offloads heavy ASR and speaker verification processing to a thread pool to avoid
        blocking the event loop. Automatically saves audio and transcript to session folder
        if configured.

        Args:
            audio: Sentence audio as int16 NumPy array.
            language: Language code for ASR.
            vad_meta: Optional VAD metadata dict containing:
                - 'relaxed' (bool): Whether Stage 2 VAD was used
                - 'duration' (float): VAD-measured sentence duration

        Returns:
            Optional[Dict[str, Any]]: Transcription result (see process_audio_chunk docs),
                or None if filtered as noise.

        Note:
            Uses asyncio.to_thread to run _transcribe_sentence_sync in thread pool,
            preventing CPU-intensive ASR from blocking WebSocket event loop.
        """
        timestamp = time.time()
        audio_float32 = audio.astype(np.float32) / 32768.0
        duration = len(audio_float32) / SAMPLE_RATE

        audio_index = self.asr_index_counter
        self.asr_index_counter += 1

        audio_path = None
        if self.session_folder and PRIVACY_CFG.store_audio_files:
            audio_path = os.path.join(self.session_folder, "audio", f"{audio_index}.wav")

        result = await asyncio.to_thread(
            self._transcribe_sentence_sync,
            audio_float32,
            audio_path,
            audio_index,
            language,
            timestamp,
            duration
        )

        if result is None:
            return None

        self.performance.record_asr_time(result.get('asr_time'))
        self.performance.record_speaker_time(result.get('speaker_time'))

        if result.get('status') == 'success':
            text = result.get('text', '') or ''
            char_length = len(text)
            relaxed = bool(vad_meta.get('relaxed')) if vad_meta else False
            sentence_duration = vad_meta.get('duration') if vad_meta and 'duration' in vad_meta else duration
            self.performance.record_sentence(sentence_duration, char_length, relaxed)

        if self.summary_enabled and result.get('status') == 'success' and result.get('text'):
            asr_item = {
                "text": result['text'],
                "speaker": result['speaker'],
                "timestamp": timestamp,
                "index": audio_index
            }
            self.asr_deque.append(asr_item)
            self.performance.record_queue_length(len(self.asr_deque))

        return result
    
    def _transcribe_sentence_sync(
        self,
        audio_float32: np.ndarray,
        audio_path: Optional[str],
        audio_index: int,
        language: str,
        timestamp: float,
        duration: float
    ) -> Optional[Dict[str, Any]]:
        """Synchronous transcription worker (runs in thread pool).

        Performs CPU-intensive ASR inference and speaker verification. Saves audio and
        appends transcript to session files. Filters out noise based on duration/char ratio.

        Args:
            audio_float32: Audio as float32 array (-1.0 to 1.0 range).
            audio_path: Path to save audio WAV file, or None to use temp file.
            audio_index: Sentence index for this transcription.
            language: Language code for ASR.
            timestamp: Unix timestamp when sentence was detected.
            duration: Sentence duration in seconds.

        Returns:
            Optional[Dict[str, Any]]: Transcription result, or None if filtered as noise.

        Note:
            This method is called via asyncio.to_thread() from transcribe_sentence().
            It's CPU-bound and must not await anything (pure synchronous code).
        """
        try:
            if audio_path:
                sf.write(audio_path, audio_float32, SAMPLE_RATE)
                asr_result = transcribe_audio(audio_path, language)
            else:
                with temporary_wav_file(audio_float32) as temp_path:
                    asr_result = transcribe_audio(temp_path, language)
            
            if 'error' in asr_result or not asr_result.get('text'):
                log_warning("asr_failed",
                           error=asr_result.get('error', 'No text returned'),
                           audio_index=audio_index)
                return {
                    "type": "transcription",
                    "status": "error",
                    "error": asr_result.get('error', 'ASR failed'),
                    "timestamp": timestamp,
                    "index": audio_index
                }
            
            text = asr_result['text']
            visible_chars = len(''.join(text.split()))

            if duration > 0 and visible_chars < (duration / NOISE_THRESHOLD):
                log_info(
                    "transcription_filtered_as_noise",
                    audio_index=audio_index,
                    duration=duration,
                    char_count=visible_chars,
                    required_chars=duration / NOISE_THRESHOLD,
                    noise_threshold=NOISE_THRESHOLD,
                )
                return None

            speaker_time = None
            speaker_start = time.time()
            speaker, confidence = asr.speaker_verifier.verify_speaker(
                audio_float32,
                self.voiceprint_embeddings
            )
            speaker_time = time.time() - speaker_start

            if self.session_folder and text and PRIVACY_CFG.store_transcription:
                transcript_path = os.path.join(self.session_folder, "text", "transcript.txt")
                try:
                    with open(transcript_path, 'a', encoding='utf-8') as f:
                        speaker_tag = "[Major]" if speaker == "Major_Speaker" else "[Other]"
                        timestamp_str = datetime.fromtimestamp(timestamp).strftime("%H:%M:%S")
                        f.write(f"[{timestamp_str}] {speaker_tag} {text}\n")
                except Exception as e:
                    log_error("transcript_append_failed", error=str(e))

            log_info("transcription_complete",
                    text_preview=text[:50],
                    speaker=speaker,
                    confidence=confidence,
                    duration=duration)

            return {
                "type": "transcription",
                "status": "success",
                "text": text,
                "speaker": speaker,
                "confidence": confidence,
                "timestamp": timestamp,
                "duration": duration,
                "asr_time": asr_result['asr_time'],
                "speaker_time": speaker_time,
                "index": audio_index
            }

        except Exception as e:
            log_error("asr_processing_failed", error=str(e), audio_index=audio_index)
            return {
                "type": "transcription",
                "status": "error",
                "error": str(e),
                "timestamp": timestamp,
                "speaker_time": locals().get('speaker_time'),
                "index": audio_index
            }



# ================== Orphaned Session Management ==================

orphaned_session: Optional[ClientSession] = None
last_disconnect_time: Optional[float] = None
orphaned_session_lock = asyncio.Lock()

def save_session_files(session: ClientSession) -> None:
    """Save session artifacts to disk (transcript, summaries, performance metrics).

    Writes three files to the session's text/ directory:
    - transcript.txt: Timestamped sentence-by-sentence transcript
    - summary.txt: Generated paragraph summaries
    - pref.txt: Performance statistics report

    Args:
        session: ClientSession instance to save.

    Note:
        Logs warnings if session_folder is not configured. Errors during file
        writing are logged but don't raise exceptions for graceful degradation.
    """
    if not session.session_folder:
        log_warning("no_active_session")
        return
    
    text_folder = os.path.join(session.session_folder, "text")
    os.makedirs(text_folder, exist_ok=True)
    
    summary_path = os.path.join(text_folder, "summary.txt")
    try:
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f"会话开始时间: {session.session_start_time}\n")
            f.write(f"会话结束时间: {datetime.now().isoformat()}\n")
            f.write(f"总段落数: {len(session.summary_list)}\n")
            f.write("=" * 60 + "\n\n")
            
            for item in session.summary_list:
                f.write(f"段落 {item['index'] + 1} ({item['sentence_count']}条句子):\n")
                f.write(f"{item['summary']}\n\n")
                f.write("-" * 60 + "\n\n")
        
        log_info("summary_file_saved", path=summary_path)
    except Exception as e:
        log_error("save_summary_failed", error=str(e))
    
    transcript_path = os.path.join(text_folder, "transcript.txt")
    try:
        if os.path.exists(transcript_path):
            with open(transcript_path, 'a', encoding='utf-8') as f:
                f.write("\n" + "=" * 60 + "\n")
                f.write(f"会话结束时间: {datetime.now().isoformat()}\n")
                f.write(f"总句子数: {session.asr_index_counter}\n")
        log_info("transcript_file_updated", path=transcript_path)
    except Exception as e:
        log_error("update_transcript_failed", error=str(e))

    pref_path = os.path.join(text_folder, "pref.txt")
    try:
        performance_text = ""
        if hasattr(session, "performance") and session.performance:
            performance_text = session.performance.to_pref_text()
        else:
            performance_text = "No performance data available.\n"

        with open(pref_path, 'w', encoding='utf-8') as f:
            f.write(performance_text)

        log_info("pref_file_saved", path=pref_path)
    except Exception as e:
        log_error("save_pref_failed", error=str(e))



# ================== 会话清理后台任务 ==================
async def orphaned_session_cleanup_worker() -> None:
    """Background task to clean up orphaned sessions after timeout.

    Monitors the global orphaned_session for timeout (1 hour by default). If a client
    disconnects and doesn't reconnect within the timeout period, this worker automatically
    ends the session and saves all artifacts.

    The worker runs indefinitely, checking every 60 seconds for expired orphaned sessions.
    Uses orphaned_session_lock to prevent race conditions during session transfer.

    Note:
        Should be launched as a background task during server startup:
        >>> asyncio.create_task(orphaned_session_cleanup_worker())

    Timeout Behavior:
        - Client disconnects → session becomes orphaned (stored in global variable)
        - Client reconnects within timeout → session restored, continues normally
        - Timeout expires → session_ender callback invoked, files saved, session destroyed
    """
    global orphaned_session, last_disconnect_time

    log_info("cleanup_worker_started")

    while True:
        await asyncio.sleep(60)

        session_to_cleanup: Optional[ClientSession] = None
        cleanup_meta: Dict[str, Any] = {}

        async with orphaned_session_lock:
            if orphaned_session and last_disconnect_time:
                elapsed = time.time() - last_disconnect_time
                if elapsed > ORPHAN_TIMEOUT_SECONDS:
                    cleanup_meta = {
                        "session_id": orphaned_session.session_id,
                        "elapsed_seconds": elapsed,
                        "transcript_count": orphaned_session.asr_index_counter,
                        "summary_count": len(orphaned_session.summary_list),
                    }
                    log_warning("orphaned_session_timeout", **cleanup_meta)

                    session_to_cleanup = orphaned_session
                    orphaned_session = None
                    last_disconnect_time = None

        if session_to_cleanup:
            if callback_registry.session_ender:
                try:
                    await callback_registry.session_ender(session_to_cleanup)
                except Exception as e:
                    log_error(
                        "orphaned_session_end_failed",
                        error=str(e),
                        session_id=cleanup_meta.get("session_id")
                    )
            else:
                log_warning("session_ender_callback_missing", **cleanup_meta)

            log_info("orphaned_session_cleaned_up", **cleanup_meta)
