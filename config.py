"""Configuration module for Live Caption ASR Server.

This module provides centralized configuration management for the lecture caption system,
including server settings, ASR model configuration, AI service endpoints, and logging utilities.
All configuration classes use dataclasses for type safety and default value management.

The module exports global configuration instances (SERVER_CFG, ASR_CFG, etc.) that can be
imported and used throughout the application. It also provides structured logging utilities
and multi-language prompt template management.

Key Components:
    - Configuration classes for server, ASR, speaker verification, AI services, paths, audio, VAD
    - Structured JSON logging functions (log_info, log_warning, log_error)
    - Multi-language prompt loading and language code mapping
    - Global configuration instances for application-wide use

Example:
    >>> from config import ASR_CFG, SPEAKER_CFG, log_info
    >>> print(ASR_CFG.device)
    'cuda:0'
    >>> log_info("server_started", host=SERVER_CFG.host, port=SERVER_CFG.port)
"""

import os
import json
import logging
from dataclasses import dataclass, field
from typing import List, Optional


# ================== 配置类 ==================

@dataclass
class ServerConfig:
    """Server network configuration.

    Defines the host address and port for the FastAPI server. The server handles
    WebSocket connections for real-time audio streaming and HTTP endpoints for
    session management and speaker voiceprint operations.

    Attributes:
        host: IP address to bind the server to. "0.0.0.0" allows connections from
            any network interface (default: "0.0.0.0").
        port: TCP port number for the server (default: 19100).
    """
    host: str = "0.0.0.0"
    port: int = 19100


@dataclass
class ASRConfig:
    """Automatic Speech Recognition (ASR) model configuration.

    Configures the FunASR SenseVoiceSmall model for real-time speech transcription.
    The model supports multi-language recognition including Chinese, English, Japanese,
    Korean, and Cantonese.

    Attributes:
        model: Path to the ASR model directory. Can be a local path or HuggingFace
            model identifier. Local path recommended for production to avoid download
            latency (default: "/data/pcdata/transcription/models/SenseVoiceSmall").
        device: PyTorch device for inference. Use "cuda:0" for GPU acceleration or
            "cpu" for CPU-only inference (default: "cuda:0").
        cache_dir: Optional cache directory for FunASR model downloads. If None,
            uses the default ~/.cache/modelscope/ directory (default: None).
    """
    # Use local path for ASR model (stored in centralized location)
    model: str = "/data/pcdata/transcription/models/SenseVoiceSmall"
    device: str = "cuda:0"
    # Optional: Specify cache directory for FunASR models
    # If None, uses default ~/.cache/modelscope/
    cache_dir: Optional[str] = None


@dataclass
class SpeakerConfig:
    """Speaker verification and identification configuration.

    Configures the speaker embedding model for voice biometric verification. Uses
    the pyannote.audio wespeaker ResNet34 model trained on VoxCeleb to extract
    512-dimensional speaker embeddings for identity verification.

    Attributes:
        model: HuggingFace model identifier for the speaker embedding model
            (default: "pyannote/wespeaker-voxceleb-resnet34-LM").
        device: PyTorch device for inference. Use "cuda:0" for GPU acceleration
            (default: "cuda:0").
        threshold: Cosine similarity threshold for speaker verification. Higher values
            require stronger match (more strict). Range: 0.0-1.0, recommended: 0.65-0.75
            (default: 0.70).
        max_voiceprint_samples: Maximum number of audio samples to store per speaker's
            voiceprint. Older samples are discarded when limit is reached
            (default: 16).
    """
    model: str = "pyannote/wespeaker-voxceleb-resnet34-LM"
    device: str = "cuda:0"
    threshold: float = 0.70
    max_voiceprint_samples: int = 16


@dataclass
class AIConfig:
    """AI service configuration for topic segmentation and summarization.

    Configures two AI services: Ollama (for real-time topic boundary detection) and
    Claude (for high-quality lecture summarization). The system uses Ollama's local
    inference for low-latency boundary detection and Claude API for final summaries.

    Attributes:
        ollama_host: Base URL for the Ollama API server (default: "http://localhost:19000").
        ollama_model: Ollama model identifier for topic boundary detection. Requires
            strong reasoning capabilities (default: "gpt-oss:20b").
        ollama_timeout: Timeout in seconds for Ollama API requests (default: 30).
        summary_check_interval: Interval in seconds between topic boundary checks
            (default: 5).
        summary_force_threshold: Maximum number of sentences before forcing a summary
            generation, even without detected topic boundary (default: 80).
        summary_min_length: Minimum number of sentences required before attempting
            topic boundary detection (default: 20).
        anthropic_api_key: API key for Claude API. Loaded from ANTHROPIC_API_KEY
            environment variable by default (default: from env var).
        claude_model: Claude model identifier for summarization. Use Sonnet 4.5 for
            best quality (default: "claude-sonnet-4-5-20250929").
        max_tokens: Maximum tokens for Claude API responses (default: 1024).
    """
    ollama_host: str = "http://localhost:19000"
    ollama_model: str = "gpt-oss:20b"
    ollama_timeout: int = 30
    summary_check_interval: int = 5
    summary_force_threshold: int = 80
    summary_min_length: int = 20
    anthropic_api_key: str = field(
        default_factory=lambda: os.getenv("ANTHROPIC_API_KEY")
    )
    claude_model: str = "claude-sonnet-4-5-20250929"
    max_tokens: int = 1024


@dataclass
class PathConfig:
    """File system path configuration.

    Defines the base directory structure for the application's persistent data,
    including session transcripts, speaker voiceprints, and model cache. All paths
    are constructed relative to the base folder for easy relocation.

    Attributes:
        base_folder: Root directory for all application data
            (default: "/data/pcdata/transcription").
        model_cache_dir: Directory for cached AI models
            (default: "/data/pcdata/transcription/models").

    Properties:
        session_history_folder: Directory for saved session transcripts and summaries.
        voiceprints_folder: Directory for speaker voiceprint embeddings.
        alias_file: JSON file mapping speaker aliases to canonical speaker IDs.
    """
    base_folder: str = "/data/pcdata/transcription"
    model_cache_dir: str = "/data/pcdata/transcription/models"

    @property
    def session_history_folder(self) -> str:
        """Returns the path to the session history directory."""
        return f"{self.base_folder}/session_history"

    @property
    def voiceprints_folder(self) -> str:
        """Returns the path to the voiceprints directory."""
        return f"{self.base_folder}/voiceprints"

    @property
    def alias_file(self) -> str:
        """Returns the path to the speaker alias mapping file."""
        return f"{self.voiceprints_folder}/alias.json"


@dataclass
class PrivacyConfig:
    """Privacy and data retention configuration.

    Controls what data is persisted to disk during lecture sessions. This allows
    users to balance privacy concerns with the need for session records and review
    capabilities. Summaries and question hints are always stored regardless of
    these settings, as they contain abstracted information rather than verbatim content.

    Attributes:
        store_audio_files: Whether to save original audio recordings (.wav files)
            to the session_history/{session_id}/audio/ directory. When disabled,
            audio is processed in memory only and discarded after transcription.
            Disabling this prevents reconstruction of original speech but may
            hinder debugging and quality verification (default: False).
        store_transcription: Whether to save word-by-word transcription text
            to the session_history/{session_id}/text/transcript.txt file. When
            disabled, only AI-generated summaries and question hints are saved.
            Disabling this provides privacy while retaining high-level lecture
            content for review (default: True).

    Note:
        The following files are ALWAYS stored regardless of these settings:
        - context.txt: Lecture background/context provided by user
        - summary.txt: AI-generated paragraph summaries
        - Question hints: AI-generated hints for unexpected questions
        - perf.txt: Performance statistics (non-sensitive metadata)
    """
    store_audio_files: bool = False
    store_transcription: bool = True


@dataclass
class AudioConfig:
    """Audio processing configuration.

    Configures audio format parameters for the WebRTC audio stream. All audio is
    processed at 16kHz mono PCM format, which is optimal for speech recognition
    models and provides good quality with reasonable bandwidth requirements.

    Attributes:
        sample_rate: Audio sampling rate in Hz. Must be 16000 for compatibility with
            ASR models and WebRTC VAD (default: 16000).
        max_buffer_seconds: Maximum duration in seconds for the audio buffer before
            forced processing. Prevents unbounded memory growth (default: 60).

    Properties:
        max_buffer_size: Maximum buffer size in samples (sample_rate × max_buffer_seconds).
    """
    sample_rate: int = 16000
    max_buffer_seconds: int = 60

    @property
    def max_buffer_size(self) -> int:
        """Returns the maximum audio buffer size in samples."""
        return self.max_buffer_seconds * self.sample_rate


@dataclass
class VADConfig:
    """Voice Activity Detection (VAD) configuration.

    Configures the two-stage intelligent sentence segmentation algorithm that uses
    WebRTC VAD for voice detection and custom heuristics for natural sentence
    boundary detection. The algorithm balances low latency with accurate segmentation.

    Stage 1: Dynamic silence threshold based on sentence duration
    Stage 2: Weighted backoff to prefer later silence points for long sentences

    Attributes:
        aggressiveness: WebRTC VAD aggressiveness level (0-3). Higher values are more
            aggressive in filtering out non-speech. 2 is balanced (default: 2).
        frame_duration_ms: Duration of each VAD frame in milliseconds. Must be 10, 20,
            or 30 for WebRTC VAD compatibility (default: 30).
        silence_threshold_sec: Baseline silence duration in seconds required to trigger
            sentence boundary detection (default: 0.60).
        min_sentence_duration_sec: Minimum sentence duration in seconds. Prevents
            splitting on very brief pauses (default: 0.5).
        max_sentence_duration_sec: Maximum sentence duration before forcing a split,
            even without ideal silence (default: 24).
        padding_ms: Audio padding in milliseconds added before and after detected
            speech segments (default: 180).
        relax_min_silence_frames: Minimum number of consecutive silence frames required
            for relaxed splitting conditions (default: 1).
        force_split_at_sec: Duration threshold in seconds that triggers forced splitting
            logic to prevent excessively long sentences (default: 18).
        max_frames: Maximum number of frames to buffer before forcing processing
            (default: 1000).
        latency_factor: Scaling factor for Stage 1 dynamic silence threshold calculation.
            Lower values increase segmentation frequency (default: 0.2).
        weight_factor: Weight factor for Stage 2 backoff algorithm. Higher values
            prefer later silence points for more complete sentences (default: 0.25).

    Properties:
        frame_size: Number of audio samples per VAD frame (sample_rate × frame_duration_ms / 1000).
    """
    aggressiveness: int = 2
    frame_duration_ms: int = 30
    silence_threshold_sec: float = 0.60
    min_sentence_duration_sec: float = 0.5
    max_sentence_duration_sec: int = 24
    padding_ms: int = 180
    relax_min_silence_frames: int = 1
    force_split_at_sec: int = 18
    max_frames: int = 1000
    latency_factor: float = 0.2  # Stage 1 动态静音阈值的缩放因子
    weight_factor: float = 0.25  # Stage 2 回退切分时偏好靠后静音的权重

    @property
    def frame_size(self) -> int:
        """Returns the VAD frame size in samples."""
        return int(16000 * self.frame_duration_ms / 1000)


# ================== 全局配置实例 ==================

SERVER_CFG = ServerConfig()
ASR_CFG = ASRConfig()
SPEAKER_CFG = SpeakerConfig()
AI_CFG = AIConfig()
PATH_CFG = PathConfig()
PRIVACY_CFG = PrivacyConfig()
AUDIO_CFG = AudioConfig()
VAD_CFG = VADConfig()


# ================== 常量 ==================

# ASR 噪声过滤阈值（单位：秒/字符）
NOISE_THRESHOLD = 0.5

# 向后兼容的常量
SERVER_HOST = SERVER_CFG.host
SERVER_PORT = SERVER_CFG.port
SAMPLE_RATE = AUDIO_CFG.sample_rate

# AI总结置信度级别
ALLOWED_CONFIDENCE = {"high", "mid", "low"}

# 孤立会话超时时间（秒）
ORPHAN_TIMEOUT_SECONDS = 3600


# ================== 日志配置 ==================

logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("ServerNG")


def log_info(event: str, **kwargs):
    """Log structured information message.

    Logs an INFO level message with structured key-value data in JSON format.
    The format allows easy parsing and filtering of logs for monitoring and debugging.

    Args:
        event: Short event name identifying the log type (e.g., "session_started",
            "audio_chunk_received").
        **kwargs: Arbitrary key-value pairs providing context about the event.
            Values are serialized to JSON with Unicode support.

    Example:
        >>> log_info("connection_established", client_id="12345", ip="192.168.1.100")
        # Logs: "connection_established | {"client_id": "12345", "ip": "192.168.1.100"}"
    """
    logger.info(f"{event} | {json.dumps(kwargs, ensure_ascii=False)}")


def log_warning(event: str, **kwargs):
    """Log structured warning message.

    Logs a WARNING level message with structured key-value data in JSON format.
    Use for recoverable errors or concerning conditions that don't prevent operation.

    Args:
        event: Short event name identifying the warning type (e.g., "voiceprint_mismatch",
            "api_timeout").
        **kwargs: Arbitrary key-value pairs providing context about the warning.
            Values are serialized to JSON with Unicode support.

    Example:
        >>> log_warning("speaker_verification_failed", speaker_id="S001", similarity=0.65)
    """
    logger.warning(f"{event} | {json.dumps(kwargs, ensure_ascii=False)}")


def log_error(event: str, **kwargs):
    """Log structured error message.

    Logs an ERROR level message with structured key-value data in JSON format.
    Use for failures that prevent normal operation or require attention.

    Args:
        event: Short event name identifying the error type (e.g., "asr_inference_failed",
            "model_load_error").
        **kwargs: Arbitrary key-value pairs providing context about the error.
            Should typically include error details and relevant identifiers.
            Values are serialized to JSON with Unicode support.

    Example:
        >>> log_error("model_initialization_failed", model="SenseVoiceSmall", error=str(e))
    """
    logger.error(f"{event} | {json.dumps(kwargs, ensure_ascii=False)}")


# ================== Prompt管理（多语言支持） ==================

def load_prompts():
    """Load multi-language AI prompt templates from prompts.json.

    Loads the prompts.json file containing system prompts for various AI tasks
    (topic boundary detection, summarization, question hints) in multiple languages.
    The file must be located in the same directory as this module.

    Returns:
        dict: Nested dictionary structure with the following format:
            {
                "boundary_detection": {"english": "...", "chinese": "...", "japanese": "..."},
                "summarization": {"english": "...", "chinese": "...", "japanese": "..."},
                "question_hint": {"english": "...", "chinese": "...", "japanese": "..."}
            }

    Raises:
        FileNotFoundError: If prompts.json is not found in the module directory.
        json.JSONDecodeError: If prompts.json contains invalid JSON syntax.

    Example:
        >>> prompts = load_prompts()
        >>> boundary_prompt = prompts["boundary_detection"]["english"]
    """
    prompts_file = os.path.join(os.path.dirname(__file__), "prompts.json")
    try:
        with open(prompts_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        log_error("prompts_file_not_found", path=prompts_file)
        raise
    except json.JSONDecodeError as e:
        log_error("prompts_json_invalid", error=str(e))
        raise


def map_language_code(language: str) -> str:
    """Map ASR language codes to prompt template language keys.

    Converts language codes from the ASR model (e.g., "zh", "ja") to the corresponding
    keys used in prompts.json (e.g., "chinese", "japanese"). This ensures AI prompts
    match the lecture language for better contextual understanding.

    Args:
        language: Language code from ASR or user input. Common values include:
            - "auto": Auto-detected language
            - "en": English
            - "zh": Mandarin Chinese
            - "yue": Cantonese
            - "ja": Japanese
            - "ko": Korean

    Returns:
        str: Prompt template language key ("english", "chinese", or "japanese").
            Defaults to "english" for unmapped languages.

    Example:
        >>> map_language_code("zh")
        'chinese'
        >>> map_language_code("ja")
        'japanese'
        >>> map_language_code("ko")
        'english'
    """
    language_map = {
        "auto": "english",  # 默认英语
        "en": "english",
        "zh": "chinese",
        "yue": "chinese",  # 粤语也使用中文prompts
        "ja": "japanese",
        "ko": "english",  # 韩语暂时使用英语prompts
    }
    return language_map.get(language, "english")


# 全局加载prompts
PROMPTS = load_prompts()
