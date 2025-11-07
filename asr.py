"""Automatic Speech Recognition (ASR) and Voice Activity Detection (VAD) module.

This module provides real-time speech recognition and speaker verification capabilities
for the lecture caption system. It implements a sophisticated two-stage VAD algorithm
for natural sentence segmentation and uses pyannote.audio for speaker verification.

Key Components:
    - VADProcessor: Two-stage intelligent sentence segmentation
        Stage 1: Dynamic silence threshold based on buffer duration
        Stage 2: Weighted backoff algorithm for long sentences
    - SpeakerVerifier: Speaker embedding extraction and verification with VAD preprocessing
        Uses top-3 similarity averaging for robust verification
    - ASR functions: FunASR SenseVoiceSmall model integration for multi-language transcription

The VAD algorithm balances low latency with accurate sentence boundaries by dynamically
adjusting silence thresholds based on accumulated speech duration. The speaker verifier
uses internal VAD preprocessing with peak normalization to ensure robust embeddings.

Example:
    >>> vad = VADProcessor()
    >>> for chunk in audio_stream:
    ...     result = vad.process_frame(chunk)
    ...     if result:
    ...         sentence_audio, metadata = result
    ...         text = transcribe_audio(save_wav(sentence_audio), language="zh")
"""

import os
import time
import struct
import math
from typing import Optional, Tuple, List, Dict, Any
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import webrtcvad
from pyannote.audio import Inference, Model
from funasr import AutoModel

from config import (
    VAD_CFG, ASR_CFG, SPEAKER_CFG, PATH_CFG, SAMPLE_RATE,
    NOISE_THRESHOLD, log_info, log_warning, log_error
)


# ================== Global Model Variables ==================
asr_model = None
speaker_verifier = None


class VADProcessor:
    """Server-side Voice Activity Detection processor with intelligent sentence segmentation.

    Implements a two-stage algorithm for natural sentence boundary detection:
    - Stage 1: Dynamic silence threshold that decreases as buffer fills up
    - Stage 2: Weighted backoff to prefer later silence points in long sentences

    The processor maintains a sliding window of audio frames with speech/silence labels
    and uses heuristics to find natural breaking points that balance latency with
    completeness. Suitable for real-time lecture transcription where sentence boundaries
    should align with natural pauses.

    Attributes:
        vad: WebRTC VAD instance for frame-level voice activity detection.
        frame_duration_ms: Duration of each VAD frame in milliseconds (default: 30).
        frame_size: Number of audio samples per frame.
        frame_count: Total number of frames processed since initialization.
        is_speaking: Whether currently in a speech segment.
        speech_frames: Deque of (audio_chunk, is_speech) tuples.
        first_speech_frame_idx: Index of first speech frame in current segment.
        last_speech_frame_idx: Index of last speech frame in current segment.
        silence_count: Number of consecutive silence frames.
        speech_start_time: Timestamp when current speech segment started.

    Example:
        >>> vad = VADProcessor()
        >>> audio_stream = get_microphone_stream()
        >>> for frame in audio_stream:
        ...     result = vad.process_frame(frame)
        ...     if result:
        ...         sentence_audio, metadata = result
        ...         print(f"Sentence duration: {metadata['duration']:.2f}s")
    """

    def __init__(self):
        self.vad = webrtcvad.Vad(VAD_CFG.aggressiveness)
        self.frame_duration_ms = VAD_CFG.frame_duration_ms
        self.frame_size = VAD_CFG.frame_size

        self.frame_count = 0
        
        self.is_speaking = False
        self.speech_frames = deque(maxlen=VAD_CFG.max_frames)
        self.first_speech_frame_idx = None
        self.last_speech_frame_idx = None
        self.silence_count = 0
        self.speech_start_time = None
        
        self.silence_threshold_frames = int(math.ceil(VAD_CFG.silence_threshold_sec * 1000 / self.frame_duration_ms))
        self.padding_frames = int(VAD_CFG.padding_ms / self.frame_duration_ms)
        self.min_samples = int(VAD_CFG.min_sentence_duration_sec * SAMPLE_RATE)
        self.max_samples = int(VAD_CFG.max_sentence_duration_sec * SAMPLE_RATE)
        self.frame_duration_sec = self.frame_duration_ms / 1000.0

    def reset(self):
        """Reset all VAD state variables to initial values.

        Clears the speech buffer and resets tracking variables. Call this after
        processing a complete sentence or when starting a new session.
        """
        self.is_speaking = False
        self.speech_frames.clear()
        self.first_speech_frame_idx = None
        self.last_speech_frame_idx = None
        self.silence_count = 0
        self.speech_start_time = None
        self.frame_count = 0

    def get_total_samples(self) -> int:
        """Get total number of audio samples in the current buffer.

        Returns:
            int: Total samples across all frames in speech_frames buffer.
        """
        return len(self.speech_frames) * self.frame_size

    def is_speech_frame(self, frame: bytes) -> bool:
        """Detect whether a frame contains speech using WebRTC VAD.

        Args:
            frame: Audio frame as bytes (PCM16 format).

        Returns:
            bool: True if frame contains speech, False otherwise.

        Note:
            Returns False on VAD errors to fail gracefully without disrupting flow.
        """
        try:
            return self.vad.is_speech(frame, SAMPLE_RATE)
        except Exception as e:
            log_error("vad_detection_error", error=str(e))
            return False
    
    def find_split_point_relaxed(self) -> Optional[int]:
        """Stage 2: Find split point using weighted silence scoring (fallback for long sentences).

        Used when a sentence exceeds maximum duration. Attempts to find a natural breaking
        point by scoring silence segments with preference for later positions (to maximize
        sentence completeness). Falls back to forced splitting if no suitable point found.

        Returns:
            Optional[int]: Frame index to split at, or None if buffer too short to split.

        Note:
            This is called only when Stage 1 (dynamic threshold) has failed to segment
            within the maximum sentence duration.
        """
        split_frame_idx = self._find_weighted_silence_midpoint(VAD_CFG.relax_min_silence_frames)

        if split_frame_idx is not None:
            log_info("split_point_found", strategy="weighted", min_silence_frames=VAD_CFG.relax_min_silence_frames)
            return split_frame_idx

        force_split_frames = int(VAD_CFG.force_split_at_sec * SAMPLE_RATE / self.frame_size)
        if len(self.speech_frames) >= force_split_frames:
            log_info("forced_split", seconds=VAD_CFG.force_split_at_sec)
            return force_split_frames

        return None

    def _collect_silence_segments(self, min_silence_frames: int) -> List[Dict[str, int]]:
        """Collect all silence segments that meet minimum duration requirement.

        Args:
            min_silence_frames: Minimum number of consecutive silence frames to qualify
                as a segment.

        Returns:
            List[Dict[str, int]]: List of silence segments, each with 'start' (frame index)
                and 'length' (number of frames).
        """
        is_speech_list = [is_speech for _, is_speech in self.speech_frames]
        silence_segments: List[Dict[str, int]] = []
        silence_start: Optional[int] = None

        for i, is_speech in enumerate(is_speech_list):
            if not is_speech:
                if silence_start is None:
                    silence_start = i
            else:
                if silence_start is not None:
                    silence_length = i - silence_start
                    if silence_length >= min_silence_frames:
                        silence_segments.append({
                            'start': silence_start,
                            'length': silence_length
                        })
                    silence_start = None

        if silence_start is not None:
            silence_length = len(is_speech_list) - silence_start
            if silence_length >= min_silence_frames:
                silence_segments.append({
                    'start': silence_start,
                    'length': silence_length
                })

        return silence_segments

    def _find_weighted_silence_midpoint(self, min_silence_frames: int) -> Optional[int]:
        """Find optimal split point using weighted silence scoring algorithm.

        Scores each silence segment based on duration and position in buffer. Later
        silence segments receive higher scores (weighted by position/duration ratio)
        to prefer more complete sentences.

        Args:
            min_silence_frames: Minimum silence frames required for a segment to qualify.

        Returns:
            Optional[int]: Frame index at the midpoint of the best-scored silence segment,
                or None if no qualifying segments exist.

        Note:
            Score formula: silence_duration × (1 + weight_factor × position_ratio)
            where position_ratio = silence_start_time / total_buffer_duration
        """
        silence_segments = self._collect_silence_segments(min_silence_frames)

        if not silence_segments:
            return None

        buffer_duration_sec = len(self.speech_frames) * self.frame_duration_sec
        if buffer_duration_sec <= 0:
            return None

        best_segment: Optional[Dict[str, int]] = None
        best_score = -math.inf

        for segment in silence_segments:
            silence_duration_sec = segment['length'] * self.frame_duration_sec
            silence_start_time_sec = segment['start'] * self.frame_duration_sec
            score = silence_duration_sec * (
                1 + VAD_CFG.weight_factor * (silence_start_time_sec / buffer_duration_sec)
            )

            if score > best_score:
                best_score = score
                best_segment = segment

        if best_segment is None:
            return None

        mid_offset = (best_segment['length'] + 1) // 2
        split_idx = best_segment['start'] + mid_offset

        log_info(
            "weighted_silence_selected",
            start_frame=best_segment['start'],
            length_frames=best_segment['length'],
            length_ms=best_segment['length'] * VAD_CFG.frame_duration_ms,
            score=best_score,
            split_frame=split_idx
        )
        return split_idx

    def _compute_dynamic_silence_threshold_frames(self) -> int:
        """Stage 1: Compute dynamic silence threshold based on buffer duration.

        Calculates an adaptive silence threshold that decreases as the buffer fills up,
        promoting earlier segmentation for longer sentences to maintain low latency.

        Returns:
            int: Dynamic silence threshold in number of frames.

        Note:
            Formula: threshold = base_threshold × (1 - latency_factor × duration_ratio)
            where duration_ratio = current_duration / max_duration
            Minimum threshold is clamped to 1 frame to prevent over-segmentation.
        """
        max_duration = VAD_CFG.max_sentence_duration_sec
        if max_duration <= 0:
            return self.silence_threshold_frames

        buffer_duration_sec = len(self.speech_frames) * self.frame_duration_sec
        ratio = min(buffer_duration_sec / max_duration, 1.0)

        dynamic_threshold_sec = VAD_CFG.silence_threshold_sec * (
            1 - VAD_CFG.latency_factor * ratio
        )

        # 避免过小的静音阈值导致过度切分
        dynamic_threshold_sec = max(dynamic_threshold_sec, 0.0)
        dynamic_threshold_frames = max(
            1,
            int(math.ceil(dynamic_threshold_sec * 1000 / self.frame_duration_ms))
        )

        return dynamic_threshold_frames

    def process_frame(self, audio_chunk: np.ndarray) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
        """Process an audio frame and return complete sentence when detected.

        Main entry point for VAD processing. Accumulates frames in a buffer and uses
        the two-stage algorithm to detect sentence boundaries. Returns a complete
        sentence when either:
        1. Stage 1: Dynamic silence threshold is exceeded (normal case)
        2. Stage 2: Maximum duration reached (fallback with weighted splitting)

        Args:
            audio_chunk: Audio frame as int16 NumPy array. Must be exactly frame_size
                samples (typically 480 samples for 30ms frames at 16kHz).

        Returns:
            Optional[Tuple[np.ndarray, Dict[str, Any]]]: If a sentence is complete,
                returns (sentence_audio, metadata) where:
                - sentence_audio: Concatenated audio of the complete sentence
                - metadata: Dict with keys:
                    - 'relaxed' (bool): True if Stage 2 was used, False for Stage 1
                    - 'duration' (float): Sentence duration in seconds
                Returns None if no sentence is ready yet.

        Example:
            >>> vad = VADProcessor()
            >>> while True:
            ...     frame = get_audio_frame()  # 480 samples @ 16kHz
            ...     result = vad.process_frame(frame)
            ...     if result:
            ...         audio, meta = result
            ...         print(f"Sentence: {meta['duration']:.2f}s, relaxed={meta['relaxed']}")

        Note:
            - Maintains internal state across calls
            - Automatically manages buffer cleanup after returning a sentence
            - Logs diagnostic information every 100 frames
        """
        self.frame_count += 1
        if self.frame_count % 100 == 0:
            log_info("vad_frames_processed", count=self.frame_count,
                    buffer_size=len(self.speech_frames))

        if len(audio_chunk) != self.frame_size:
            return None
        
        frame_bytes = struct.pack(f"{len(audio_chunk)}h", *audio_chunk)
        is_speech = self.is_speech_frame(frame_bytes)
        
        current_frame_idx = len(self.speech_frames)
        self.speech_frames.append((audio_chunk.copy(), is_speech))
        
        if is_speech:
            if not self.is_speaking:
                log_info("speech_start_detected")
                self.is_speaking = True
                self.speech_start_time = time.time()
            
            if self.first_speech_frame_idx is None:
                self.first_speech_frame_idx = current_frame_idx
            self.last_speech_frame_idx = current_frame_idx
            
            self.silence_count = 0
            
            if self.get_total_samples() >= self.max_samples:
                log_info("max_duration_reached", seconds=VAD_CFG.max_sentence_duration_sec)
                
                split_frame_idx = self.find_split_point_relaxed()

                if split_frame_idx:
                    sentence_frames = [frame for frame, _ in
                                      [self.speech_frames[i] for i in range(split_frame_idx)]]
                    sentence_audio = np.concatenate(sentence_frames)

                    remaining = deque([self.speech_frames[i]
                                      for i in range(split_frame_idx, len(self.speech_frames))],
                                     maxlen=VAD_CFG.max_frames)
                    self.speech_frames = remaining

                    self.first_speech_frame_idx = None
                    self.last_speech_frame_idx = None
                    for i, (_, is_speech_stored) in enumerate(self.speech_frames):
                        if is_speech_stored:
                            if self.first_speech_frame_idx is None:
                                self.first_speech_frame_idx = i
                            self.last_speech_frame_idx = i

                    self.is_speaking = (self.first_speech_frame_idx is not None)
                    self.silence_count = 0

                    return sentence_audio, {
                        "relaxed": True,
                        "duration": len(sentence_audio) / SAMPLE_RATE
                    }
                else:
                    log_error("no_split_point_found")
                    sentence_frames = [frame for frame, _ in self.speech_frames]
                    sentence_audio = np.concatenate(sentence_frames)
                    self.reset()
                    return sentence_audio, {
                        "relaxed": True,
                        "duration": len(sentence_audio) / SAMPLE_RATE
                    }

        else:
            if self.is_speaking:
                self.silence_count += 1

                dynamic_threshold_frames = self._compute_dynamic_silence_threshold_frames()

                if self.silence_count >= dynamic_threshold_frames:
                    if self.first_speech_frame_idx is None or self.last_speech_frame_idx is None:
                        log_info("no_valid_speech_discarded")
                        self.reset()
                        return None

                    speech_duration_samples = (self.last_speech_frame_idx - self.first_speech_frame_idx + 1) * self.frame_size

                    if speech_duration_samples >= self.min_samples:
                        duration = speech_duration_samples / SAMPLE_RATE
                        log_info(
                            "speech_end_detected",
                            duration_sec=duration,
                            silence_frames=self.silence_count,
                            dynamic_threshold_frames=dynamic_threshold_frames
                        )

                        start_idx = max(0, self.first_speech_frame_idx - self.padding_frames)
                        end_idx = min(len(self.speech_frames), self.last_speech_frame_idx + 1 + self.padding_frames)

                        sentence_frames = [frame for frame, _ in
                                          [self.speech_frames[i] for i in range(start_idx, end_idx)]]
                        sentence_audio = np.concatenate(sentence_frames)
                        
                        keep_idx = self.last_speech_frame_idx + 1 + 3 * self.padding_frames
                        if keep_idx < len(self.speech_frames):
                            remaining = deque([self.speech_frames[i] 
                                             for i in range(keep_idx, len(self.speech_frames))],
                                            maxlen=VAD_CFG.max_frames)
                            self.speech_frames = remaining
                        else:
                            self.speech_frames.clear()
                        
                        self.first_speech_frame_idx = None
                        self.last_speech_frame_idx = None
                        self.silence_count = 0
                        self.is_speaking = False

                        return sentence_audio, {
                            "relaxed": False,
                            "duration": len(sentence_audio) / SAMPLE_RATE
                        }
                    else:
                        log_info("audio_too_short_discarded", duration_sec=speech_duration_samples/SAMPLE_RATE)
                        self.reset()

        return None

# ================== 说话人识别模块 ==================
class SpeakerVerifier:
    """Speaker verification using embedding similarity with robust preprocessing.

    Uses pyannote.audio wespeaker ResNet34 model to extract 512-dimensional speaker
    embeddings for voice biometric verification. Implements internal VAD preprocessing
    with peak normalization to ensure robust embeddings even with varying audio quality.

    Verification uses top-3 similarity averaging: computes cosine similarity with all
    reference embeddings and averages the top 3 scores for robust matching against
    variations in voice characteristics.

    Attributes:
        device: PyTorch device (CPU/CUDA) for model inference.
        model: Pyannote Inference instance for embedding extraction.
        threshold: Cosine similarity threshold for verification (0.0-1.0).
        vad: Internal WebRTC VAD (aggressiveness=3) for preprocessing.
        vad_frame_ms: Frame duration for VAD processing (from VAD_CFG).
        vad_frame_size: Samples per VAD frame.
        min_speech_samples: Minimum speech samples required (0.5s = 8000 samples @16kHz).

    Example:
        >>> verifier = SpeakerVerifier()
        >>> # Extract embedding from enrollment audio
        >>> embedding = verifier.extract_embedding(enrollment_audio)
        >>> # Verify test audio against stored embeddings
        >>> speaker, confidence = verifier.verify_speaker(test_audio, [embedding])
        >>> print(f"Speaker: {speaker}, Confidence: {confidence:.3f}")
    """

    def __init__(self, model_name: str = SPEAKER_CFG.model, device: str = SPEAKER_CFG.device,
                 threshold: float = SPEAKER_CFG.threshold):
        
        log_info("loading_speaker_model", model=model_name)

        # 1. [你原有的] 设备检查与设置
        if isinstance(device, str):
            device_obj = torch.device(device if not device.startswith("cuda") or torch.cuda.is_available() else "cpu")
        elif isinstance(device, torch.device):
            device_obj = device
        else:
            device_obj = torch.device("cpu")

        if device_obj.type == "cuda" and not torch.cuda.is_available():
            device_obj = torch.device("cpu")
            log_warning("cuda_unavailable_fallback_cpu")

        self.device = device_obj

        # 2. pyannote 模型加载 (从本地缓存)
        # 设置 HuggingFace 缓存目录环境变量
        os.environ['HF_HOME'] = PATH_CFG.model_cache_dir
        os.environ['TRANSFORMERS_CACHE'] = PATH_CFG.model_cache_dir
        os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(PATH_CFG.model_cache_dir, 'hub')

        # 从本地缓存加载模型（无需 token）
        # 如果模型未缓存，请先运行: python3 download_speaker_model.py --token YOUR_TOKEN
        model_obj = Model.from_pretrained(
            model_name,
            cache_dir=PATH_CFG.model_cache_dir,
            trust_remote_code=True,
        )

        # 传递 torch.device 对象，而不是字符串
        self.model = Inference(model_obj, device=device_obj)
        self.threshold = threshold

        # 3. [新增的] VAD 初始化逻辑
        # 使用 VAD 3 (最严格)
        self.vad_aggressiveness = 3 
        self.vad = webrtcvad.Vad(self.vad_aggressiveness)
        
        # 从全局 VAD_CFG 获取帧大小
        # (确保 VAD_CFG 和 SAMPLE_RATE 在此作用域可见)
        self.vad_frame_ms = VAD_CFG.frame_duration_ms
        self.vad_frame_size = int(SAMPLE_RATE * self.vad_frame_ms / 1000) # e.g., 480
        
        # [新增] 定义 embedding 模型需要的最小语音长度 (e.g., 500ms)
        self.min_speech_samples = int(0.5 * SAMPLE_RATE)

        # 4. [合并的] 日志输出
        log_info("speaker_model_loaded", 
                 threshold=threshold, 
                 device=str(self.device))
                 
        log_info("internal_vad_initialized", 
                 aggressiveness=self.vad_aggressiveness,
                 frame_size=self.vad_frame_size,
                 frame_ms=self.vad_frame_ms,
                 min_speech_samples=self.min_speech_samples)
    
    def _preprocess_audio_with_vad(self, audio_float32: np.ndarray) -> np.ndarray:
        """Preprocess audio with VAD filtering and peak normalization.

        Performs three-step preprocessing to ensure robust speaker embeddings:
        1. Peak normalization to 0.95 (-0.5 dBFS) for consistent signal level
        2. Frame-by-frame VAD filtering using internal VAD (aggressiveness=3)
        3. Concatenation of speech-only frames

        Args:
            audio_float32: Input audio as float32 NumPy array (mono, -1.0 to 1.0 range).

        Returns:
            np.ndarray: Preprocessed audio containing only speech frames, peak-normalized.

        Raises:
            ValueError: If audio is silent (peak < 1e-5), too short for VAD processing,
                or no speech detected after VAD filtering.

        Note:
            This preprocessing significantly improves embedding quality by removing
            silence and normalizing volume variations across different microphones.
        """
        
        # [新增] 步骤 0: 峰值归一化 (Peak Normalization)
        if audio_float32.ndim > 1:
            audio_float32 = audio_float32.flatten()
            
        max_val = np.max(np.abs(audio_float32))
        
        # 检查是否为静音，避免除以零
        if max_val < 1e-5:
            # 1e-5 约等于 -100dB，可以认为是静音
            log_warning("vad_preprocess_audio_is_silent")
            raise ValueError("Audio segment is silent or near-silent.")

        # 归一化到 -0.5 dBFS (即 0.95)
        # 这样做可以给 VAD 一个响亮、一致的信号
        # 并且防止后续处理中出现削波
        target_peak = 0.95
        audio_float32 = (audio_float32 / max_val) * target_peak
        
        # [原有] 步骤 1: 转换为 int16 (现在是基于归一化后的 float)
        audio_int16 = (audio_float32 * 32767).astype(np.int16)
        
        # [原有] 步骤 2: VAD 逐帧检测
        speech_frames_float = []
        num_frames = len(audio_int16) // self.vad_frame_size
        
        if num_frames == 0:
            log_warning("vad_preprocess_audio_too_short", total_samples=len(audio_int16))
            raise ValueError("Audio segment too short for VAD processing.")

        for i in range(num_frames):
            start = i * self.vad_frame_size
            end = start + self.vad_frame_size
            frame_int16 = audio_int16[start:end]
            
            try:
                frame_bytes = struct.pack(f"{self.vad_frame_size}h", *frame_int16)
                if self.vad.is_speech(frame_bytes, SAMPLE_RATE):
                    # 存储归一化后的 float32 帧
                    speech_frames_float.append(audio_float32[start:end])
            except Exception as e:
                log_warning("internal_vad_frame_error", error=str(e))
                continue
        
        # [原有] 步骤 3: 拼接纯净语音
        if not speech_frames_float:
            log_warning("vad_preprocess_no_speech_detected")
            raise ValueError("No speech detected in the audio segment.")
            
        pure_speech_audio = np.concatenate(speech_frames_float)
        
        # [原有] 步骤 4: 检查最小长度
        if len(pure_speech_audio) < self.min_speech_samples:
        # 删除日志或简化：
            log_warning("vad_preprocess_speech_too_short")
            raise ValueError(f"Speech segment too short ({len(pure_speech_audio)} samples) after VAD.")
    
    # 删除这个日志：
    # log_info("vad_preprocess_complete", ...)
    
        return pure_speech_audio

    def extract_embedding(self, audio: np.ndarray) -> torch.Tensor:
        """Extract speaker embedding vector from audio.

        Preprocesses audio with VAD filtering and peak normalization, then extracts
        a 512-dimensional speaker embedding using the pyannote.audio wespeaker model.
        The embedding represents the speaker's voice characteristics and can be used
        for verification or identification.

        Args:
            audio: Input audio as float32 NumPy array (mono, typically at 16kHz).

        Returns:
            torch.Tensor: 512-dimensional embedding vector on the model's device.

        Raises:
            ValueError: If VAD preprocessing fails (silent audio, too short, or no speech).

        Example:
            >>> verifier = SpeakerVerifier()
            >>> audio = load_audio("enrollment.wav")
            >>> embedding = verifier.extract_embedding(audio)
            >>> print(embedding.shape)  # torch.Size([512])

        Note:
            The embedding is computed by averaging over the time dimension of the
            model's output, producing a single fixed-length vector regardless of
            input duration.
        """
        
        # [修改] 始终先调用 VAD 清理
        # 如果 VAD 失败，ValueError 会自动向上传递给调用者
        pure_speech_audio = self._preprocess_audio_with_vad(audio)
        
        # [修改] 使用 VAD 清理后的音频
        if pure_speech_audio.ndim == 1:
            pure_speech_audio = pure_speech_audio.reshape(1, -1)
        
        audio_tensor = torch.from_numpy(pure_speech_audio).float().to(self.device)
        
        with torch.no_grad():
            result = self.model({"waveform": audio_tensor, "sample_rate": SAMPLE_RATE})
            # result 是 SlidingWindowFeature，shape: (时间步, 512)
            # 对时间维度取平均，得到单个向量
            embedding = torch.from_numpy(result.data).to(self.device)
            embedding = embedding.mean(dim=0)  # shape: (512,)

        return embedding

    def verify_speaker(self, audio: np.ndarray, embeddings: List[torch.Tensor]) -> Tuple[str, float]:
        """Verify speaker identity using top-3 similarity averaging.

        Extracts an embedding from test audio and compares it against reference
        embeddings using cosine similarity. Uses top-3 averaging strategy: computes
        similarity with all reference embeddings, selects the 3 highest scores, and
        averages them for robust verification.

        Args:
            audio: Test audio as float32 NumPy array (mono, typically at 16kHz).
            embeddings: List of reference embedding tensors for the enrolled speaker.
                Empty list returns "Major_Speaker" with confidence 1.0 (no verification).

        Returns:
            Tuple[str, float]: (speaker_label, confidence) where:
                - speaker_label: "Major_Speaker" if verified (similarity >= threshold),
                    "Other_Speaker" otherwise
                - confidence: Top-3 average similarity score (0.0-1.0), or 0.0 if
                    VAD preprocessing failed

        Example:
            >>> verifier = SpeakerVerifier(threshold=0.70)
            >>> ref_embeddings = [emb1, emb2, emb3, emb4]  # Enrollment embeddings
            >>> speaker, conf = verifier.verify_speaker(test_audio, ref_embeddings)
            >>> print(f"{speaker}: {conf:.3f}")  # "Major_Speaker: 0.85" or "Other_Speaker: 0.62"

        Note:
            - If fewer than 3 reference embeddings, falls back to max similarity
            - Returns "Other_Speaker" with 0.0 confidence if VAD preprocessing fails
            - Top-3 averaging provides robustness against outlier embeddings
        """
        if len(embeddings) == 0:
            return "Major_Speaker", 1.0
        
        try:
            test_embedding = self.extract_embedding(audio)
        except ValueError as e:
            log_warning("verification_failed_due_to_vad", error=str(e))
            return "Other_Speaker", 0.0
        
        if len(embeddings) < 3:
            # 如果样本数少于3，就退化为取 max()
            # 否则 top-3 没意义
            log_info("speaker_samples_less_than_3", count=len(embeddings))
            similarities = [
                F.cosine_similarity(test_embedding, ref_emb, dim=0).item()
                for ref_emb in embeddings
            ]
            final_similarity = max(similarities) if similarities else 0.0
        
        else:
            # [修改] 计算 Top-3 平均
            similarities = [
                F.cosine_similarity(test_embedding, ref_emb, dim=0).item()
                for ref_emb in embeddings
            ]
            
            # 排序并取最大的3个
            similarities.sort(reverse=True)
            top_3_similarities = similarities[:3]
            
            # 计算平均值
            final_similarity = sum(top_3_similarities) / 3.0
        
        # 根据阈值判断
        if final_similarity >= self.threshold:
            speaker = "Major_Speaker"
        else:
            speaker = "Other_Speaker"
        
        # 返回 Top-3 平均分作为 confidence
        return speaker, float(final_similarity)


# ================== ASR 处理 ==================
def load_asr_model():
    """Initialize and load the FunASR SenseVoiceSmall model into global scope.

    Loads the ASR model with configuration from ASR_CFG. The model supports multi-language
    speech recognition including Chinese, English, Japanese, Korean, and Cantonese.

    Global Variables Modified:
        asr_model: Initialized AutoModel instance ready for inference.

    Note:
        - Uses cached model if available (disable_update=True)
        - Optionally uses custom cache directory from ASR_CFG.cache_dir
        - Should be called once during application startup
        - Progress bars are disabled for cleaner logging

    Example:
        >>> load_asr_model()
        # Model loaded and ready for transcribe_audio() calls
    """
    global asr_model

    log_info("loading_asr_model", model=ASR_CFG.model, device=ASR_CFG.device)

    # Prepare AutoModel parameters
    model_params = {
        'model': ASR_CFG.model,
        'device': ASR_CFG.device,
        'disable_pbar': True,
        'disable_update': True  # Disable update checks, use cached model
    }

    # Optionally specify cache directory
    if ASR_CFG.cache_dir is not None:
        model_params['cache_dir'] = ASR_CFG.cache_dir
        log_info("using_custom_asr_cache", cache_dir=ASR_CFG.cache_dir)

    asr_model = AutoModel(**model_params)

    log_info("asr_model_loaded")

def load_speaker_model():
    """Initialize and load the speaker verification model into global scope.

    Creates a SpeakerVerifier instance with configuration from SPEAKER_CFG. The model
    uses pyannote.audio wespeaker ResNet34 for extracting 512-dimensional embeddings.

    Global Variables Modified:
        speaker_verifier: Initialized SpeakerVerifier instance ready for verification.

    Note:
        Should be called once during application startup after load_asr_model().

    Example:
        >>> load_speaker_model()
        # Speaker verifier loaded and ready for verification
    """
    global speaker_verifier

    speaker_verifier = SpeakerVerifier(
        model_name=SPEAKER_CFG.model,
        device=SPEAKER_CFG.device,
        threshold=SPEAKER_CFG.threshold
    )

def remove_special_tags(text: str) -> str:
    """Remove special tags in <|tag|> format from ASR output.

    FunASR models may output special control tags like <|en|>, <|zh|> for language
    markers or <|nospeech|> for silence. This function strips all such tags for
    clean transcript output.

    Args:
        text: Raw ASR transcript text potentially containing special tags.

    Returns:
        str: Cleaned text with all <|...|> tags removed and whitespace trimmed.

    Example:
        >>> remove_special_tags("<|zh|>你好<|en|> world")
        '你好 world'
        >>> remove_special_tags("normal text")
        'normal text'
    """
    while '<|' in text:
        start = text.find('<|')
        end = text.find('|>', start)
        if end == -1:
            break
        text = text[:start] + text[end+2:]
    return text.strip()

def transcribe_audio(audio_path: str, language: str = "auto") -> dict:
    """Transcribe audio file to text using FunASR SenseVoiceSmall model.

    Performs automatic speech recognition on an audio file with optional language
    specification. Uses Inverse Text Normalization (ITN) to convert spoken numbers
    and formats to written form (e.g., "twenty twenty three" → "2023").

    Args:
        audio_path: Absolute path to audio file (WAV format recommended).
        language: Language code for recognition. Supported values:
            - "auto": Automatic language detection (default)
            - "zh": Mandarin Chinese
            - "en": English
            - "ja": Japanese
            - "ko": Korean
            - "yue": Cantonese

    Returns:
        dict: Recognition result with keys:
            - "text" (str): Transcribed text with special tags removed
            - "asr_time" (float): Inference time in seconds
            - "error" (str, optional): Error message if recognition failed

    Example:
        >>> result = transcribe_audio("/tmp/audio.wav", language="zh")
        >>> print(result["text"])
        '今天天气很好'
        >>> print(f"ASR time: {result['asr_time']:.3f}s")
        'ASR time: 0.245s'

    Note:
        - Empty string is returned if recognition fails or no speech detected
        - Special tags like <|zh|> are automatically removed from output
        - Errors are logged but don't raise exceptions for graceful degradation
    """
    start_time = time.time()

    try:
        result = asr_model.generate(
            input=audio_path,
            language=language,
            use_itn=True,
            batch_size_s=300,
            disable_pbar=True
        )

        asr_time = time.time() - start_time

        if isinstance(result, list) and len(result) > 0:
            text = result[0].get('text', '')
            text = remove_special_tags(text)
        else:
            text = ''

        return {
            "text": text,
            "asr_time": asr_time
        }

    except Exception as e:
        log_error("asr_recognition_error", error=str(e))
        return {
            "text": "",
            "asr_time": time.time() - start_time,
            "error": str(e)
        }

