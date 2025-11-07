"""Utility functions for file operations and speaker management.

This module provides utility functions for temporary file handling, directory
initialization, and speaker voiceprint management including aliases and embedding
storage. These utilities support the speaker verification and session management
features of the lecture caption system.

Key Components:
    - Temporary WAV file context manager for safe file cleanup
    - Directory initialization and file structure management
    - Speaker alias system for user-friendly speaker identification
    - Speaker embedding persistence (save/load voiceprint embeddings)
    - Automatic speaker ID generation

Example:
    >>> from utils import temporary_wav_file, load_speaker_embeddings
    >>> with temporary_wav_file(audio_data) as wav_path:
    ...     # Use wav_path for ASR processing
    ...     result = transcribe(wav_path)
    >>> # File is automatically cleaned up after context exit
"""

from __future__ import annotations

import os
import json
import contextlib
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Any, Generator

import numpy as np
import torch
import soundfile as sf

from config import (
    PATH_CFG, SAMPLE_RATE, log_info, log_warning,
    log_error
)
# Import speaker_verifier will be done at runtime to avoid circular imports


# ================== 临时文件管理 ==================

@contextlib.contextmanager
def temporary_wav_file(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> Generator[str, None, None]:
    """Create a temporary WAV file with automatic cleanup.

    Context manager that writes audio data to a temporary WAV file and ensures
    proper cleanup even if exceptions occur. The temporary file is created with
    a .wav extension and is deleted when the context exits.

    Args:
        audio: Audio data as a NumPy array. Can be 1D (mono) or 2D (multi-channel).
            Should contain float32 or int16 samples.
        sample_rate: Audio sampling rate in Hz (default: from SAMPLE_RATE config,
            typically 16000).

    Yields:
        str: Absolute path to the temporary WAV file. The file exists and contains
            the written audio data while within the context.

    Example:
        >>> audio = np.random.randn(16000).astype(np.float32)
        >>> with temporary_wav_file(audio, 16000) as wav_path:
        ...     print(f"Temporary file: {wav_path}")
        ...     # Use wav_path for processing
        >>> # File is now deleted

    Note:
        If file cleanup fails (e.g., due to file locks), a warning is logged but
        no exception is raised to avoid disrupting the calling code.
    """
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            temp_path = tmp.name
            sf.write(temp_path, audio, sample_rate)
        yield temp_path
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError as e:
                log_warning("temp_file_cleanup_failed", path=temp_path, error=str(e))


# ================== 文件夹管理 ==================

def ensure_folders() -> None:
    """Initialize required directory structure for the application.

    Creates the necessary directories for session history and speaker voiceprints
    if they don't already exist. Also initializes an empty alias.json file if not
    present. This function is safe to call multiple times (idempotent).

    The following directory structure is created:
        - session_history/: Stores session transcripts, summaries, and performance metrics
        - voiceprints/: Stores speaker embedding files and alias mappings
        - voiceprints/alias.json: Maps user-friendly names to speaker IDs

    Example:
        >>> ensure_folders()  # Creates directories if needed
        >>> ensure_folders()  # Safe to call again, no-op if already exists

    Note:
        This function should be called during application startup to ensure the
        file system is properly initialized before any session operations.
    """
    Path(PATH_CFG.session_history_folder).mkdir(parents=True, exist_ok=True)
    Path(PATH_CFG.voiceprints_folder).mkdir(parents=True, exist_ok=True)

    if not os.path.exists(PATH_CFG.alias_file):
        with open(PATH_CFG.alias_file, 'w', encoding='utf-8') as f:
            json.dump({}, f)


# ================== Speaker Alias 管理 ==================

def load_alias_dict() -> Dict[str, str]:
    """Load speaker alias mappings from alias.json.

    Returns:
        dict: Dictionary mapping alias names (str) to speaker IDs (str).
            Returns empty dict if file doesn't exist.

    Example:
        >>> aliases = load_alias_dict()
        >>> print(aliases)
        {'Professor Smith': 'speaker_001', 'Alice': 'speaker_002'}
    """
    if os.path.exists(PATH_CFG.alias_file):
        with open(PATH_CFG.alias_file, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_alias_dict(aliases: Dict[str, str]) -> None:
    """Save speaker alias mappings to alias.json.

    Args:
        aliases: Dictionary mapping alias names to speaker IDs.

    Example:
        >>> aliases = {'Professor Smith': 'speaker_001'}
        >>> save_alias_dict(aliases)
    """
    with open(PATH_CFG.alias_file, 'w', encoding='utf-8') as f:
        json.dump(aliases, f, ensure_ascii=False, indent=2)


def resolve_speaker_alias(name: str) -> str:
    """Resolve an alias name to its canonical speaker ID.

    Args:
        name: Alias name or speaker ID to resolve.

    Returns:
        str: Canonical speaker ID if alias exists, otherwise returns the input
            name unchanged (allowing speaker IDs to pass through).

    Example:
        >>> resolve_speaker_alias('Professor Smith')
        'speaker_001'
        >>> resolve_speaker_alias('speaker_002')  # No alias, returns unchanged
        'speaker_002'
    """
    aliases = load_alias_dict()
    if name in aliases:
        return aliases[name]
    return name


def update_alias(alias: str, speaker_id: str) -> None:
    """Create or update a speaker alias mapping.

    Args:
        alias: User-friendly name for the speaker (e.g., "Professor Smith").
        speaker_id: Canonical speaker ID (e.g., "speaker_001").

    Example:
        >>> update_alias('Professor Smith', 'speaker_001')
        >>> update_alias('Alice', 'speaker_002')

    Note:
        If the alias already exists, it will be overwritten with the new speaker_id.
    """
    aliases = load_alias_dict()
    aliases[alias] = speaker_id
    save_alias_dict(aliases)


def get_speaker_alias(speaker_id: str) -> Optional[str]:
    """Find the alias name for a given speaker ID.

    Args:
        speaker_id: Canonical speaker ID to look up.

    Returns:
        Optional[str]: Alias name if found, None if no alias exists for this speaker.

    Example:
        >>> get_speaker_alias('speaker_001')
        'Professor Smith'
        >>> get_speaker_alias('speaker_999')
        None
    """
    aliases = load_alias_dict()
    for alias, sid in aliases.items():
        if sid == speaker_id:
            return alias
    return None


def generate_new_speaker_id() -> str:
    """Generate a new unique speaker ID.

    Scans existing speaker directories in the voiceprints folder and generates
    a new ID by incrementing the highest existing number. IDs follow the format
    "speaker_XXX" where XXX is a zero-padded 3-digit number.

    Returns:
        str: New unique speaker ID (e.g., "speaker_001", "speaker_042").

    Example:
        >>> # Assuming existing speakers: speaker_001, speaker_002
        >>> generate_new_speaker_id()
        'speaker_003'
        >>> # First speaker in empty system
        >>> generate_new_speaker_id()
        'speaker_001'

    Note:
        This function only checks directory names, not the alias file, so manually
        created directories should follow the naming convention.
    """
    existing_ids = [
        d for d in os.listdir(PATH_CFG.voiceprints_folder)
        if d.startswith("speaker_") and os.path.isdir(os.path.join(PATH_CFG.voiceprints_folder, d))
    ]

    if not existing_ids:
        return "speaker_001"

    max_num = max([int(sid.split("_")[1]) for sid in existing_ids])
    return f"speaker_{max_num + 1:03d}"


# ================== Speaker Embedding 存储 ==================

def load_speaker_embeddings(speaker_id: str, session) -> bool:
    """Load speaker voiceprint embeddings from disk into a session.

    Reads the saved speaker embedding vectors from the speaker's voiceprint directory
    and loads them into the session's voiceprint_embeddings list. The embeddings are
    automatically transferred to the appropriate device (CPU/GPU) for inference.

    Args:
        speaker_id: Speaker ID whose embeddings to load (e.g., "speaker_001").
        session: ClientSession instance to load embeddings into. The session's
            voiceprint_embeddings attribute will be populated with the loaded vectors.

    Returns:
        bool: True if embeddings were successfully loaded, False if the embeddings
            file doesn't exist or loading failed.

    Example:
        >>> from session import ClientSession
        >>> session = ClientSession(...)
        >>> success = load_speaker_embeddings('speaker_001', session)
        >>> if success:
        ...     print(f"Loaded {len(session.voiceprint_embeddings)} embeddings")

    Note:
        - Uses runtime import of speaker_verifier to avoid circular dependencies
        - Embeddings are converted from NumPy arrays to PyTorch tensors
        - Failures are logged but don't raise exceptions for graceful degradation
    """
    # Import at runtime to avoid circular dependency
    import asr

    emb_path = os.path.join(PATH_CFG.voiceprints_folder, speaker_id, "embeddings.npy")
    if not os.path.exists(emb_path):
        log_warning("speaker_embeddings_not_found", path=emb_path)
        return False

    try:
        embeddings_array = np.load(emb_path)
        session.voiceprint_embeddings = [
            torch.from_numpy(emb).to(asr.speaker_verifier.device)
            for emb in embeddings_array
        ]
        log_info("speaker_embeddings_loaded", count=len(session.voiceprint_embeddings))
        return True
    except Exception as e:
        log_error("load_embeddings_failed", error=str(e))
        return False


def save_speaker_embeddings(speaker_id: str, embeddings: List[torch.Tensor]) -> bool:
    """Save speaker voiceprint embeddings to disk.

    Persists a list of speaker embedding vectors to the speaker's voiceprint directory.
    The embeddings are converted from PyTorch tensors to a NumPy array for efficient
    storage. Creates the speaker directory if it doesn't exist.

    Args:
        speaker_id: Speaker ID to save embeddings for (e.g., "speaker_001").
        embeddings: List of embedding vectors as PyTorch tensors. Each tensor should
            be a 1D vector (typically 512-dimensional for wespeaker model).

    Returns:
        bool: True if embeddings were successfully saved, False if the list was empty
            or saving failed.

    Example:
        >>> embeddings = [torch.randn(512), torch.randn(512), torch.randn(512)]
        >>> success = save_speaker_embeddings('speaker_001', embeddings)
        >>> if success:
        ...     print("Voiceprint saved successfully")

    Note:
        - Empty embedding lists are rejected with a warning (returns False)
        - Creates speaker directory automatically if needed
        - Embeddings are moved to CPU before saving to ensure compatibility
        - File is saved as embeddings.npy in speaker_XXX/ directory
    """
    if len(embeddings) == 0:
        log_warning("no_embeddings_to_save")
        return False

    speaker_folder = os.path.join(PATH_CFG.voiceprints_folder, speaker_id)
    os.makedirs(speaker_folder, exist_ok=True)

    embeddings_array = np.array([
        emb.cpu().numpy() for emb in embeddings
    ])

    emb_path = os.path.join(speaker_folder, "embeddings.npy")
    np.save(emb_path, embeddings_array)

    log_info("speaker_embeddings_saved", count=len(embeddings), path=emb_path)
    return True
