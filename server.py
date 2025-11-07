"""FastAPI server for real-time lecture caption system.

Main server module providing WebSocket-based real-time audio streaming, ASR processing,
and AI-powered summarization. Handles client connections, session management, speaker
verification, and background workers for topic boundary detection and summarization.

Architecture:
    - FastAPI application with WebSocket endpoint for audio streaming
    - Background workers: summarization, orphaned session cleanup
    - Single-client enforcement (one active WebSocket at a time)
    - Session management with disconnect/reconnect support (1h timeout)
    - AI services: Ollama (boundary detection), Claude (summarization/hints)

Key Endpoints:
    - GET /: Serve frontend HTML
    - WebSocket /ws: Real-time audio streaming and bidirectional communication
    - POST /api/begin_session: Initialize new session with metadata
    - POST /api/end_session: Finalize session and save artifacts
    - POST /api/resume_session: Reconnect to orphaned session
    - POST /api/speaker/*: Voiceprint management (load/save/clear)
    - GET /api/sessions: List available session history

Message Protocol (WebSocket):
    Client → Server:
        - {"type": "audio", "data": base64_pcm16, "language": "zh"}
        - {"type": "begin_session", "session_id": "...", ...}
        - {"type": "end_session"}
    Server → Client:
        - {"type": "transcription", "text": "...", "speaker": "...", ...}
        - {"type": "summary", "text": "...", "index": 0}
        - {"type": "question_hint", "text": "..."}

Example:
    >>> # Start server
    >>> uvicorn.run(app, host="0.0.0.0", port=19100)
    >>> # Client connects via WebSocket and streams PCM16 audio chunks
"""

from __future__ import annotations

import os
import time
import json
import struct
import asyncio
from typing import Optional, Tuple, Dict, Any
from datetime import datetime

import numpy as np
import soundfile as sf
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from config import (
    SERVER_CFG, PATH_CFG, SPEAKER_CFG, AI_CFG, SAMPLE_RATE,
    SERVER_HOST, SERVER_PORT, ORPHAN_TIMEOUT_SECONDS,
    log_info, log_warning, log_error, logger
)
from utils import (
    ensure_folders, resolve_speaker_alias, generate_new_speaker_id,
    update_alias, get_speaker_alias, load_speaker_embeddings,
    save_speaker_embeddings
)
from asr import load_asr_model, load_speaker_model
import asr
from ai_service import (
    check_topic_boundary_ollama, generate_summary_claude,
    generate_question_hint, should_cut_by_queue_fill
)
import session as session_module
from session import (
    ClientSession, PerformanceMetrics, callback_registry,
    orphaned_session_lock, save_session_files, orphaned_session_cleanup_worker
)


# ================== FastAPI App ==================
app = FastAPI()

# ================== Global State ==================
current_websocket: Optional[WebSocket] = None
current_client_session: Optional[ClientSession] = None

# 总结任务控制
summarization_lock = asyncio.Lock()


# ================== Summarization Workers ==================

async def summarization_worker(session: ClientSession) -> None:
    """Background worker for automatic topic boundary detection and summarization.

    Runs continuously while session.summary_enabled is True. Monitors the sentence queue
    and triggers boundary detection at regular intervals. Generates summaries when:
    1. Topic boundary detected with sufficient confidence
    2. Queue reaches force threshold (prevents unbounded growth)

    Args:
        session: ClientSession instance to monitor and summarize.

    Note:
        - Checks queue every 1 second
        - Uses summarization_lock to prevent concurrent summary generation
        - Respects AI_CFG thresholds (min_length, check_interval, force_threshold)
        - Runs until session.summary_enabled becomes False
    """
    log_info("summarization_worker_started")
    
    while session.summary_enabled:
        await asyncio.sleep(1)
        
        if len(session.asr_deque) == 0:
            continue
        
        if summarization_lock.locked():
            continue
        
        async with summarization_lock:
            try:
                if len(session.asr_deque) >= AI_CFG.summary_force_threshold:
                    log_warning("force_summary_threshold_reached", 
                               queue_length=len(session.asr_deque))
                    await force_generate_summary(session)
                
                elif len(session.asr_deque) >= AI_CFG.summary_min_length and \
                     len(session.asr_deque) % AI_CFG.summary_check_interval == 0 and \
                     len(session.asr_deque) != session.last_checked_queue_length:
                    # 只有当队列长度发生变化且满足检查条件时才触发,避免重复调用
                    log_info("boundary_check_triggered", queue_length=len(session.asr_deque))
                    
                    # 记录本次检查的队列长度
                    session.last_checked_queue_length = len(session.asr_deque)
                    
                    sentences = list(session.asr_deque)
                    boundary_start = time.time()
                    boundary, confidence = await check_topic_boundary_ollama(
                        sentences,
                        session.summary_list,
                        session.lecture_context,
                        session.language
                    )
                    session.performance.record_boundary_time(time.time() - boundary_start)

                    if (boundary is not None) and \
                       should_cut_by_queue_fill(confidence, len(session.asr_deque), AI_CFG.summary_force_threshold):
                        log_info("boundary_detected", boundary=boundary, confidence=confidence)
                        await generate_and_send_summary(session, boundary)
                        # 生成总结后队列被清空或缩短,重置检查标记
                        session.last_checked_queue_length = 0
                    else:
                        log_info("no_split_decision", boundary=boundary, confidence=confidence, 
                                queue=len(session.asr_deque))
            
            except Exception as e:
                log_error("summarization_worker_error", error=str(e))


async def force_generate_summary(session: ClientSession) -> None:
    """强制生成总结"""
    if len(session.asr_deque) == 0:
        return
    
    log_info("force_summary_all", count=len(session.asr_deque))

    sentences = list(session.asr_deque)
    summary = await generate_summary_claude(
        sentences,
        session.summary_list,
        session.lecture_context,
        session.language
    )
    
    summary_item = {
        "summary": summary,
        "timestamp": time.time(),
        "sentence_count": len(sentences),
        "index": len(session.summary_list)
    }
    session.summary_list.append(summary_item)
    
    if session.websocket:
        try:
            await session.websocket.send_json({
                "type": "summary",
                "summary": summary,
                "timestamp": summary_item['timestamp'],
                "sentence_count": summary_item['sentence_count'],
                "index": summary_item['index']
            })
            session.last_sent_summary_index = summary_item['index']
        except Exception as e:
            log_warning("summary_send_failed", 
                       index=summary_item['index'],
                       error=str(e))

    session.asr_deque.clear()
    session.performance.record_summary_remaining(len(session.asr_deque))
    log_info("force_summary_complete")


async def generate_and_send_summary(session: ClientSession, boundary_index: int) -> None:
    """生成并发送段落总结"""
    if boundary_index <= 0 or boundary_index > len(session.asr_deque):
        log_error("invalid_boundary_index", index=boundary_index)
        return
    
    sentences = [session.asr_deque[i] for i in range(boundary_index)]
    summary = await generate_summary_claude(
        sentences,
        session.summary_list,
        session.lecture_context,
        session.language
    )
    
    summary_item = {
        "summary": summary,
        "timestamp": time.time(),
        "sentence_count": len(sentences),
        "index": len(session.summary_list)
    }
    session.summary_list.append(summary_item)
    
    if session.websocket:
        try:
            await session.websocket.send_json({
                "type": "summary",
                "summary": summary,
                "timestamp": summary_item['timestamp'],
                "sentence_count": summary_item['sentence_count'],
                "index": summary_item['index']
            })
            session.last_sent_summary_index = summary_item['index']
        except Exception as e:
            log_warning("summary_send_failed",
                       index=summary_item['index'],
                       error=str(e))
    
    for _ in range(boundary_index):
        session.asr_deque.popleft()

    session.performance.record_summary_remaining(len(session.asr_deque))
    log_info("paragraph_summary_complete", summarized=boundary_index, remaining=len(session.asr_deque))


async def finalize_session_summary(session: ClientSession) -> None:
    """结束会话时，对剩余内容生成总结"""
    if len(session.asr_deque) == 0:
        log_info("no_remaining_content")
        return
    
    log_info("generating_final_summary", remaining_count=len(session.asr_deque))

    sentences = list(session.asr_deque)
    summary = await generate_summary_claude(
        sentences,
        session.summary_list,
        session.lecture_context,
        session.language
    )
    
    summary_item = {
        "summary": summary,
        "timestamp": time.time(),
        "sentence_count": len(sentences),
        "index": len(session.summary_list)
    }
    session.summary_list.append(summary_item)
    
    if session.websocket:
        try:
            await session.websocket.send_json({
                "type": "summary",
                "summary": summary,
                "timestamp": summary_item['timestamp'],
                "sentence_count": summary_item['sentence_count'],
                "index": summary_item['index']
            })
            session.last_sent_summary_index = summary_item['index']
        except Exception as e:
            log_warning("summary_send_failed",
                       index=summary_item['index'],
                       error=str(e))

    session.asr_deque.clear()
    session.performance.record_summary_remaining(len(session.asr_deque))
    log_info("final_summary_complete")




# ================== Question Hint Functions ==================

async def generate_and_send_hint(session: ClientSession, websocket: WebSocket) -> None:
    """生成并发送 Question Hint（异步）"""
    try:
        request_time = session.hint_request_time
        hint = await generate_question_hint(session)

        if request_time is not None:
            session.performance.record_hint_wait(time.time() - request_time)

        await websocket.send_json({
            "type": "question_hint",
            "content": hint,
            "timestamp": time.time()
        })

        log_info("question_hint_sent")

    except Exception as e:
        log_error("hint_generation_failed", error=str(e))
        try:
            await websocket.send_json({
                "type": "question_hint",
                "content": f"⚠️ Error: {str(e)}",
                "timestamp": time.time()
            })
        except:
            pass
    finally:
        session.hint_request_time = None


async def delayed_hint_check(session: ClientSession, websocket: WebSocket) -> None:
    """1秒后兜底检查（如果 ASR 没有触发）"""
    await asyncio.sleep(1.0)
    
    if session.need_hint:
        log_info("delayed_hint_triggered")
        session.need_hint = False
        await generate_and_send_hint(session, websocket)



# ================== Session & Speaker Handlers ==================
async def handle_begin_session(session: ClientSession, speaker: Optional[str], summary: bool, context: Optional[str] = None) -> Dict[str, Any]:
    """处理 begin_session"""
    session.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session.session_folder = os.path.join(PATH_CFG.session_history_folder, session.session_id)
    os.makedirs(os.path.join(session.session_folder, "audio"), exist_ok=True)
    
    text_folder = os.path.join(session.session_folder, "text")
    os.makedirs(text_folder, exist_ok=True)
    
    session.session_start_time = datetime.now().isoformat()
    session.summary_enabled = summary
    
    session.lecture_context = context
    if context:
        context_path = os.path.join(text_folder, "context.txt")
        try:
            with open(context_path, 'w', encoding='utf-8') as f:
                f.write(context)
            log_info("lecture_context_saved", length=len(context))
        except Exception as e:
            log_error("save_context_failed", error=str(e))
    
    session.asr_deque.clear()
    session.summary_list.clear()
    session.asr_index_counter = 0
    session.vad_processor.reset()
    session.audio_buffer.clear()

    session.performance = PerformanceMetrics()

    session.voiceprint_embeddings.clear()
    session.speaker_id = None
    
    speaker_alias = None
    sample_count = 0
    if speaker:
        speaker_id = resolve_speaker_alias(speaker)
        if load_speaker_embeddings(speaker_id, session):
            session.speaker_id = speaker_id
            speaker_alias = get_speaker_alias(speaker_id)
            sample_count = len(session.voiceprint_embeddings)
            log_info("speaker_loaded", speaker_id=speaker_id, alias=speaker_alias)
        else:
            return {
                "type": "session_response",
                "status": "error",
                "error": f"Speaker '{speaker}' not found"
            }
    
    transcript_path = os.path.join(text_folder, "transcript.txt")
    try:
        with open(transcript_path, 'w', encoding='utf-8') as f:
            f.write(f"会话开始时间: {session.session_start_time}\n")
            f.write(f"Session ID: {session.session_id}\n")
            f.write(f"Speaker: {session.speaker_id or 'None'}\n")
            f.write(f"总结功能: {'启用' if summary else '禁用'}\n")
            if context:
                f.write(f"讲座背景: 已提供（{len(context)}字符）\n")
            f.write("=" * 60 + "\n\n")
    except Exception as e:
        log_error("create_transcript_failed", error=str(e))
    
    log_info("session_started", 
            session_id=session.session_id, 
            summary=summary,
            has_context=bool(context))
    
    if summary:
        asyncio.create_task(summarization_worker(session))
    
    return {
        "type": "session_response",
        "status": "success",
        "operation": "begin",
        "session_id": session.session_id,
        "speaker_id": session.speaker_id,
        "speaker_alias": speaker_alias,
        "sample_count": sample_count,
        "summary_enabled": session.summary_enabled
    }

async def handle_list_speaker() -> Dict[str, Any]:
    """处理 list_speaker"""
    speakers = []
    for entry in os.listdir(PATH_CFG.voiceprints_folder):
        entry_path = os.path.join(PATH_CFG.voiceprints_folder, entry)
        if entry.startswith("speaker_") and os.path.isdir(entry_path):
            emb_path = os.path.join(entry_path, "embeddings.npy")
            if os.path.exists(emb_path):
                embeddings = np.load(emb_path)
                alias = get_speaker_alias(entry)
                
                speakers.append({
                    "speaker_id": entry,
                    "alias": alias,
                    "sample_count": len(embeddings)
                })
    
    return {
        "type": "speaker_list",
        "speakers": speakers
    }

async def handle_load_speaker(session: ClientSession, speaker: str) -> Dict[str, Any]:
    """处理 load_speaker"""
    speaker_id = resolve_speaker_alias(speaker)
    
    if load_speaker_embeddings(speaker_id, session):
        session.speaker_id = speaker_id
        speaker_alias = get_speaker_alias(speaker_id)
        
        return {
            "type": "voiceprint_response",
            "status": "success",
            "operation": "load",
            "speaker_id": session.speaker_id,
            "speaker_alias": speaker_alias,
            "sample_count": len(session.voiceprint_embeddings)
        }
    else:
        return {
            "type": "voiceprint_response",
            "status": "error",
            "error": f"Speaker '{speaker}' not found"
        }

async def handle_clear_speaker(session: ClientSession) -> Dict[str, Any]:
    """处理 clear_speaker"""
    session.speaker_id = None
    session.voiceprint_embeddings.clear()
    
    log_info("speaker_cleared")
    
    return {
        "type": "voiceprint_response",
        "status": "success",
        "operation": "clear",
        "speaker_id": None
    }

async def handle_add_voicesample_by_audio(session: ClientSession, audio: np.ndarray) -> Dict[str, Any]:
    """处理 add_voicesample_by_audio（输入 int16）"""
    try:
        audio_float32 = audio.astype(np.float32) / 32768.0

        embedding = asr.speaker_verifier.extract_embedding(audio_float32)
        
        if session.speaker_id is None:
            session.speaker_id = "tmp"
            session.voiceprint_embeddings = []
        
        if len(session.voiceprint_embeddings) >= SPEAKER_CFG.max_voiceprint_samples:
            session.voiceprint_embeddings.pop(0)
        
        session.voiceprint_embeddings.append(embedding)
        
        log_info("voicesample_added", 
                speaker_id=session.speaker_id, 
                count=len(session.voiceprint_embeddings))  
        
        return {
            "type": "voiceprint_response",
            "status": "success",
            "operation": "add_sample",
            "speaker_id": session.speaker_id,
            "sample_count": len(session.voiceprint_embeddings)
        }
    except Exception as e:
        log_error("voicesample_processing_error", error=str(e)) 
        raise

async def handle_add_voicesample_by_index(session: ClientSession, audio_index: int) -> Dict[str, Any]:
    """处理 add_voicesample_by_index"""
    audio_path = os.path.join(session.session_folder, "audio", f"{audio_index}.wav")
    if not os.path.exists(audio_path):
        return {
            "type": "voiceprint_response",
            "status": "error",
            "error": f"Audio index {audio_index} not found"
        }
    
    audio, sr = sf.read(audio_path)

    embedding = asr.speaker_verifier.extract_embedding(audio)
    
    if session.speaker_id is None:
        session.speaker_id = "tmp"
        session.voiceprint_embeddings = []
    
    if len(session.voiceprint_embeddings) >= SPEAKER_CFG.max_voiceprint_samples:
        session.voiceprint_embeddings.pop(0)
    
    session.voiceprint_embeddings.append(embedding)
    
    log_info("voicesample_added_by_index", audio_index=audio_index, 
            speaker_id=session.speaker_id, count=len(session.voiceprint_embeddings))
    
    return {
        "type": "voiceprint_response",
        "status": "success",
        "operation": "add_sample",
        "speaker_id": session.speaker_id,
        "sample_count": len(session.voiceprint_embeddings)
    }

async def handle_save_voiceprint(session: ClientSession, alias: Optional[str]) -> Dict[str, Any]:
    """处理 save_voiceprint"""
    if len(session.voiceprint_embeddings) == 0:
        return {
            "type": "voiceprint_response",
            "status": "error",
            "error": "No voiceprint to save"
        }
    
    if session.speaker_id == "tmp" or session.speaker_id is None:
        speaker_id = generate_new_speaker_id()
        is_new = True
    else:
        speaker_id = session.speaker_id
        is_new = False
    
    if not save_speaker_embeddings(speaker_id, session.voiceprint_embeddings):
        return {
            "type": "voiceprint_response",
            "status": "error",
            "error": "Failed to save embeddings"
        }
    
    if alias:
        update_alias(alias, speaker_id)
    
    session.speaker_id = speaker_id
    
    log_info("voiceprint_saved", speaker_id=speaker_id, alias=alias, is_new=is_new)
    
    return {
        "type": "voiceprint_response",
        "status": "success",
        "operation": "save",
        "speaker_id": speaker_id,
        "alias": alias,
        "sample_count": len(session.voiceprint_embeddings),
        "is_new": is_new
    }

async def handle_end_session(session: ClientSession) -> Dict[str, Any]:
    """处理 end_session"""
    log_info("session_ending")
    
    if session.summary_enabled and len(session.asr_deque) > 0:
        await finalize_session_summary(session)
    
    save_session_files(session)
    
    session.summary_enabled = False
    
    log_info("session_ended")
    
    return {
        "type": "session_response",
        "status": "success",
        "operation": "end",
        "session_id": session.session_id,
        "transcript_count": session.asr_index_counter,
        "summary_count": len(session.summary_list)
    }

async def handle_resume_session(session: ClientSession, websocket: WebSocket) -> Dict[str, Any]:
    """处理 resume_session - 重新绑定websocket并补发summaries"""
    # 注意：这个函数被调用时，调用者已经持有 orphaned_session_lock
    # 所以这里不能再次获取锁
    
    log_info("resuming_session", session_id=session.session_id)
    
    session.websocket = websocket

    if session.session_folder:
        context_path = os.path.join(session.session_folder, "text", "context.txt")
        if os.path.exists(context_path):
            try:
                with open(context_path, 'r', encoding='utf-8') as f:
                    session.lecture_context = f.read()
                log_info("lecture_context_loaded", length=len(session.lecture_context))
            except Exception as e:
                log_error("load_context_failed", error=str(e))
    
    unsent_summaries = []
    for summary_item in session.summary_list:
        if summary_item['index'] > session.last_sent_summary_index:
            unsent_summaries.append(summary_item)
    
    log_info("resending_summaries", count=len(unsent_summaries))
    
    for summary_item in unsent_summaries:
        try:
            await websocket.send_json({
                "type": "summary",
                "summary": summary_item['summary'],
                "timestamp": summary_item['timestamp'],
                "sentence_count": summary_item['sentence_count'],
                "index": summary_item['index']
            })
            session.last_sent_summary_index = summary_item['index']
        except Exception as e:
            log_warning("summary_resend_failed",
                       index=summary_item['index'],
                       error=str(e))
    
    return {
        "type": "session_response",
        "status": "success",
        "operation": "resume",
        "session_id": session.session_id,
        "resent_summaries": len(unsent_summaries),
        "transcript_count": session.asr_index_counter,
        "summary_count": len(session.summary_list),
        "summary_enabled": session.summary_enabled
    }



# ================== WebSocket Functions ==================

def decode_audio(data: bytes) -> Tuple[Optional[dict], Optional[np.ndarray], Optional[str]]:
    """解码二进制音频消息（返回 int16 数组）"""
    try:
        if len(data) < 4:
            return None, None, "消息过短"
        
        header_length = struct.unpack('<I', data[:4])[0]
        
        if header_length > 10240:
            return None, None, "Header过大"
        
        if len(data) < 4 + header_length:
            return None, None, "数据不完整"
        
        header_bytes = data[4:4+header_length]
        header = json.loads(header_bytes.decode('utf-8'))
        
        audio_bytes = data[4+header_length:]
        if len(audio_bytes) > 0:
            audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        else:
            audio_int16 = np.array([], dtype=np.int16)
        
        return header, audio_int16, None
        
    except json.JSONDecodeError as e:
        return None, None, f"JSON解码失败: {str(e)}"
    except Exception as e:
        return None, None, f"解码异常: {str(e)}"

# ================== WebSocket 辅助函数（重构后）==================

async def handle_websocket_connect(websocket: WebSocket) -> None:
    """
    处理WebSocket连接建立逻辑
    发送session状态并处理旧连接，返回None等待用户决定begin或resume
    """
    global current_websocket

    log_info("websocket_connected", client=str(websocket.client))

    # 检查是否有orphaned session
    async with orphaned_session_lock:
        has_orphaned = session_module.orphaned_session is not None
        orphaned_info = None

        if has_orphaned:
            orphaned_info = {
                "has_active_session": True,
                "session_id": session_module.orphaned_session.session_id,
                "session_start_time": session_module.orphaned_session.session_start_time,
                "transcript_count": session_module.orphaned_session.asr_index_counter,
                "summary_count": len(session_module.orphaned_session.summary_list),
                "summary_enabled": session_module.orphaned_session.summary_enabled,
                "speaker_id": session_module.orphaned_session.speaker_id,
                "disconnected_seconds": time.time() - session_module.last_disconnect_time if session_module.last_disconnect_time else 0
            }
    
    # 发送session状态
    if orphaned_info:
        await websocket.send_json({
            "type": "session_status",
            **orphaned_info
        })
    else:
        await websocket.send_json({
            "type": "session_status",
            "has_active_session": False
        })
    
    # 踢掉旧连接
    if current_websocket is not None:
        try:
            await current_websocket.close(code=1000, reason="New client connected")
            log_warning("old_client_kicked")
        except:
            pass
    
    current_websocket = websocket


async def start_heartbeat(websocket: WebSocket) -> asyncio.Task:
    """启动心跳任务"""
    async def heartbeat():
        try:
            while True:
                await asyncio.sleep(30)
                await websocket.send_json({"type": "ping", "timestamp": time.time()})
        except:
            pass
    
    task = asyncio.create_task(heartbeat())
    log_info("heartbeat_started")
    return task


def decode_websocket_message(message: dict) -> Tuple[Optional[dict], Optional[np.ndarray], Optional[str]]:
    """
    解码WebSocket消息（统一处理Chrome/Firefox）
    返回: (header, audio_int16, error_msg)
    """
    log_info("raw_message_received", 
            keys=list(message.keys()),
            has_bytes='bytes' in message,
            has_text='text' in message,
            msg_type=message.get('type'),
            bytes_len=len(message['bytes']) if 'bytes' in message else 0,
            text_preview=message.get('text', '')[:50] if 'text' in message else None)
    
    if 'bytes' in message:
        data = message['bytes']
    elif 'text' in message:
        error = f"Received text instead of binary: {message['text'][:50]}"
        log_warning("received_text_instead_of_binary", preview=message['text'][:50])
        return None, None, error
    else:
        error = f"Unknown message type, keys: {list(message.keys())}"
        log_warning("unknown_message_keys", keys=list(message.keys()))
        return None, None, error
    
    # 解码二进制数据
    return decode_audio(data)


async def route_message(
    websocket: WebSocket,
    session: Optional[ClientSession],
    header: Dict[str, Any],
    audio_int16: Optional[np.ndarray]
) -> Tuple[Optional[ClientSession], bool]:
    """
    路由并处理消息
    返回: (updated_session, should_continue)
    """
    request_type = header.get('type')
    
    if request_type is None:
        await websocket.send_json({
            "type": "error",
            "status": "error",
            "error": "Missing 'type' field in request header",
            "timestamp": time.time()
        })
        return session, True
    
    log_info("request_received", 
            type=request_type, 
            has_audio=len(audio_int16) > 0 if audio_int16 is not None else False,
            audio_len=len(audio_int16) if audio_int16 is not None else 0)
    
    # Pong处理
    if request_type == 'pong':
        return session, True
    
    if request_type == 'question_hint':
        if session is None:
            await websocket.send_json({
                "type": "error",
                "error": "No active session"
            })
        else:
            log_info("question_hint_requested")
            session.need_hint = True
            session.hint_request_time = time.time()
            asyncio.create_task(delayed_hint_check(session, websocket))
        return session, True
    
    # Resume session处理
    if request_type == 'resume_session':
        global current_client_session

        async with orphaned_session_lock:
            if session_module.orphaned_session:
                result = await handle_resume_session(session_module.orphaned_session, websocket)
                session = session_module.orphaned_session
                current_client_session = session

                session_module.orphaned_session = None
                session_module.last_disconnect_time = None

                await websocket.send_json(result)
            else:
                await websocket.send_json({
                    "type": "session_response",
                    "status": "error",
                    "error": "No session to resume"
                })
        return session, True
    
    # 无session时的处理
    if session is None:
        if request_type == 'begin_session':
            speaker = header.get('speaker')
            summary = header.get('summary', False)
            context = header.get('context')
            
            session = ClientSession(websocket)
            current_client_session = session
            
            result = await handle_begin_session(session, speaker, summary, context)
            await websocket.send_json(result)
            
            if result.get("status") != "success":
                session = None
                current_client_session = None
        
        elif request_type == 'list_speaker':
            result = await handle_list_speaker()
            await websocket.send_json(result)
        
        else:
            await websocket.send_json({
                "type": "error",
                "status": "error",
                "error": "No active session. Please begin or resume a session first."
            })
        return session, True
    
    # 有session时的消息处理
    if request_type == 'audio_chunk':
        if audio_int16 is not None and len(audio_int16) > 0:
            language = header.get('language', 'auto')
            result = await session.process_audio_chunk(audio_int16, language)
            if result:
                await websocket.send_json(result)
        else:
            log_warning("audio_chunk_empty")
    
    elif request_type == 'begin_session':
        await websocket.send_json({
            "type": "session_response",
            "status": "error",
            "error": "Session already active. End current session first."
        })
    
    elif request_type == 'list_speaker':
        result = await handle_list_speaker()
        await websocket.send_json(result)
    
    elif request_type == 'load_speaker':
        speaker = header.get('speaker')
        result = await handle_load_speaker(session, speaker)
        await websocket.send_json(result)
    
    elif request_type == 'clear_speaker':
        result = await handle_clear_speaker(session)
        await websocket.send_json(result)
    
    elif request_type == 'add_voicesample_by_audio':
        log_info("add_voicesample_request", 
                has_audio=audio_int16 is not None,
                audio_type=type(audio_int16).__name__,
                audio_len=len(audio_int16) if audio_int16 is not None else 0)
        
        if audio_int16 is not None and len(audio_int16) > 0:
            try:
                result = await handle_add_voicesample_by_audio(session, audio_int16)
                await websocket.send_json(result)
            except Exception as e:
                log_error("add_voicesample_failed", 
                         error=str(e), 
                         error_type=type(e).__name__,
                         audio_shape=audio_int16.shape if hasattr(audio_int16, 'shape') else None)
                await websocket.send_json({
                    "type": "voiceprint_response",
                    "status": "error",
                    "error": f"Failed to add voice sample: {str(e)}"
                })
        else:
            log_warning("add_voicesample_no_audio")
            await websocket.send_json({
                "type": "voiceprint_response",
                "status": "error",
                "error": "No audio data in request"
            })
    
    elif request_type == 'add_voicesample_by_index':
        audio_index = header.get('audio_index')
        result = await handle_add_voicesample_by_index(session, audio_index)
        await websocket.send_json(result)
    
    elif request_type == 'save_voiceprint':
        alias = header.get('alias')
        result = await handle_save_voiceprint(session, alias)
        await websocket.send_json(result)
    
    elif request_type == 'end_session':
        result = await handle_end_session(session)
        await websocket.send_json(result)
        
        session = None
        current_client_session = None
    
    else:
        await websocket.send_json({
            "type": "error",
            "status": "error",
            "error": f"未知的请求类型: {request_type}"
        })
    
    return session, True


async def handle_disconnect_cleanup(session: Optional[ClientSession]) -> None:
    """处理断开时的清理工作"""
    global current_websocket

    current_websocket = None

    if session and session.session_id:
        log_info("processing_disconnect", session_id=session.session_id)

        # 发送静音帧以触发VAD完成当前句子
        silence = np.zeros(SAMPLE_RATE, dtype=np.int16)
        chunk_size = 3840

        for i in range(0, len(silence), chunk_size):
            chunk = silence[i:i+chunk_size]
            if len(chunk) < chunk_size:
                chunk = np.pad(chunk, (0, chunk_size - len(chunk)), 'constant')

            try:
                result = await session.process_audio_chunk(chunk, "auto")
                if result:
                    log_info("forced_transcription_on_disconnect",
                            text_preview=result.get('text', '')[:50])
            except Exception as e:
                log_warning("silence_frame_processing_error", error=str(e))

        # 保存为orphaned session
        async with orphaned_session_lock:
            session_module.orphaned_session = session
            session_module.last_disconnect_time = time.time()
        
        log_info("session_orphaned",
                session_id=session.session_id,
                transcript_count=session.asr_index_counter,
                summary_count=len(session.summary_list))


# ================== 主WebSocket端点（重构后）==================

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """Main WebSocket endpoint for real-time audio streaming and bidirectional communication.

    Handles the complete lifecycle of a client connection:
    1. Connection establishment and session initialization/restoration
    2. Message receive loop with routing to appropriate handlers
    3. Heartbeat monitoring to detect disconnections
    4. Graceful cleanup and orphaned session handling on disconnect

    The endpoint enforces single-client policy: only one WebSocket can be active at a time.
    If a new client connects while another is active, the old connection is closed.

    Message Flow:
        - Audio messages: Routed to session.process_audio_chunk()
        - Control messages: Routed to appropriate handlers (begin_session, end_session, etc.)
        - Server responses: Transcriptions, summaries, hints, status updates

    Disconnect Handling:
        - Session becomes orphaned (stored for 1h reconnection window)
        - Background worker cleans up if timeout expires
        - Client can reconnect via resume_session message

    Args:
        websocket: FastAPI WebSocket connection instance.

    Note:
        This is the primary entry point for all client interactions. All other API
        endpoints are auxiliary; real-time processing happens through this WebSocket.
    """
    await websocket.accept()
    
    # 1. 处理连接建立
    session = await handle_websocket_connect(websocket)
    
    # 2. 启动心跳
    heartbeat_task = await start_heartbeat(websocket)
    
    try:
        # 3. 消息处理循环
        while True:
            message = await websocket.receive()
            
            # 3.1 检测断开消息（修复Bug）
            if message.get('type') == 'websocket.disconnect':
                log_info("websocket_disconnect_detected", 
                        code=message.get('code'), 
                        reason=message.get('reason'))
                raise WebSocketDisconnect(
                    code=message.get('code', 1000), 
                    reason=message.get('reason', '')
                )
            
            # 3.2 解码消息
            header, audio_int16, error = decode_websocket_message(message)
            
            if error:
                log_warning("decode_failed", error=error)
                await websocket.send_json({
                    "type": "error",
                    "status": "error",
                    "error": error,
                    "timestamp": time.time()
                })
                continue
            
            # 3.3 路由消息
            session, should_continue = await route_message(
                websocket, session, header, audio_int16
            )
            
            if not should_continue:
                break
    
    except WebSocketDisconnect:
        log_info("websocket_disconnected", client=str(websocket.client))
        await handle_disconnect_cleanup(session)
    
    except json.JSONDecodeError as e:
        log_error("json_decode_error", error=str(e))
        try:
            await websocket.send_json({"type": "error", "error": "Invalid JSON"})
        except:
            pass
    
    except ValueError as e:
        log_error("value_error", error=str(e))
        try:
            await websocket.send_json({"type": "error", "error": str(e)})
        except:
            pass
    
    except Exception as e:
        log_error("websocket_unexpected_error", error=str(e), type=type(e).__name__)
        try:
            await websocket.send_json({"type": "error", "error": "Internal server error"})
        except:
            pass
        
        # 确保即使在异常情况下也执行断开清理
        await handle_disconnect_cleanup(session)
    
    finally:
        # 4. 清理心跳任务
        if not heartbeat_task.done():
            heartbeat_task.cancel()
            try:
                await heartbeat_task
            except (asyncio.CancelledError, Exception):
                pass



# ================== HTTP Route ==================
@app.get("/")
async def serve_frontend() -> HTMLResponse:
    """返回网页前端"""
    html_file_path = os.path.join(os.path.dirname(__file__), "index.html")
    try:
        with open(html_file_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        return HTMLResponse(content=html_content)
    except FileNotFoundError:
        return HTMLResponse(content="<h1>Error: index.html not found</h1>", status_code=404)



# ================== Startup Event ==================
@app.on_event("startup")
async def startup_event() -> None:
    import logging
    logging.getLogger("ServerNG").setLevel(logging.WARNING)
    logging.getLogger("websockets").setLevel(logging.WARNING)

    logger.info("=" * 60)
    logger.info("Live Caption ASR Server - Web Version (Clean Logs)")
    logger.info("=" * 60)

    ensure_folders()

    load_asr_model()
    load_speaker_model()

    # Register callbacks to break circular import
    callback_registry.set_hint_generator(generate_and_send_hint)
    callback_registry.set_session_ender(handle_end_session)
    log_info("callbacks_registered")

    asyncio.create_task(orphaned_session_cleanup_worker())

    logger.info("=" * 60)
    log_info("server_started",
            host=SERVER_HOST,
            port=SERVER_PORT,
            base_folder=PATH_CFG.base_folder,
            speaker_threshold=SPEAKER_CFG.threshold,
            ollama_host=AI_CFG.ollama_host,
            ollama_model=AI_CFG.ollama_model,
            orphan_timeout_hours=ORPHAN_TIMEOUT_SECONDS/3600)
    logger.info(f"网页访问: http://localhost:{SERVER_PORT}/")
    logger.info("=" * 60)



# ================== Main Function ==================
if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host=SERVER_HOST,
        port=SERVER_PORT,
        log_level="info"
    )
