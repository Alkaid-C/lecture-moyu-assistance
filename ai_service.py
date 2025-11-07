"""AI service integration for topic segmentation and summarization.

This module provides high-level interfaces to AI services for lecture processing:
- Ollama: Real-time topic boundary detection with Chain-of-Thought reasoning
- Claude: High-quality paragraph summarization and question hints

The module uses multi-language prompts loaded from prompts.json to support lectures
in different languages. Implements retry logic, error handling, and prompt caching
for efficient API usage.

Key Functions:
    - check_topic_boundary_ollama(): Detect natural topic boundaries using Ollama
    - generate_summary_claude(): Generate paragraph summaries using Claude API
    - generate_question_hint(): Generate question hints for distracted students
    - Helper functions for formatting data for LLM consumption

Example:
    >>> from ai_service import check_topic_boundary_ollama, generate_summary_claude
    >>> # Detect topic boundary
    >>> boundary, confidence = await check_topic_boundary_ollama(
    ...     sentences=sentence_list,
    ...     context=previous_summaries,
    ...     language="zh"
    ... )
    >>> # Generate summary if boundary detected
    >>> if boundary:
    ...     summary = await generate_summary_claude(
    ...         sentences=sentence_list[:boundary],
    ...         context=previous_summaries,
    ...         language="zh"
    ...     )
"""

from __future__ import annotations
import asyncio
import json
from typing import List, Dict, Optional, Tuple, TYPE_CHECKING

import httpx
import json_repair

from config import (
    AI_CFG, PROMPTS, map_language_code,
    log_info, log_warning, log_error
)

if TYPE_CHECKING:
    from session import ClientSession


# ================== AI总结模块 ==================

def format_sentences_for_llm(sentences: List[Dict]) -> str:
    """Format sentence list for LLM consumption.

    Converts sentence dictionaries into a numbered, speaker-tagged format that's
    easy for LLMs to parse and understand. Distinguishes between main speaker
    (lecturer) and audience members.

    Args:
        sentences: List of sentence dictionaries, each containing:
            - 'speaker' (str): "Major_Speaker" or "Other_Speaker"
            - 'text' (str): Transcribed text

    Returns:
        str: Formatted text with numbered sentences and speaker tags.
            Example: '1. [Speaker] "Today we discuss AI"\n2. [Audience] "What is AI?"'

    Example:
        >>> sentences = [
        ...     {'speaker': 'Major_Speaker', 'text': 'Welcome to class'},
        ...     {'speaker': 'Other_Speaker', 'text': 'Thank you professor'}
        ... ]
        >>> print(format_sentences_for_llm(sentences))
        1. [Speaker] "Welcome to class"
        2. [Audience] "Thank you professor"
    """
    lines = []
    for i, item in enumerate(sentences, 1):
        speaker_tag = "[Speaker]" if item['speaker'] == "Major_Speaker" else "[Audience]"
        text = str(item['text']).replace("\n", " ").strip()
        lines.append(f"{i}. {speaker_tag} \"{text}\"")
    return "\n".join(lines)

def format_context_for_llm(summaries: List[Dict]) -> str:
    """Format previous summaries as context for LLM.

    Converts a list of paragraph summaries into a numbered format that provides
    historical context for subsequent summarization or boundary detection.

    Args:
        summaries: List of summary dictionaries, each containing:
            - 'summary' (str): Summary text for a previous paragraph

    Returns:
        str: Formatted context text with numbered paragraphs.
            Returns "(no previous paragraph summaries)" if empty.

    Example:
        >>> summaries = [
        ...     {'summary': 'Introduction to the course'},
        ...     {'summary': 'Overview of key concepts'}
        ... ]
        >>> print(format_context_for_llm(summaries))
        Paragraph 1: Introduction to the course
        Paragraph 2: Overview of key concepts
    """
    if not summaries:
        return "(no previous paragraph summaries)"
    lines = []
    for i, item in enumerate(summaries, 1):
        s = str(item.get('summary', '')).replace("\n", " ").strip()
        lines.append(f"Paragraph {i}: {s}")
    return "\n".join(lines)

def should_cut_by_queue_fill(confidence: str, current_len: int, max_queue_size: int) -> bool:
    """Determine if summarization should proceed based on confidence and queue fullness.

    Implements a discrete threshold strategy: as the sentence queue fills up, accept
    lower confidence boundaries to avoid queue overflow and maintain system responsiveness.

    Args:
        confidence: Boundary confidence level ("high", "mid", or "low").
        current_len: Current number of sentences in the queue.
        max_queue_size: Maximum queue capacity before forced summarization.

    Returns:
        bool: True if summarization should proceed, False to wait for more sentences.

    Threshold Strategy:
        - < 70% full: Only accept "high" confidence boundaries
        - 70-90% full: Accept "high" or "mid" confidence
        - > 90% full: Accept any confidence level

    Example:
        >>> should_cut_by_queue_fill("high", 30, 100)  # 30% full
        True
        >>> should_cut_by_queue_fill("mid", 30, 100)   # 30% full
        False
        >>> should_cut_by_queue_fill("mid", 75, 100)   # 75% full
        True
    """
    if max_queue_size <= 0:
        return confidence == "high"

    ratio = current_len / max_queue_size
    c = confidence.lower()

    if ratio < 0.7:
        return c == "high"
    elif ratio < 0.9:
        return c in {"high", "mid"}
    else:
        return c in {"high", "mid", "low"}



async def check_topic_boundary_ollama(
    sentences: List[Dict],
    context: List[Dict],
    lecture_context: Optional[str] = None,
    language: str = "auto"
) -> Tuple[Optional[int], str]:
    """
    Single-stage boundary detection leveraging model's native CoT capabilities

    Args:
        sentences: List of sentence dictionaries
        context: List of previous summaries
        lecture_context: Optional background info about the lecture
        language: Language code for prompt selection

    Returns:
        (boundary, confidence) where:
        - boundary: Integer position (1 to N) or None
        - confidence: 'high', 'mid', or 'low'
    """

    N = len(sentences)
    context_str = format_context_for_llm(context)
    sentences_str = format_sentences_for_llm(sentences)

    # Load prompts based on language
    try:
        lang_key = map_language_code(language)
        log_info("prompt_loading", language=language, lang_key=lang_key, available_keys=list(PROMPTS.keys()))

        if lang_key not in PROMPTS:
            log_error("language_key_not_found", lang_key=lang_key, available=list(PROMPTS.keys()))
            return None, "low"

        boundary_prompts = PROMPTS[lang_key]["boundary_detect"]

        system_msg = boundary_prompts["system_instruction"]

        if lecture_context:
            system_msg += boundary_prompts["lecture_context_template"].format(lecture_context=lecture_context)
    except KeyError as e:
        log_error("prompt_key_error", error=str(e), lang_key=lang_key,
                 prompts_structure=str(PROMPTS)[:500])
        return None, "low"
    except Exception as e:
        log_error("prompt_construction_error", error=str(e), error_type=type(e).__name__)
        return None, "low"

    try:
        user_msg = boundary_prompts["user_prompt_template"].format(
            context_str=context_str,
            N=N,
            sentences_str=sentences_str
        )
    except KeyError as e:
        log_error("user_prompt_key_error", error=str(e),
                 boundary_prompts_keys=list(boundary_prompts.keys()))
        return None, "low"
    except Exception as e:
        log_error("user_prompt_format_error", error=str(e), error_type=type(e).__name__)
        return None, "low"
    
    try:
        async with httpx.AsyncClient(timeout=40.0) as client:
            resp = await client.post(
                f"{AI_CFG.ollama_host}/api/generate",
                json={
                    "model": AI_CFG.ollama_model,  # Use configured model
                    "system": system_msg,
                    "prompt": user_msg,
                    "options": {
                        "temperature": 0.1,  # Low for consistent decisions
                        "num_ctx": 16384,    # Large context window
                        "num_predict": 2048   # Enough for JSON + reasoning
                    },
                    "stream": False
                }
            )
        
        if resp.status_code != 200:
            log_warning("ollama_http_error", status=resp.status_code, text=resp.text[:200])
            return None, "low"
        
        result = resp.json()
        
        # Some models (like gpt-oss) return 'thinking' field with CoT reasoning
        # This is optional and can be logged for debugging
        raw_response = result.get("response", "").strip()
        thinking = result.get("thinking", "")  # May or may not exist
        
        if not raw_response:
            log_warning("ollama_empty_response")
            return None, "low"
        
        # Optional: Log thinking for debugging (if present)
        if thinking:
            log_info("model_thinking", thinking_preview=thinking[:200])
        
        # Parse the JSON response
        try:
            parsed = json_repair.repair_json(json_str=raw_response, return_objects=True, ensure_ascii=False)
        except (json.JSONDecodeError, ValueError, KeyError, TypeError, AttributeError) as e:
            log_warning("json_parse_failed",
                       error=str(e),
                       error_type=type(e).__name__,
                       raw=raw_response[:500])
            return None, "low"
        except Exception as e:
            log_error("json_repair_unexpected_error",
                     error=str(e),
                     error_type=type(e).__name__,
                     raw=raw_response[:500])
            return None, "low"
        
        # Extract and validate
        b = parsed.get("boundary")
        c = parsed.get("confidence", "low")
        reasoning = parsed.get("reasoning", "")
        
        # Validation
        if b is not None:
            if not (isinstance(b, int) and 1 <= b <= N):
                log_warning("invalid_boundary", boundary=b, valid_range=f"1-{N}")
                b = None
        
        if c not in {"high", "mid", "low"}:
            log_warning("invalid_confidence", confidence=c)
            c = "low"
        
        log_info(
            "boundary_decision",
            boundary=b,
            confidence=c,
            reasoning=reasoning[:100]
        )
        
        return b, c
        
    except httpx.TimeoutException:
        log_error("ollama_timeout")
        return None, "low"
    except httpx.RequestError as e:
        log_error("ollama_request_error", error=str(e))
        return None, "low"
    except Exception as e:
        log_error("ollama_unexpected_error", error=str(e))
        return None, "low"



async def generate_summary_claude(sentences: List[Dict], context: List[Dict], lecture_context: Optional[str] = None, language: str = "auto") -> str:
    """Generate concise paragraph summary using Claude API.

    Generates a 2-3 sentence summary of a paragraph (topic block) using Claude Sonnet 4.5.
    Implements prompt caching (1h TTL) to reduce API costs for system instructions and
    historical context. Uses retry logic with exponential backoff for reliability.

    Args:
        sentences: List of sentence dictionaries to summarize, each containing:
            - 'speaker' (str): "Major_Speaker" or "Other_Speaker"
            - 'text' (str): Transcribed text
        context: List of previous summary dictionaries for coherence, each containing:
            - 'summary' (str): Previous paragraph summary
        lecture_context: Optional lecture title/topic for better contextual understanding.
        language: Language code for prompt selection ("auto", "en", "zh", "ja", etc.).

    Returns:
        str: Concise 2-3 sentence summary, or "[总结生成失败]" if all retries failed.

    Example:
        >>> sentences = [
        ...     {'speaker': 'Major_Speaker', 'text': 'Quantum mechanics studies particles'},
        ...     {'speaker': 'Major_Speaker', 'text': 'Wave-particle duality is fundamental'}
        ... ]
        >>> summary = await generate_summary_claude(sentences, [], language="en")
        >>> print(summary)
        'The professor introduced quantum mechanics, emphasizing wave-particle duality as a fundamental concept.'

    Note:
        - Uses prompt caching for system instructions and context (saves tokens on repeated calls)
        - Implements 3 retry attempts with exponential backoff (3s, 6s, 12s)
        - Logs cache hit statistics for monitoring cost savings
        - Returns error message instead of raising exceptions for graceful degradation
    """
    import anthropic

    context_str = format_context_for_llm(context)
    sentences_str = format_sentences_for_llm(sentences)

    # Load prompts based on language
    lang_key = map_language_code(language)
    summary_prompts = PROMPTS[lang_key]["paragraph_summary"]

    system_msg = summary_prompts["system_instruction"]

    if lecture_context:
        system_msg += summary_prompts["lecture_context_template"].format(lecture_context=lecture_context)

    system_blocks = [{
        "type": "text",
        "text": system_msg,
        "cache_control": {"type": "ephemeral", "ttl": "1h"}
    }]

    context_prompt = summary_prompts["context_prompt"].format(context_str=context_str)
    current_block_prompt = summary_prompts["current_block_prompt"].format(sentences_str=sentences_str)
    final_instruction = summary_prompts["final_instruction"]

    user_blocks = [
        {
            "type": "text",
            "text": context_prompt,
            "cache_control": {"type": "ephemeral", "ttl": "1h"}
        },
        {
            "type": "text",
            "text": current_block_prompt
        },
        {
            "type": "text",
            "text": final_instruction
        }
    ]

    client = anthropic.AsyncAnthropic(api_key=AI_CFG.anthropic_api_key)

    for attempt in range(3):
        try:
            message = await client.messages.create(
                model=AI_CFG.claude_model,
                system=system_blocks,
                messages=[{"role": "user", "content": user_blocks}],
                max_tokens=getattr(AI_CFG, "max_tokens"),
                temperature=0.1,
                stream=False,
            )

            summary = (message.content[0].text if message.content else "").strip()
            summary = " ".join(summary.split())

            if not summary:
                log_warning("claude_empty_summary", attempt=attempt+1)
                raise anthropic.APIError("empty summary")

            usage = getattr(message, "usage", None)
            if usage:
                log_info("claude_usage",
                         cache_creation=getattr(usage, "cache_creation_input_tokens", None),
                         cache_read=getattr(usage, "cache_read_input_tokens", None))

            log_info("claude_summary_generated", length=len(summary))
            return summary

        except anthropic.RateLimitError as e:
            log_warning("claude_rate_limited", attempt=attempt+1, error=str(e))
        except anthropic.APITimeoutError:
            log_warning("claude_timeout", attempt=attempt+1)
        except anthropic.APIError as e:
            log_warning("claude_api_error", attempt=attempt+1, error=str(e))
        except Exception as e:
            log_warning("claude_call_failed", attempt=attempt+1, error=str(e))

        await asyncio.sleep(3 * (2 ** attempt))

    return "[总结生成失败]"



# ================== Question Hint 模块 ==================

async def generate_question_hint(session: ClientSession) -> str:
    """Generate question hint for potentially distracted students using Claude API.

    Detects when students may have missed content (e.g., long silence followed by
    audience questions) and generates a contextual hint about what was discussed
    so they can ask informed questions. Does NOT use prompt caching to prioritize
    response speed in time-sensitive situations.

    Args:
        session: ClientSession containing:
            - summary_list: Previous paragraph summaries for context
            - asr_deque: Recent sentences including the missed content
            - lecture_context: Optional lecture title/topic
            - language: Language code for prompt selection

    Returns:
        str: Question hint explaining missed content, or error message if all
            retries failed ("Failed to generate hint after 3 attempts").

    Example:
        >>> # Student was away, now asking question
        >>> hint = await generate_question_hint(session)
        >>> print(hint)
        'The professor just explained that machine learning models learn patterns
        from data without explicit programming. You might want to ask about specific
        types of learning algorithms.'

    Note:
        - Implements 3 retry attempts with exponential backoff (3s, 6s, 12s)
        - Does NOT use prompt caching (prioritizes speed over cost for urgent hints)
        - Called automatically when session.need_hint flag is set
        - Returns error message instead of raising exceptions for graceful degradation
    """
    import anthropic

    context_str = format_context_for_llm(session.summary_list)
    sentences_str = format_sentences_for_llm(list(session.asr_deque))

    # Load prompts based on language
    lang_key = map_language_code(session.language)
    hint_prompts = PROMPTS[lang_key]["question_hint"]

    system_msg = hint_prompts["system_instruction"]

    if session.lecture_context:
        system_msg += hint_prompts["lecture_context_template"].format(lecture_context=session.lecture_context)

    user_msg = hint_prompts["user_prompt_template"].format(
        context_str=context_str,
        sentences_str=sentences_str
    )
    
    client = anthropic.AsyncAnthropic(api_key=AI_CFG.anthropic_api_key)
    
    for attempt in range(3):
        try:
            message = await client.messages.create(
                model=AI_CFG.claude_model,
                system=system_msg,
                messages=[{"role": "user", "content": user_msg}],
                max_tokens=AI_CFG.max_tokens,
                temperature=0.1,
                stream=False,
            )
            
            hint = (message.content[0].text if message.content else "").strip()
            hint = " ".join(hint.split())
            
            if not hint:
                log_warning("claude_empty_hint", attempt=attempt+1)
                raise anthropic.APIError("empty hint")
            
            log_info("claude_hint_generated", length=len(hint))
            return hint
            
        except anthropic.RateLimitError as e:
            log_warning("claude_rate_limited", attempt=attempt+1, error=str(e))
        except anthropic.APITimeoutError:
            log_warning("claude_timeout", attempt=attempt+1)
        except anthropic.APIError as e:
            log_warning("claude_api_error", attempt=attempt+1, error=str(e))
        except Exception as e:
            log_warning("claude_call_failed", attempt=attempt+1, error=str(e))
        
        await asyncio.sleep(3 * (2 ** attempt))
    
    return "Failed to generate hint after 3 attempts"

