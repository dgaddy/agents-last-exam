"""Shared token-estimation primitives (leaf module).

Split out of context.py so both the context-overflow core and the compaction
pipeline can estimate tokens without importing each other. No harness deps.
"""

from __future__ import annotations

import json
import re
from typing import Any

SAFETY_MARGIN = 1.2
"""Multiply raw token estimate by this factor to absorb tokenizer variance."""

FIXED_IMAGE_TOKENS = 1200
"""Standard API cost for a 1024x768 screenshot (Anthropic billing)."""

# Matches base64 image data URLs in computer_call_output content
_BASE64_IMAGE_RE = re.compile(r'"data:image/[^;]+;base64,[A-Za-z0-9+/=]+"')

# Reasoning / thinking item and content-block types that are retained in
# conversation history for transcripts or opaque signature replay but are not
# re-billed as prompt text on subsequent turns.
_THINKING_BLOCK_TYPES = frozenset({"reasoning", "thinking", "redacted_thinking"})

# Provider reasoning text and opaque signature metadata keys excluded from
# prompt token estimation by default.
_REASONING_METADATA_KEYS = frozenset({
    "reasoning",
    "reasoning_content",
    "reasoning_details",
    "thinking_blocks",
    "thinkingSignature",
    "thought_signature",
})


def _strip_provider_metadata(meta: Any) -> Any:
    """Drop reasoning/thought-signature keys from provider metadata dicts."""
    if not isinstance(meta, dict):
        return meta
    cleaned: dict[str, Any] = {}
    for k, v in meta.items():
        if k in _REASONING_METADATA_KEYS:
            continue
        if k == "google" and isinstance(v, dict):
            sub = {sk: sv for sk, sv in v.items() if sk not in _REASONING_METADATA_KEYS}
            if sub:
                cleaned[k] = sub
            continue
        cleaned[k] = v
    return cleaned or None


def _strip_block_thinking(block: Any) -> Any:
    """Return a non-thinking content block with reasoning metadata removed."""
    if not isinstance(block, dict):
        return block
    if not any(
        k in block
        for k in (*_REASONING_METADATA_KEYS, "provider_specific_fields", "extra_content")
    ):
        return block
    cleaned: dict[str, Any] = {}
    for k, v in block.items():
        if k in _REASONING_METADATA_KEYS:
            continue
        if k in ("provider_specific_fields", "extra_content"):
            stripped = _strip_provider_metadata(v)
            if stripped is not None:
                cleaned[k] = stripped
            continue
        cleaned[k] = v
    return cleaned


def _strip_tool_call_metadata(tc: Any) -> Any:
    """Drop opaque provider thought signatures from a Chat Completions tool_call."""
    if not isinstance(tc, dict):
        return tc
    if "provider_specific_fields" not in tc and "extra_content" not in tc:
        return tc
    cleaned: dict[str, Any] = {}
    for k, v in tc.items():
        if k in ("provider_specific_fields", "extra_content"):
            stripped = _strip_provider_metadata(v)
            if stripped is not None:
                cleaned[k] = stripped
            continue
        cleaned[k] = v
    return cleaned


def _strip_thinking_for_estimation(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Return a shallow copy of ``msg`` excluding unbilled thinking/reasoning payloads.

    Returns ``None`` for standalone reasoning/thinking items (e.g. Responses-API
    ``{"type": "reasoning", ...}`` items) so they contribute 0 prompt tokens.
    """
    if msg.get("type") in _THINKING_BLOCK_TYPES:
        return None

    cleaned: dict[str, Any] = {}
    for k, v in msg.items():
        if k in _REASONING_METADATA_KEYS:
            continue
        if k == "content" and isinstance(v, list):
            cleaned[k] = [
                _strip_block_thinking(block)
                for block in v
                if not (isinstance(block, dict) and block.get("type") in _THINKING_BLOCK_TYPES)
            ]
            continue
        if k in ("provider_specific_fields", "extra_content"):
            stripped = _strip_provider_metadata(v)
            if stripped is not None:
                cleaned[k] = stripped
            continue
        if k == "tool_calls" and isinstance(v, list):
            cleaned[k] = [_strip_tool_call_metadata(tc) for tc in v]
            continue
        cleaned[k] = v
    return cleaned


def estimate_message_tokens(
    msg: dict[str, Any],
    *,
    include_thinking: bool = False,
) -> int:
    """Estimate prompt token count for a single message using chars/4 heuristic.

    Special handling:
    - Images: subtracts base64 data URL length and adds FIXED_IMAGE_TOKENS per image.
    - Thinking/reasoning: excluded by default (``include_thinking=False``) because
      historical reasoning items, thinking content blocks, and opaque thought
      signatures are not re-billed as prompt tokens on subsequent turns (and
      are already skipped by ``serialize_messages_for_summary``). Real provider
      prompt totals are still enforced via ``ContextOverflowCallback.on_usage``.
    """
    target: Any = msg
    if not include_thinking and isinstance(msg, dict):
        target = _strip_thinking_for_estimation(msg)
        if target is None:
            return 0

    raw = json.dumps(target, separators=(",", ":"))
    # Count and subtract base64 image data, replace with fixed token cost
    image_count = 0
    base64_chars = 0
    for match in _BASE64_IMAGE_RE.finditer(raw):
        image_count += 1
        base64_chars += len(match.group())
    char_tokens = (len(raw) - base64_chars) // 4
    return char_tokens + (image_count * FIXED_IMAGE_TOKENS)


def estimate_messages_tokens(
    msgs: list[dict[str, Any]],
    *,
    include_thinking: bool = False,
) -> int:
    """Estimate total prompt token count for a list of messages."""
    return sum(
        estimate_message_tokens(m, include_thinking=include_thinking) for m in msgs
    )
