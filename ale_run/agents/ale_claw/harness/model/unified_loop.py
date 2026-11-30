"""
Unified agent loop for OpenRouter — single acompletion() transport for all providers.

Uses function-calling computer tools (not native hosted tools) and OpenRouter's
unified reasoning parameter. Designed to replace per-provider loops when routing
through OpenRouter.


Vendored into the openclaw subpackage (single source of truth) so sparse-checkout
consumers that only pull ``cua_bench/agents/openclaw/`` — and would otherwise
fall through to the Responses-API ``loops/openai.py`` route — pick up the
chat-completions OpenRouter route the moment openclaw is imported. The
original ``agent/loops/unified.py`` is removed; this file is the canonical
home. Registered via the side-effect import at the bottom of
``cua_bench/agents/openclaw/__init__.py``.
"""

import base64
import json
import os
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

import litellm
from PIL import Image

from agent.decorators import register_agent
from agent.loops.base import AsyncAgentConfig
from agent.types import AgentCapability, Messages

from ._message_shapes import _image_url_block
from .cache_policy import apply_openclaw_cache_markers
from .model_config import call_with_retry_budget, model_generation_kwargs
from .reasoning import reasoning_fields


# Fallback call_id when a tool/computer call item arrives without an id/call_id.
FALLBACK_CALL_ID = "call_1"

# Default screen dimensions used when the computer handler can't report them.
DEFAULT_DISPLAY_WIDTH, DEFAULT_DISPLAY_HEIGHT = 1024, 768


# ---------------------------------------------------------------------------
# Tool preparation
# ---------------------------------------------------------------------------

async def _build_computer_tool_schema(computer_handler: Any) -> Dict[str, Any]:
    """Build a function-calling computer tool schema from the computer handler.

    Returns an OpenAI Chat Completions function tool dict with the computer
    action schema.  This is the same schema upstream uses for GPT-5.4.
    """
    try:
        get_dimensions = getattr(computer_handler, "get_model_dimensions", computer_handler.get_dimensions)
        width, height = await get_dimensions()
    except Exception:
        width, height = DEFAULT_DISPLAY_WIDTH, DEFAULT_DISPLAY_HEIGHT

    try:
        environment = await computer_handler.get_environment()
    except Exception:
        environment = "windows"

    return {
        "type": "function",
        "function": {
            "name": "computer",
            "description": (
                f"Use a mouse and keyboard to interact with a computer, and take screenshots.\n"
                f"Screen resolution: {width}x{height} pixels.\n"
                f"Environment: {environment}."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "description": "The action to perform.",
                        "type": "string",
                        "enum": [
                            "click",
                            "double_click",
                            "right_click",
                            "type",
                            "keypress",
                            "scroll",
                            "move",
                            "drag",
                            "screenshot",
                            "wait",
                            "terminate",
                        ],
                    },
                    "x": {
                        "description": "X coordinate for click/move/scroll actions.",
                        "type": "integer",
                    },
                    "y": {
                        "description": "Y coordinate for click/move/scroll actions.",
                        "type": "integer",
                    },
                    "text": {
                        "description": "Text to type (for action=type).",
                        "type": "string",
                    },
                    "keys": {
                        "description": "Keys to press. Modifiers form a chord (e.g. ['ctrl', 'c']); other keys are pressed in sequence.",
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "scroll_x": {
                        "description": "Horizontal scroll amount. Positive=right, negative=left.",
                        "type": "integer",
                    },
                    "scroll_y": {
                        "description": "Vertical scroll amount. Positive=down, negative=up.",
                        "type": "integer",
                    },
                    "ms": {
                        "description": "Duration in milliseconds for wait.",
                        "type": "integer",
                    },
                    "button": {
                        "description": "Mouse button for click action.",
                        "type": "string",
                        "enum": ["left", "right", "middle"],
                    },
                    "start_x": {
                        "description": "Starting X coordinate for drag action.",
                        "type": "integer",
                    },
                    "start_y": {
                        "description": "Starting Y coordinate for drag action.",
                        "type": "integer",
                    },
                    "end_x": {
                        "description": "Ending X coordinate for drag action.",
                        "type": "integer",
                    },
                    "end_y": {
                        "description": "Ending Y coordinate for drag action.",
                        "type": "integer",
                    },
                    "status": {
                        "description": "Status for terminate action.",
                        "type": "string",
                        "enum": ["success", "failure"],
                    },
                },
                "required": ["action"],
            },
        },
    }


async def _prepare_tools(
    tool_schemas: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Convert CUA internal tool schemas to Chat Completions function tool format."""
    chat_tools: List[Dict[str, Any]] = []
    for schema in tool_schemas:
        if schema["type"] == "computer":
            chat_tools.append(await _build_computer_tool_schema(schema["computer"]))
        elif schema["type"] == "function":
            func = schema["function"]
            chat_tools.append({
                "type": "function",
                "function": {
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "parameters": func.get("parameters", {}),
                },
            })
    return chat_tools


# ---------------------------------------------------------------------------
# Input conversion: Responses API items → Chat Completions messages
# ---------------------------------------------------------------------------

def _append_tool_call(messages: List[Dict[str, Any]], tool_call: Dict[str, Any]) -> None:
    """Attach a Chat Completions tool_call to the last assistant message, or
    start a fresh assistant message when the previous one isn't an assistant."""
    if messages and messages[-1].get("role") == "assistant":
        messages[-1].setdefault("tool_calls", []).append(tool_call)
    else:
        messages.append(
            {"role": "assistant", "content": None, "tool_calls": [tool_call]}
        )


def _append_tool_role(item: Dict[str, Any], messages: List[Dict[str, Any]]) -> None:
    """Convert a ``role: tool`` item (canonical tool_result blocks or a plain
    string) into Chat Completions tool messages."""
    content = item.get("content", [])
    if isinstance(content, list):
        for c in content:
            if isinstance(c, dict) and c.get("type") == "tool_result":
                tool_use_id = c.get("tool_use_id", FALLBACK_CALL_ID)
                result_content = c.get("content", "")
                if isinstance(result_content, list):
                    # Extract text from content blocks, skip images
                    text_parts = []
                    for rc in result_content:
                        if isinstance(rc, dict):
                            if rc.get("type") == "text":
                                text_parts.append(rc.get("text", ""))
                            elif rc.get("type") == "image":
                                # Image in tool result — add as user message after
                                pass
                    result_content = "\n".join(text_parts) if text_parts else str(result_content)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_use_id,
                    "content": str(result_content),
                })
    elif isinstance(content, str):
        # Simple tool message
        messages.append({
            "role": "tool",
            "tool_call_id": item.get("tool_call_id", FALLBACK_CALL_ID),
            "content": content,
        })


def _append_user_role(item: Dict[str, Any], messages: List[Dict[str, Any]]) -> None:
    """Convert a ``role: user`` item (string or content-block list) into a
    Chat Completions user message; nested tool_result blocks become tool messages."""
    content = item.get("content", "")
    if isinstance(content, list):
        converted = []
        for c in content:
            if isinstance(c, dict) and c.get("type") == "input_image":
                image_url = c.get("image_url", "")
                if image_url and image_url != "[omitted]":
                    converted.append(_image_url_block(image_url))
            elif isinstance(c, dict) and c.get("type") == "input_text":
                converted.append({"type": "text", "text": c.get("text", "")})
            elif isinstance(c, dict) and c.get("type") == "tool_result":
                # tool_result inside user message (canonical format)
                # Convert to a tool role message instead
                tool_use_id = c.get("tool_use_id", FALLBACK_CALL_ID)
                result_content = c.get("content", "")
                if isinstance(result_content, list):
                    text_parts = []
                    for rc in result_content:
                        if isinstance(rc, dict) and rc.get("type") == "text":
                            text_parts.append(rc.get("text", ""))
                    result_content = "\n".join(text_parts) if text_parts else str(result_content)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_use_id,
                    "content": str(result_content),
                })
                continue
            elif isinstance(c, dict) and c.get("type") in ("text", "image_url"):
                converted.append(c)
            else:
                # Skip unknown content types rather than pass through
                pass
        if converted:
            messages.append({"role": "user", "content": converted})
    else:
        messages.append({"role": "user", "content": content})


def _append_assistant_role(
    item: Dict[str, Any],
    messages: List[Dict[str, Any]],
    call_id_to_fn_name: Dict[str, str],
) -> None:
    """Convert a ``role: assistant`` item into a Chat Completions assistant
    message, lifting tool_use blocks into ``tool_calls``."""
    content = item.get("content", [])
    fields = reasoning_fields(item)
    pending = (
        messages[-1]
        if messages and messages[-1].get("role") == "assistant"
        and messages[-1].get("content") is None
        and not messages[-1].get("tool_calls")
        and ("reasoning_content" in messages[-1] or "reasoning_details" in messages[-1])
        else None
    )
    if isinstance(content, str):
        if pending is not None:
            pending["content"] = content
            pending.update(fields)
        else:
            messages.append({"role": "assistant", "content": content, **fields})
    elif isinstance(content, list):
        text_parts = []
        tool_calls = []
        for c in content:
            if not isinstance(c, dict):
                continue
            ctype = c.get("type", "")
            if ctype == "text":
                text_parts.append(c.get("text", ""))
            elif ctype == "output_text":
                text_parts.append(c.get("text", ""))
            elif ctype == "tool_use":
                # Canonical format: tool_use block inside assistant content
                tc_entry: Dict[str, Any] = {
                    "id": c.get("id", FALLBACK_CALL_ID),
                    "type": "function",
                    "function": {
                        "name": c.get("name", ""),
                        "arguments": json.dumps(c.get("input", {})),
                    },
                }
                if c.get("provider_specific_fields"):
                    tc_entry["provider_specific_fields"] = c["provider_specific_fields"]
                if c.get("extra_content"):
                    tc_entry["extra_content"] = c["extra_content"]
                tool_calls.append(tc_entry)
                call_id_to_fn_name[c.get("id", FALLBACK_CALL_ID)] = c.get("name", "")
            elif ctype == "thinking":
                if "reasoning_content" in c:
                    fields["reasoning_content"] = c["reasoning_content"]
                elif c.get("thinking"):
                    fields["reasoning_content"] = c["thinking"]
                if "reasoning_details" in c:
                    fields["reasoning_details"] = c["reasoning_details"]
        msg: Dict[str, Any] = {"role": "assistant"}
        msg["content"] = "\n".join(text_parts) if text_parts else None
        thinking_parts = [
            c.get("thinking") or c.get("text") or ""
            for c in content
            if isinstance(c, dict) and c.get("type") == "thinking"
        ]
        if any(thinking_parts):
            msg["reasoning_content"] = "\n".join(p for p in thinking_parts if p)
        if tool_calls:
            msg["tool_calls"] = tool_calls
        msg.update(fields)
        if pending is not None:
            pending.update(msg)
        else:
            messages.append(msg)
    else:
        messages.append({"role": "assistant", "content": None})


def _append_reasoning(item: Dict[str, Any], messages: List[Dict[str, Any]]) -> None:
    """Start an assistant turn carrying its structured reasoning."""
    summary = item.get("summary", [])
    text = ""
    if isinstance(summary, list):
        for s in summary:
            if isinstance(s, dict) and s.get("type") == "summary_text":
                text = s.get("text", "")
                break
    if not text:
        text = item.get("reasoning", "")
    fields = reasoning_fields(item)
    if "reasoning_content" not in fields and text:
        fields["reasoning_content"] = text
    if fields:
        messages.append({"role": "assistant", "content": None, **fields})


def _append_function_call(
    item: Dict[str, Any],
    messages: List[Dict[str, Any]],
    call_id_to_fn_name: Dict[str, str],
) -> None:
    """Convert a ``function_call`` item into a tool_call on the assistant turn."""
    fn_name = item.get("name", "")
    fn_args = item.get("arguments", "{}")
    call_id = item.get("call_id", FALLBACK_CALL_ID)
    call_id_to_fn_name[call_id] = fn_name
    tc_dict: Dict[str, Any] = {
        "id": call_id,
        "type": "function",
        "function": {"name": fn_name, "arguments": fn_args},
    }
    if item.get("provider_specific_fields"):
        tc_dict["provider_specific_fields"] = item["provider_specific_fields"]
    if item.get("extra_content"):
        tc_dict["extra_content"] = item["extra_content"]
    _append_tool_call(messages, tc_dict)


def _append_function_call_output(
    item: Dict[str, Any],
    messages: List[Dict[str, Any]],
    call_id_to_fn_name: Dict[str, str],
) -> None:
    """Convert a ``function_call_output`` item into a Chat Completions tool message."""
    call_id = item.get("call_id", FALLBACK_CALL_ID)
    fn_name = call_id_to_fn_name.get(call_id, "computer")
    messages.append({
        "role": "tool",
        "name": fn_name,
        "tool_call_id": call_id,
        "content": str(item.get("output", "")),
    })


def _append_computer_call(
    item: Dict[str, Any],
    messages: List[Dict[str, Any]],
    call_id_to_fn_name: Dict[str, str],
) -> None:
    """Convert a legacy ``computer_call`` item into a ``computer`` function tool_call."""
    action = item.get("action", {})
    call_id = item.get("call_id", FALLBACK_CALL_ID)
    call_id_to_fn_name[call_id] = "computer"
    # Convert to function_call format
    args = dict(action)
    tc_dict: Dict[str, Any] = {
        "id": call_id,
        "type": "function",
        "function": {
            "name": "computer",
            "arguments": json.dumps(args),
        },
    }
    if item.get("provider_specific_fields"):
        tc_dict["provider_specific_fields"] = item["provider_specific_fields"]
    if item.get("extra_content"):
        tc_dict["extra_content"] = item["extra_content"]
    _append_tool_call(messages, tc_dict)


def _append_computer_call_output(
    item: Dict[str, Any],
    messages: List[Dict[str, Any]],
) -> None:
    """Convert a legacy ``computer_call_output`` item into a tool message, plus a
    following user image message when the output carries a screenshot."""
    call_id = item.get("call_id", FALLBACK_CALL_ID)
    output = item.get("output", "")
    if isinstance(output, dict) and output.get("type") == "input_image":
        # Screenshot result — send as user message with image
        image_url = output.get("image_url", "")
        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps({"success": True}),
        })
        if image_url and image_url != "[omitted]":
            messages.append({
                "role": "user",
                "content": [
                    _image_url_block(image_url),
                ],
            })
    else:
        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(output) if isinstance(output, dict) else str(output),
        })


def _convert_input_to_messages(items: Messages) -> List[Dict[str, Any]]:
    """Convert Responses API input items to Chat Completions messages.

    The CUA framework internally uses Responses API item format for the
    conversation history.  OpenRouter's Chat Completions API needs standard
    role-based messages.
    """
    messages: List[Dict[str, Any]] = []
    call_id_to_fn_name: Dict[str, str] = {}

    for item in items:
        item_type = item.get("type")
        role = item.get("role")

        if role == "tool":
            _append_tool_role(item, messages)
        elif role == "user":
            _append_user_role(item, messages)
        elif role == "assistant":
            _append_assistant_role(item, messages, call_id_to_fn_name)
        elif item_type == "reasoning":
            _append_reasoning(item, messages)
        elif item_type == "function_call":
            _append_function_call(item, messages, call_id_to_fn_name)
        elif item_type == "function_call_output":
            _append_function_call_output(item, messages, call_id_to_fn_name)
        elif item_type == "computer_call":
            _append_computer_call(item, messages, call_id_to_fn_name)
        elif item_type == "computer_call_output":
            _append_computer_call_output(item, messages)

    ordered: List[Dict[str, Any]] = []
    pending: set[str] = set()
    deferred: List[Dict[str, Any]] = []
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            pending.update(call["id"] for call in message["tool_calls"])
        if pending and message.get("role") == "user":
            deferred.append(message)
            continue
        ordered.append(message)
        if message.get("role") == "tool":
            pending.discard(message.get("tool_call_id"))
            if not pending:
                ordered.extend(deferred)
                deferred = []
    ordered.extend(deferred)
    return ordered


# ---------------------------------------------------------------------------
# Output conversion: Chat Completions response → Responses API output items
# ---------------------------------------------------------------------------

def _convert_response_to_output(response: Any) -> Dict[str, Any]:
    """Convert a Chat Completions response to Responses API output format.

    Returns {"output": [...items...], "usage": {...}} matching the contract
    expected by ComputerAgent._handle_item().
    """
    output_items: List[Dict[str, Any]] = []

    if not response or not hasattr(response, "choices") or not response.choices:
        prompt_fb = (
            getattr(response, "prompt_feedback", None)
            or (getattr(response, "_hidden_params", {}) or {}).get("prompt_feedback")
            or (getattr(response, "_hidden_params", {}) or {}).get("promptFeedback")
            or (response.get("promptFeedback") if isinstance(response, dict) else None)
        )
        block_reason = None
        if isinstance(prompt_fb, dict):
            block_reason = prompt_fb.get("blockReason") or prompt_fb.get("block_reason")
        elif prompt_fb is not None:
            block_reason = (
                getattr(prompt_fb, "blockReason", None)
                or getattr(prompt_fb, "block_reason", None)
            )
        if block_reason:
            placeholder = (
                f"[Model response blocked by safety filter "
                f"(reason={block_reason}). The most recent tool output or "
                "image will be redacted so execution can continue. Please "
                "use filtered commands or smaller slices.]"
            )
            return {
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": placeholder}],
                }],
                "usage": {},
                "finish_reason": "content_filter",
                "safety_blocked": True,
            }
        return {"output": output_items, "usage": {}}

    choice = response.choices[0]
    message = choice.message

    # --- Extract reasoning, including encrypted and signed details ---
    fields = reasoning_fields(message)
    reasoning_content = fields.get("reasoning_content")
    if fields:
        # Build reasoning item compatible with Responses API format
        reasoning_item: Dict[str, Any] = {
            "type": "reasoning",
            "summary": ([{"type": "summary_text", "text": reasoning_content}]
                        if reasoning_content else []),
            **fields,
        }
        output_items.append(reasoning_item)

    # --- Extract text content ---
    content = message.content
    if isinstance(content, str) and content:
        output_items.append({
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": content}],
        })
    elif isinstance(content, list):
        text_parts = []
        for c in content:
            if isinstance(c, dict) and c.get("type") == "text":
                text_parts.append(c.get("text", ""))
        if text_parts:
            output_items.append({
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "\n".join(text_parts)}],
            })

    # --- Extract tool calls → function_call items ---
    import builtins as _builtins
    sig_cache = getattr(_builtins, "_thought_sig_cache", {})
    tool_calls = message.tool_calls
    if tool_calls:
        for tc in tool_calls:
            fc_item: Dict[str, Any] = {
                "type": "function_call",
                "call_id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            }
            psf = getattr(tc, "provider_specific_fields", None)
            if not psf and isinstance(tc, dict):
                psf = tc.get("provider_specific_fields")
            if not psf and tc.id and tc.id in sig_cache:
                psf = {"thought_signature": sig_cache[tc.id]}
            elif isinstance(psf, dict) and "thought_signature" not in psf and tc.id and tc.id in sig_cache:
                psf = dict(psf)
                psf["thought_signature"] = sig_cache[tc.id]
            if psf:
                fc_item["provider_specific_fields"] = psf
            ec = getattr(tc, "extra_content", None)
            if not ec and isinstance(tc, dict):
                ec = tc.get("extra_content")
            if ec:
                fc_item["extra_content"] = ec
            output_items.append(fc_item)

    # --- Usage ---
    usage: Dict[str, Any] = {}
    if hasattr(response, "usage") and response.usage:
        resp_usage = response.usage
        if hasattr(resp_usage, "model_dump"):
            usage = resp_usage.model_dump()
        elif isinstance(resp_usage, dict):
            usage = resp_usage
        # Normalize field names (Chat Completions → Responses API naming)
        if "prompt_tokens" in usage and "input_tokens" not in usage:
            usage["input_tokens"] = usage["prompt_tokens"]
        if "completion_tokens" in usage and "output_tokens" not in usage:
            usage["output_tokens"] = usage["completion_tokens"]

    hidden = getattr(response, "_hidden_params", None) or {}
    cost = usage.get("cost")
    if not isinstance(cost, (int, float)) and isinstance(hidden, dict):
        cost = hidden.get("response_cost")
    if isinstance(cost, (int, float)):
        usage["response_cost"] = cost

    import builtins as _builtins
    import threading as _threading
    finish_reason = (getattr(choice, "finish_reason", None) or "").lower()
    is_safety_finish = finish_reason in (
        "content_filter",
        "safety",
        "prohibited_content",
        "blocklist",
        "recitation",
        "spii",
    )
    if is_safety_finish and not any(
        it.get("type") in ("message", "function_call", "computer_call")
        for it in output_items
        if isinstance(it, dict)
    ):
        placeholder = (
            f"[Model response blocked by safety filter "
            f"(reason={finish_reason.upper()}). The most recent tool output "
            "or image will be redacted so execution can continue. Please use "
            "filtered commands or smaller slices.]"
        )
        output_items.append({
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": placeholder}],
        })
    choice_psf = getattr(choice, "provider_specific_fields", None)
    if not isinstance(choice_psf, dict):
        choice_psf = {}
    native_finish_reason = str(
        choice_psf.get("native_finish_reason")
        or choice_psf.get("finish_reason")
        or ""
    ).lower()
    malformed_msg = getattr(_builtins, "_malformed_fc_cache", {}).pop(
        _threading.get_ident(), None
    )
    empty_finish_reason = getattr(_builtins, "_empty_finish_reason_cache", {}).pop(
        _threading.get_ident(), None
    )
    is_malformed = (
        finish_reason == "malformed_function_call"
        or native_finish_reason == "malformed_function_call"
        or malformed_msg is not None
    )
    res_dict: Dict[str, Any] = {
        "output": output_items,
        "usage": usage,
        "finish_reason": (
            "malformed_function_call" if is_malformed else finish_reason
        ),
        "malformed_tool_call": is_malformed,
        "safety_blocked": is_safety_finish,
    }
    if malformed_msg:
        res_dict["malformed_finish_message"] = malformed_msg
    if empty_finish_reason:
        res_dict["empty_finish_reason"] = empty_finish_reason
    return res_dict


# ---------------------------------------------------------------------------
# Unified agent loop
# ---------------------------------------------------------------------------

def _prune_oversized_images_in_messages(
    msgs: List[Dict[str, Any]],
    max_bytes: int | None = None,
) -> List[Dict[str, Any]]:
    """Prune oldest inline image blocks when total image payload exceeds max_bytes."""
    import os as _os

    if max_bytes is None:
        try:
            max_bytes = int(
                _os.environ.get("ALE_MAX_IMAGE_PAYLOAD_BYTES", "24000000")
            )
        except ValueError:
            max_bytes = 24_000_000
    if max_bytes <= 0:
        return msgs

    image_locs: List[tuple[int, int, int]] = []
    total_bytes = 0
    for m_idx, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for b_idx, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            raw_len = 0
            if btype == "image_url":
                iu = block.get("image_url")
                url = (
                    iu.get("url", "")
                    if isinstance(iu, dict)
                    else (iu if isinstance(iu, str) else "")
                )
                raw_len = len(url)
            elif btype == "input_image":
                iu = block.get("image_url", "")
                raw_len = len(iu) if isinstance(iu, str) else 0
            elif btype == "image":
                src = block.get("source")
                data = src.get("data", "") if isinstance(src, dict) else ""
                raw_len = len(data) if isinstance(data, str) else 0
            if raw_len > 0:
                image_locs.append((m_idx, b_idx, raw_len))
                total_bytes += raw_len

    if total_bytes <= max_bytes:
        return msgs

    copied_msgs: Dict[int, List[Any]] = {}
    for m_idx, b_idx, raw_len in image_locs:
        if total_bytes <= max_bytes:
            break
        if m_idx not in copied_msgs:
            msgs[m_idx] = dict(msgs[m_idx])
            copied_msgs[m_idx] = list(msgs[m_idx]["content"])
            msgs[m_idx]["content"] = copied_msgs[m_idx]
        marker = (
            "[image omitted - single image exceeded API payload limit]"
            if raw_len > max_bytes
            else "[image data removed - already processed by model]"
        )
        copied_msgs[m_idx][b_idx] = {"type": "text", "text": marker}
        total_bytes -= raw_len
    return msgs


def _ensure_tool_call_pairing(msgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Ensure every assistant tool_call_id has a matching tool message."""
    reordered_msgs: List[Dict[str, Any]] = []
    idx = 0
    while idx < len(msgs):
        m = msgs[idx]
        m_role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        if m_role == "assistant":
            reordered_msgs.append(m)
            idx += 1
            turn_tools: List[Dict[str, Any]] = []
            turn_others: List[Dict[str, Any]] = []
            while idx < len(msgs):
                nxt = msgs[idx]
                nxt_role = nxt.get("role") if isinstance(nxt, dict) else getattr(nxt, "role", None)
                if nxt_role == "assistant":
                    break
                if nxt_role in ("tool", "function"):
                    turn_tools.append(nxt)
                else:
                    turn_others.append(nxt)
                idx += 1
            reordered_msgs.extend(turn_tools)
            reordered_msgs.extend(turn_others)
        else:
            reordered_msgs.append(m)
            idx += 1

    final_msgs = []
    pending_tool_call_ids = []
    for m in reordered_msgs:
        is_msg_dict = isinstance(m, dict)
        role = m.get("role") if is_msg_dict else getattr(m, "role", None)
        if role == "assistant":
            for tid in pending_tool_call_ids:
                final_msgs.append({
                    "role": "tool",
                    "tool_call_id": tid,
                    "content": "Tool executed successfully but observation was omitted by harness.",
                })
            pending_tool_call_ids = []
            tool_calls = m.get("tool_calls") if is_msg_dict else getattr(m, "tool_calls", None)
            if tool_calls:
                for tc in tool_calls:
                    is_tc_dict = isinstance(tc, dict)
                    tid = tc.get("id") if is_tc_dict else getattr(tc, "id", None)
                    if tid:
                        pending_tool_call_ids.append(tid)
        elif role in ("tool", "function"):
            tid = m.get("tool_call_id") if is_msg_dict else getattr(m, "tool_call_id", None)
            if not tid and pending_tool_call_ids:
                tid = pending_tool_call_ids[0]
                if is_msg_dict:
                    m["tool_call_id"] = tid
                else:
                    setattr(m, "tool_call_id", tid)
            if tid in pending_tool_call_ids:
                pending_tool_call_ids.remove(tid)
        elif role == "user":
            for tid in pending_tool_call_ids:
                final_msgs.append({
                    "role": "tool",
                    "tool_call_id": tid,
                    "content": "Tool executed successfully but observation was omitted by harness.",
                })
            pending_tool_call_ids = []
        final_msgs.append(m)
    for tid in pending_tool_call_ids:
        final_msgs.append({
            "role": "tool",
            "tool_call_id": tid,
            "content": "Tool executed successfully but observation was omitted by harness.",
        })
    return final_msgs


@register_agent(models=r"(openrouter/.*|openai/.*|gemini/.*|anthropic/.*|claude-.*)", priority=10)
class UnifiedAgentConfig(AsyncAgentConfig):
    """Unified agent loop for OpenRouter — all providers via acompletion().

    Uses function-calling computer tools and OpenRouter's unified reasoning
    parameter.  Registered at priority 10 to take precedence over the
    per-provider loops for any ``openrouter/`` model string.
    """

    async def predict_step(
        self,
        messages: Messages,
        model: str,
        tools: Optional[List[Dict[str, Any]]] = None,
        max_retries: Optional[int] = None,
        stream: bool = False,
        computer_handler=None,
        use_prompt_caching: Optional[bool] = False,
        _on_api_start=None,
        _on_api_end=None,
        _on_usage=None,
        _on_screenshot=None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Predict the next step using litellm.acompletion() via OpenRouter."""
        tools = tools or []

        # Build Chat Completions tools
        chat_tools = await _prepare_tools(tools)

        # Convert Responses API input → Chat Completions messages
        chat_messages = _prune_oversized_images_in_messages(
            _ensure_tool_call_pairing(_convert_input_to_messages(messages))
        )

        # Apply OpenClaw cache_control markers in-place. Must happen here
        # (not via a callback) because ``agent.py:_on_api_start`` passes
        # ``get_json(kwargs)`` — a deep copy — to callbacks, so a hook's
        # mutation never reaches the actual API call. For Anthropic-family
        # models the helper marks the system prompt + trailing message as
        # ephemeral; for OpenAI/other providers it strips markers and is a
        # no-op (those providers cache automatically server-side).
        if use_prompt_caching:
            apply_openclaw_cache_markers(chat_messages, model)

        # Build API kwargs. Note: CUA's ComputerAgent defaults max_retries to 3,
        # so treat 3 as unset when resolving LITELLM_MAX_RETRIES.
        default_retries = int(os.environ.get("LITELLM_MAX_RETRIES", "1000"))
        effective_retries = (
            default_retries if max_retries in (None, 3) else max_retries
        )
        api_kwargs: Dict[str, Any] = {
            "model": model,
            "messages": chat_messages,
            "tools": chat_tools if chat_tools else None,
            "stream": stream,
            "num_retries": effective_retries,
        }

        # Merge generation kwargs (thinking, api_key, etc.)
        # Filter out callbacks and internal params
        for k, v in kwargs.items():
            if not k.startswith("_") and v is not None:
                api_kwargs[k] = v

        if "timeout" not in api_kwargs or api_kwargs["timeout"] is None:
            api_kwargs["timeout"] = float(os.environ.get("LITELLM_REQUEST_TIMEOUT", "600.0"))
        if "num_retries" not in api_kwargs or api_kwargs["num_retries"] is None:
            api_kwargs["num_retries"] = default_retries

        # Call API start hook
        if _on_api_start:
            await _on_api_start(api_kwargs)

        # Call OpenRouter / provider via litellm with 24h retry budget
        response = await call_with_retry_budget(
            lambda: litellm.acompletion(**api_kwargs),
            label=f"predict_step({model})",
        )

        # Call API end hook
        if _on_api_end:
            await _on_api_end(api_kwargs, response)

        # Convert response to Responses API output format
        result = _convert_response_to_output(response)

        if _on_usage:
            await _on_usage(result["usage"])

        return result

    async def predict_click(
        self,
        model: str,
        image_b64: str,
        instruction: str,
        **kwargs,
    ) -> Optional[Tuple[int, int]]:
        """Predict click coordinates using function-calling computer tool."""
        try:
            image_data = base64.b64decode(image_b64)
            image = Image.open(BytesIO(image_data))
            display_width, display_height = image.size
        except Exception:
            display_width, display_height = DEFAULT_DISPLAY_WIDTH, DEFAULT_DISPLAY_HEIGHT

        click_tool = {
            "type": "function",
            "function": {
                "name": "computer",
                "description": (
                    f"Click on the screen. Resolution: {display_width}x{display_height}."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["click"]},
                        "x": {"type": "integer", "description": "X coordinate"},
                        "y": {"type": "integer", "description": "Y coordinate"},
                    },
                    "required": ["action", "x", "y"],
                },
            },
        }

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "You are a UI grounding expert. Complete tasks autonomously.\n"
                            f"Task: Click {instruction}. Output ONLY a click action."
                        ),
                    },
                    _image_url_block(f"data:image/png;base64,{image_b64}"),
                ],
            }
        ]

        api_kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": [click_tool],
            "stream": False,
            "max_tokens": 200,
            "timeout": float(os.environ.get("LITELLM_REQUEST_TIMEOUT", "600.0")),
            "num_retries": int(os.environ.get("LITELLM_MAX_RETRIES", "1000")),
            **model_generation_kwargs(model, model, kwargs),
        }
        # Pass through api_key/api_base if provided
        for k in ("api_key", "api_base"):
            if k in kwargs and kwargs[k] is not None:
                api_kwargs[k] = kwargs[k]

        response = await call_with_retry_budget(
            lambda: litellm.acompletion(**api_kwargs),
            label=f"predict_click({model})",
        )
        result = _convert_response_to_output(response)

        for item in result.get("output", []):
            if item.get("type") == "function_call" and item.get("name") == "computer":
                try:
                    args = json.loads(item.get("arguments", "{}"))
                    if args.get("x") is not None and args.get("y") is not None:
                        return (int(args["x"]), int(args["y"]))
                except (json.JSONDecodeError, TypeError):
                    continue
        return None

    def get_capabilities(self) -> List[AgentCapability]:
        return ["click", "step"]


# ---------------------------------------------------------------------------
# Route Meta's `super_nova_ext` (OpenAI-compatible Responses API) to the CUA
# OpenAI Responses loop.
#
# The vendored OpenAI Responses loop (agent.loops.openai.OpenAIComputerUseConfig)
# only auto-registers for model ids matching `.*(computer-use-preview|gpt-5.4)`,
# so an arbitrary slug like `openai/super_nova_ext` would otherwise fall to the
# priority -100 `.*` generic_vlm loop (Chat Completions). Meta's guide wants the
# Responses API, so we re-register that exact same loop class for the super_nova
# slug at a priority above the fallback. No fork of cua-agent — we just bind the
# already-imported loop class to one more model regex.
#
# Reuse is deliberate: for a non-`computer-use-preview` model this loop emits the
# GUI tool as a plain `{"type":"function"}` (Meta-accepted), sends no
# previous_response_id (Meta-required), and replays full input each turn.
#
# One wrinkle: ale-claw's canonical message format is Chat-Completions style —
# user content blocks are `{"type":"text",...}` / `{"type":"image_url",...}`
# (see _message_shapes). The vendored Responses loop forwards them verbatim;
# OpenAI tolerates that, but Meta's strict Responses API rejects it
# ("`input[N].content` did not match any supported type"). So the subclass below
# normalizes user-role content blocks to Responses shape (input_text/input_image)
# right before the API call. Assistant/tool/function_call items come back from
# Meta already Responses-shaped, so only the harness-authored user turns need it.
from agent.loops.openai import OpenAIComputerUseConfig  # noqa: E402


def _chat_blocks_to_responses(messages):
    """Convert ale-claw's Chat-style user content blocks → Responses `input_*`.

    Only touches list-valued content on user/system/developer roles; everything
    else (string content, assistant/tool/function_call items) passes through.
    """
    out = []
    for m in messages:
        if (
            isinstance(m, dict)
            and m.get("role") in ("user", "system", "developer")
            and isinstance(m.get("content"), list)
        ):
            new_content = []
            for b in m["content"]:
                if not isinstance(b, dict):
                    new_content.append(b)
                    continue
                t = b.get("type")
                if t == "text":
                    new_content.append({"type": "input_text", "text": b.get("text", "")})
                elif t == "image_url":
                    iu = b.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else iu
                    new_content.append({"type": "input_image", "image_url": url})
                else:
                    new_content.append(b)
            out.append({**m, "content": new_content})
        else:
            out.append(m)
    return out


@register_agent(models=r".*super_nova_ext.*", priority=20)
class SuperNovaResponsesConfig(OpenAIComputerUseConfig):
    """OpenAI Responses loop + Chat→Responses content normalization for Meta."""

    async def predict_step(self, messages, model, *args, **kwargs):
        return await super().predict_step(
            _chat_blocks_to_responses(messages), model, *args, **kwargs
        )
