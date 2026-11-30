"""Remote-VM shell execution tool: exec.

One BaseTool subclass — :class:`ExecTool` — that runs a single shell command
inside the remote VM via ``session.interface.run_command`` (computer-server
RPC → cmd.exe on Windows, ``/bin/sh`` on POSIX) and returns structured
``stdout``/``stderr``/``exit_code``. Non-GUI only.

Kept from OpenClaw (``openclaw/src/agents/bash-tools.exec.ts``,
``bash-tools.exec-runtime.ts``):
  - Foreground-only contract: ``{status, exitCode, durationMs, aggregated}``
    return shape mirrors ``ExecProcessOutcome``.
  - ``DEFAULT_MAX_OUTPUT = 200_000`` chars per stream (``PI_BASH_MAX_OUTPUT_CHARS``
    default at :106-111). Middle truncation preserves head + tail so the final
    exit/error lines stay visible — matches ``truncateMiddle``.
  - Workspace-only ``cwd`` policy via :func:`_assert_within_workspace`
    (shared with ``tools_fs.py``).

Dropped:
  - Background / ``yieldMs`` paths (need a per-task process registry —
    deferred ).
  - PTY mode (no computer-server PTY RPC).
  - Elevated / sudo, approvals/allowlists, exec-host routing, docker sandbox.
  - Script-preflight shell-bleed validation (``run_command`` RPC takes a
    single string — no argv injection surface).
  - ``env`` dict injection (RPC doesn't forward env; users can inline
    ``set KEY=VAL && cmd`` if needed).

Key difference from OpenClaw:
  - ``timeout`` is **client-side only**. ``asyncio.wait_for`` cancels our
    await; the VM-side subprocess may keep running until process management
    lands. The tool surfaces ``timed_out=True`` so the agent
    doesn't silently assume the process is dead.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import inspect
import json
import logging
import shlex
import time
from typing import TYPE_CHECKING, Any, Optional, Union

from agent.tools.base import BaseTool, register_tool

from ._paths import _assert_within_workspace, _is_windows_path
from ._tool_utils import _get_required_str, _run_async, _run_tool_execute

if TYPE_CHECKING:
    from computer.interface import BaseComputerInterface

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants (match OpenClaw bash-tools.exec-runtime.ts:106-117)
# ---------------------------------------------------------------------------

_DEFAULT_MAX_OUTPUT_CHARS = 200_000
_DEFAULT_TIMEOUT_SECONDS = 120
_MIN_TIMEOUT_SECONDS = 1
_MAX_TIMEOUT_SECONDS = 600
_CONNECT_RETRY_DELAYS = (1.0, 2.0)
_TIMEOUT_CLEANUP_HINT = (
    "if cleaning up, inspect and kill only the specific PID — never run "
    "blanket killall/pkill/taskkill on python, because the VM control server "
    "runs on Python"
)


@dataclass
class _RestCommandResult:
    """Minimal CommandResult-compatible return value for direct REST calls."""

    stdout: str
    stderr: str
    returncode: int


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _truncate_middle(s: str, cap: int) -> tuple[str, bool]:
    """Keep head + tail halves of ``s`` if it exceeds ``cap`` chars.

    Returns ``(truncated_string, was_truncated)``. When truncated, inserts
    a marker in the middle showing how many chars were dropped. Mirrors
    OpenClaw's ``truncateMiddle`` behavior.
    """
    if cap <= 0 or len(s) <= cap:
        return s, False
    half = cap // 2
    head = s[:half]
    tail = s[-(cap - half):] if (cap - half) > 0 else ""
    omitted = len(s) - len(head) - len(tail)
    marker = f"\n\n[... output truncated: {omitted} chars omitted ...]\n\n"
    return head + marker + tail, True


def _wrap_with_cwd(command: str, cwd: Optional[str]) -> str:
    """Prefix a ``cd`` to bind the command to a working directory.

    Windows-style ``cwd`` → ``cd /d "<cwd>" && <cmd>`` (cmd.exe supports
    ``/d`` for cross-drive changes). POSIX-style ``cwd`` →
    ``cd <shlex.quote(cwd)> || exit 1\\n<cmd>`` so multi-line scripts,
    heredocs, and backgrounded commands all execute inside ``cwd``.
    Returns ``command`` unchanged when ``cwd`` is ``None`` or empty.
    """
    if not cwd:
        return command
    if _is_windows_path(cwd):
        # Escape embedded double-quotes so cmd.exe doesn't mis-parse the prefix.
        safe_cwd = cwd.replace('"', '\\"')
        return f'cd /d "{safe_cwd}" && {command}'
    return f"cd {shlex.quote(cwd)} || exit 1\n{command}"


def _resolve_timeout(raw: object, default: int) -> int:
    """Clamp a user-supplied timeout to ``[_MIN_TIMEOUT_SECONDS, _MAX_TIMEOUT_SECONDS]``.

    Falls back to ``default`` when ``raw`` is missing or not a positive number.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    if raw <= 0:
        return default
    clamped = int(raw)
    if clamped < _MIN_TIMEOUT_SECONDS:
        return _MIN_TIMEOUT_SECONDS
    if clamped > _MAX_TIMEOUT_SECONDS:
        return _MAX_TIMEOUT_SECONDS
    return clamped


def _unwrap_interface(interface: Any) -> Any:
    """Unwrap ``cua-computer`` proxy wrappers via ``_original_interface``."""
    target = interface
    seen: set[int] = set()
    for _ in range(8):
        if id(target) in seen:
            break
        seen.add(id(target))
        target_dict = getattr(target, "__dict__", None)
        if not isinstance(target_dict, dict):
            break
        original = target_dict.get("_original_interface")
        if original is None:
            break
        target = original
    return target


def _run_command_supports_timeout(interface: Any) -> bool:
    """Return True if the underlying ``interface.run_command`` accepts ``timeout``.

    Unwraps ``cua-computer`` proxy wrappers (such as ``OtelInterfaceWrapper`` and
    ``TracingInterfaceWrapper``) via ``_original_interface`` before inspecting
    the signature. Those wrappers expose ``async def (*args, **kwargs)``, which
    defers ``TypeError`` for unsupported kwargs until the returned coroutine is
    awaited.
    """
    target = _unwrap_interface(interface)
    run_command = getattr(target, "run_command", None)
    if run_command is None or not callable(run_command):
        return False
    try:
        sig = inspect.signature(run_command)
    except (TypeError, ValueError):
        return False
    if "timeout" in sig.parameters:
        return True
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )


def _parse_sse_json_response(response_text: str) -> Optional[dict[str, Any]]:
    """Extract the JSON payload from a CUA computer-server SSE response."""
    cleaned = response_text.lstrip("\ufeff").strip()
    if not cleaned:
        return None
    parsed: Optional[dict[str, Any]] = None
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if line.startswith("data:"):
            payload = line[5:].lstrip("\ufeff").strip()
            if not payload:
                continue
            try:
                obj = json.loads(payload)
                if isinstance(obj, dict):
                    parsed = obj
            except json.JSONDecodeError:
                continue
    if parsed is not None:
        return parsed
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    return None


def _can_use_direct_rest(interface: Any) -> bool:
    """Return True for an unpatched REST-capable CUA GenericComputerInterface."""
    target = _unwrap_interface(interface)
    rest_uri = getattr(target, "rest_uri", None)
    return (
        isinstance(rest_uri, str)
        and (rest_uri.startswith("http://") or rest_uri.startswith("https://"))
        and callable(getattr(target, "_send_command_rest", None))
    )


async def _invoke_rest_run_command(
    target: Any,
    wrapped: str,
    timeout_seconds: int,
) -> _RestCommandResult:
    """Run ``run_command`` directly over HTTP with explicit timeout and no WS retry.

    Avoids ``aiohttp``'s 300s default ``ClientTimeout`` and prevents silent
    WebSocket fallback/re-execution of non-idempotent shell commands when a
    long command runs past 300s or disconnects mid-flight.
    """
    import aiohttp

    headers = {"Content-Type": "application/json"}
    try:
        from core.http import cua_version_headers  # type: ignore[import-not-found]
        headers.update(cua_version_headers())
    except Exception:  # noqa: BLE001
        pass
    api_key = getattr(target, "api_key", None)
    vm_name = getattr(target, "vm_name", None)
    if isinstance(api_key, str) and api_key:
        headers["X-API-Key"] = api_key
    if isinstance(vm_name, str) and vm_name:
        headers["X-Container-Name"] = vm_name

    payload = {"command": "run_command", "params": {"command": wrapped}}
    deadline = time.monotonic() + float(timeout_seconds)

    for attempt in range(len(_CONNECT_RETRY_DELAYS) + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise asyncio.TimeoutError(
                f"exec timed out after {timeout_seconds}s"
            )
        client_timeout = aiohttp.ClientTimeout(
            total=remaining,
            sock_connect=min(30.0, remaining),
        )
        try:
            async with aiohttp.ClientSession(timeout=client_timeout) as session:
                async with session.post(
                    target.rest_uri, json=payload, headers=headers
                ) as response:
                    body = await response.text()
                    if response.status >= 400:
                        raise RuntimeError(
                            f"VM control server HTTP {response.status}: "
                            f"{body.strip()[:300]}"
                        )
                    data = _parse_sse_json_response(body)
                    if data is None:
                        raise RuntimeError(
                            f"Server returned malformed response: "
                            f"{body.strip()[:300]}"
                        )
                    if not data.get("success", False):
                        err = data.get("error") or "Failed to run command"
                        msg = data.get("message")
                        detail = f"{err}: {msg}" if msg else str(err)
                        raise RuntimeError(detail)
                    raw_rc = data.get("return_code")
                    if raw_rc is None:
                        raw_rc = data.get("returncode", 0)
                    return _RestCommandResult(
                        stdout=data.get("stdout", "") or "",
                        stderr=data.get("stderr", "") or "",
                        returncode=0 if raw_rc is None else int(raw_rc),
                    )
        except asyncio.TimeoutError:
            raise
        except aiohttp.ClientConnectorError as exc:
            # Connection failed before the HTTP request was sent — safe to retry.
            if attempt >= len(_CONNECT_RETRY_DELAYS):
                raise RuntimeError(
                    f"Connection refused by VM control server: {exc}"
                ) from exc
            delay = min(
                _CONNECT_RETRY_DELAYS[attempt],
                max(0.0, deadline - time.monotonic() - 0.5),
            )
            if delay <= 0:
                raise asyncio.TimeoutError(
                    f"exec timed out after {timeout_seconds}s"
                ) from exc
            logger.warning(
                "exec: VM control server connect failed (attempt %d/%d), "
                "retrying in %.1fs: %s",
                attempt + 1,
                len(_CONNECT_RETRY_DELAYS) + 1,
                delay,
                exc,
            )
            await asyncio.sleep(delay)
        except aiohttp.ClientError as exc:
            # Request may have already started on the VM — do NOT retry.
            raise RuntimeError(
                f"Connection lost during command: {exc}"
            ) from exc

    raise RuntimeError("Connection refused by VM control server")


# ---------------------------------------------------------------------------
# ExecTool
# ---------------------------------------------------------------------------


@register_tool("exec")
class ExecTool(BaseTool):
    """Run a single non-GUI shell command inside the remote VM.

    Uses ``interface.run_command`` (cmd.exe on Windows, ``/bin/sh`` on POSIX).
    Adapted from OpenClaw ``createExecTool`` (bash-tools.exec.ts) — foreground
    happy path only.
    """

    def __init__(
        self,
        interface: "BaseComputerInterface",
        workspace_root: Optional[str] = None,
        max_output_chars: Optional[int] = None,
        default_timeout: Optional[int] = None,
        cfg: Optional[dict] = None,
    ):
        self.interface = interface
        self.workspace_root = workspace_root
        self.max_output_chars = (
            int(max_output_chars)
            if isinstance(max_output_chars, (int, float)) and max_output_chars > 0
            else _DEFAULT_MAX_OUTPUT_CHARS
        )
        self.default_timeout = _resolve_timeout(default_timeout, _DEFAULT_TIMEOUT_SECONDS)
        if workspace_root is None:
            logger.info("ExecTool: workspace_root is None — permissive cwd policy")
        super().__init__(cfg)

    @property
    def description(self) -> str:
        return (
            "Run a single non-GUI shell command inside the remote VM and return "
            "stdout/stderr/exit_code. cmd.exe on Windows, /bin/sh on POSIX. "
            "GUI apps block until they exit — use the computer tool for GUI work."
        )

    @property
    def parameters(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": (
                        "Shell command to run. On Windows prefer direct executables "
                        "(dir, type, where, python3); use `powershell -NoProfile "
                        "-Command \"...\"` explicitly for PowerShell."
                    ),
                },
                "cwd": {
                    "type": "string",
                    "description": (
                        "Working directory on the VM. Must resolve inside the task "
                        "workspace. Emulated via a `cd` prefix — no RPC field."
                    ),
                },
                "timeout": {
                    "type": "number",
                    "description": (
                        f"Client-side timeout in seconds (default "
                        f"{_DEFAULT_TIMEOUT_SECONDS}, max {_MAX_TIMEOUT_SECONDS}). "
                        "On expiry the VM-side process may keep running."
                    ),
                },
            },
            "required": ["command"],
        }

    def call(self, params: Union[str, dict], **kwargs) -> dict:
        return _run_async(self.acall(params))

    async def acall(self, params: Union[str, dict]) -> dict:
        try:
            parsed = self._verify_json_format_args(params)
            command = _get_required_str(parsed, "command", "exec")
            cwd_raw = parsed.get("cwd")
            cwd: Optional[str] = None
            if cwd_raw is not None:
                if not isinstance(cwd_raw, str) or not cwd_raw.strip():
                    raise ValueError('exec: "cwd" must be a non-empty string when provided')
                cwd = cwd_raw
                _assert_within_workspace(cwd, self.workspace_root)
            timeout_seconds = _resolve_timeout(parsed.get("timeout"), self.default_timeout)
        except ValueError as e:
            return {"success": False, "error": f"Error: {e}"}

        return await _run_tool_execute(
            self._execute(command, cwd, timeout_seconds),
            logger,
            f"exec tool failure for {command!r}",
        )

    async def _invoke_run_command(
        self,
        wrapped: str,
        timeout_seconds: int,
    ) -> Any:
        """Invoke ``self.interface.run_command`` with safe timeout handling."""
        if _run_command_supports_timeout(self.interface):
            try:
                return await asyncio.wait_for(
                    self.interface.run_command(
                        wrapped, timeout=timeout_seconds
                    ),
                    timeout=timeout_seconds + 15,
                )
            except TypeError as exc:
                if "timeout" not in str(exc):
                    raise
        if _can_use_direct_rest(self.interface):
            return await asyncio.wait_for(
                _invoke_rest_run_command(
                    _unwrap_interface(self.interface),
                    wrapped,
                    timeout_seconds,
                ),
                timeout=timeout_seconds + 5,
            )
        return await asyncio.wait_for(
            self.interface.run_command(wrapped),
            timeout=timeout_seconds,
        )

    async def _execute(
        self,
        command: str,
        cwd: Optional[str],
        timeout_seconds: int,
    ) -> dict:
        wrapped = _wrap_with_cwd(command, cwd)
        t0 = time.monotonic()
        try:
            result = await self._invoke_run_command(wrapped, timeout_seconds)
        except TimeoutError:
            duration_ms = int((time.monotonic() - t0) * 1000)
            return {
                "success": False,
                "status": "failed",
                "error": (
                    f"Error: exec timed out after {timeout_seconds}s "
                    f"(VM-side process may still be running; "
                    f"{_TIMEOUT_CLEANUP_HINT})"
                ),
                "timed_out": True,
                "duration_ms": duration_ms,
                "cwd": cwd,
            }
        except RuntimeError as e:
            err_str = str(e)
            err_lower = err_str.lower()
            duration_ms = int((time.monotonic() - t0) * 1000)
            if (
                "timed out" in err_lower
                or "timeout" in err_lower
                or "aborted" in err_lower
            ):
                return {
                    "success": False,
                    "status": "failed",
                    "error": (
                        f"Error: exec timed out after {timeout_seconds}s "
                        f"({err_str}; {_TIMEOUT_CLEANUP_HINT})"
                    ),
                    "timed_out": True,
                    "duration_ms": duration_ms,
                    "cwd": cwd,
                }
            if (
                "request failed" in err_lower
                or "connection lost" in err_lower
                or "connection refused" in err_lower
            ):
                return {
                    "success": False,
                    "status": "failed",
                    "error": (
                        f"Error: VM control server connection failed "
                        f"({err_str}). The server may be restarting or busy "
                        "— wait briefly and inspect VM process state before "
                        "retrying; never run blanket killall/pkill/taskkill "
                        "on python."
                    ),
                    "duration_ms": duration_ms,
                    "cwd": cwd,
                }
            raise

        duration_ms = int((time.monotonic() - t0) * 1000)
        stdout_raw = getattr(result, "stdout", "") or ""
        stderr_raw = getattr(result, "stderr", "") or ""
        raw_rc = getattr(result, "returncode", None)
        if raw_rc is None:
            raw_rc = getattr(result, "return_code", 0)
        exit_code = 0 if raw_rc is None else int(raw_rc)

        stdout, out_truncated = _truncate_middle(stdout_raw, self.max_output_chars)
        stderr, err_truncated = _truncate_middle(stderr_raw, self.max_output_chars)
        truncated = out_truncated or err_truncated

        status = "completed" if exit_code == 0 else "failed"
        return {
            "success": True,
            "status": status,
            "exit_code": exit_code,
            "duration_ms": duration_ms,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": truncated,
            "cwd": cwd,
        }
