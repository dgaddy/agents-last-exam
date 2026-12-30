"""ClaudeCodeDeployer — drives the @anthropic-ai/claude-code CLI.

This deployer is **pure Python stdlib** — it uses ``subprocess`` /
``pathlib`` / ``os`` / ``asyncio`` directly. Whatever substrate the
framework's :class:`BaseExecutor` places the deployer in (sandbox VM /
docker container / host process), the agent code is identical: it just
spawns the local ``claude`` CLI and waits.

Responsibilities (claude-code-specific only):

* probe the ``claude`` binary is on PATH
* write the cua MCP config the CLI reads via ``--mcp-config``
* compose the OpenRouter-vs-Anthropic env var dance
* spawn the CLI with stdin from ``prompt.txt``, stdout to
  ``transcript.jsonl``, stderr to ``stderr.log``
* poll the process, time-bound it, surface failure diagnostics
* :meth:`parse_artifacts` — host-side, reads gathered transcript.jsonl
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import ClassVar

from ale_run.base_interface import (
    AgentRunResult,
    BaseAgentDeployer,
    ContentPart,
    ImageSource,
    Observation,
    StepMetrics,
    ToolCall,
    ToolResult,
    TrajectoryBuilder,
)

from .config import ClaudeCodeConfig
from .telemetry import ClaudeCodeOtelCollector, recover_telemetry_artifacts

logger = logging.getLogger(__name__)


_POLL_INTERVAL_S = 2.0
_TERM_GRACE_S = 2.0

_VERSION_RE = re.compile(r"(\d+\.\d+\.\d+)")


def _expected_version(npm_spec: str | None) -> str | None:
    """Parse the pinned version out of ``cli_version``.

    ``"@anthropic-ai/claude-code@2.1.170"`` → ``"2.1.170"``. Returns ``None``
    for unpinned specs (``"@anthropic-ai/claude-code"``), in which case
    whatever is already installed is accepted.
    """
    if not npm_spec:
        return None
    m = _VERSION_RE.search(npm_spec.rsplit("@", 1)[-1])
    return m.group(1) if m else None


def _find_claude_shim(prefix: str) -> str | None:
    """Locate the npm-installed claude shim under our install prefix.

    npm drops the shim in ``<prefix>/bin/claude`` on Linux and directly in
    ``<prefix>\\claude.cmd`` on Windows. Resolving it explicitly (instead of
    ``shutil.which``) makes the freshly-installed copy authoritative even
    when an older claude elsewhere on PATH would shadow it (e.g. a pre-baked
    copy in ``AppData\\Roaming\\npm``).
    """
    for cand in (
        os.path.join(prefix, "bin", "claude"),     # Linux
        os.path.join(prefix, "claude.cmd"),        # Windows
        os.path.join(prefix, "bin", "claude.cmd"),
    ):
        if os.path.exists(cand):
            return cand
    return None


def _installed_version(claude_path: str) -> str | None:
    """Best-effort ``claude --version`` → ``X.Y.Z``; ``None`` if unreadable.

    stdin=DEVNULL so the probe never blocks on a TTY check (on Windows the
    first exec of a freshly-baked claude.EXE can hang on Defender scan +
    stdin); 60s gives cold-image first-exec headroom.
    """
    try:
        probe = subprocess.run(
            [claude_path, "--version"],
            capture_output=True, text=True, timeout=60,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = _VERSION_RE.search((probe.stdout or "") + (probe.stderr or ""))
    return m.group(1) if probe.returncode == 0 and m else None


class ClaudeCodeDeployer(BaseAgentDeployer):
    """Stdlib-only deployer for the @anthropic-ai/claude-code CLI."""

    default_executor: ClassVar[str] = "sandbox"
    supported_executors: ClassVar[frozenset[str]] = frozenset({"sandbox"})
    # otel_requests.jsonl is the raw OTLP write-ahead log: mirror it incrementally
    # off the sandbox so long tasks do not depend solely on the final gather.
    # The derived telemetry.jsonl / telemetry_summary.json are rebuilt from it in
    # parse_artifacts, so they are deliberately NOT hot.
    hot_artifacts: ClassVar[tuple[str, ...]] = (
        "transcript.jsonl",
        "stderr.log",
        "otel_requests.jsonl",
    )

    @property
    def version(self) -> str | None:
        cfg: ClaudeCodeConfig = self.config  # type: ignore[assignment]
        return cfg.cli_version

    # =========================================================================
    # install
    # =========================================================================

    async def _auto_install_cli(self) -> None:
        """Install claude CLI via npm; bootstrap node+npm if missing."""
        cfg: ClaudeCodeConfig = self.config  # type: ignore[assignment]
        npm = shutil.which("npm") or shutil.which("npm.cmd")
        if not npm:
            from ale_run.agents._bootstrap import ensure_npm
            npm = await ensure_npm()
        home = os.path.expanduser("~")
        prefix = os.path.join(home, ".local")
        env = {**os.environ, "npm_config_cache": os.path.join(home, ".npm-ale")}
        # cfg.cli_version is the full npm spec, e.g.
        # "@anthropic-ai/claude-code@2.1.170". --force so a same-version
        # residue under the prefix is overwritten cleanly.
        pkg = cfg.cli_version or "@anthropic-ai/claude-code"
        # 300s is too short for a COLD npm install on Windows (no pre-baked CLI,
        # empty cache) — e.g. the ale-win-server image, which (unlike ale-win10)
        # doesn't bake the claude CLI, needs ~5-10 min. Allow 15 min.
        proc = await asyncio.to_thread(
            subprocess.run,
            [npm, "install", "-g", "--force", "--prefix", prefix, pkg],
            capture_output=True, text=True, timeout=900, env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"npm install -g {pkg} failed "
                f"(rc={proc.returncode}): {(proc.stderr or '')[:500]}"
            )
        # npm drops the claude shim in <prefix>/bin on Linux and directly in
        # <prefix> on Windows. Prepend both UNCONDITIONALLY so our freshly
        # installed copy wins over any pre-baked claude elsewhere on PATH —
        # a membership check is not enough: the dir may already be on PATH
        # but BEHIND the dir holding a stale baked copy (seen on ale-win10,
        # where AppData\Roaming\npm shadowed ~/.local).
        for bin_dir in (prefix, os.path.join(prefix, "bin")):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        logger.info("claude_code: auto-installed via npm — %s", (proc.stdout or "").strip()[-200:])

    async def install(self) -> None:
        cfg: ClaudeCodeConfig = self.config  # type: ignore[assignment]
        sandbox = self.executor.sandbox
        is_linux = sandbox.is_linux

        # 1. Discover the claude binary and decide whether to (re)install.
        # Reinstall when EITHER:
        #   • claude is not found at all, or
        #   • its --version is STALE vs the version pinned in cli_version.
        # The stale check is what lets a cli_version bump ship onto images
        # with an older claude pre-baked: the next run detects the mismatch
        # and installs the pinned version under ~/.local, prepended on PATH
        # so it shadows the baked copy.
        claude_path = shutil.which("claude")
        expected = _expected_version(cfg.cli_version)
        installed = (
            await asyncio.to_thread(_installed_version, claude_path)
            if claude_path else None
        )
        stale = bool(expected and installed != expected)
        if not claude_path or stale:
            if claude_path:
                logger.info(
                    "claude_code: installed version %s != expected %s — "
                    "installing pinned version", installed, expected,
                )
            else:
                logger.info("claude_code: 'claude' not on PATH, installing via npm …")
            await self._auto_install_cli()
            # Resolve the shim under OUR prefix explicitly — which() may
            # still surface a stale baked copy from elsewhere on PATH.
            home = os.path.expanduser("~")
            claude_path = (
                _find_claude_shim(os.path.join(home, ".local"))
                or shutil.which("claude")
            )
            if not claude_path:
                raise RuntimeError(
                    "ClaudeCodeDeployer: 'claude' still not found after "
                    f"npm install -g {cfg.cli_version}"
                )
            installed = await asyncio.to_thread(_installed_version, claude_path)
            if expected and installed != expected:
                raise RuntimeError(
                    f"ClaudeCodeDeployer: post-install version {installed} "
                    f"still != expected {expected} (path {claude_path})"
                )
        else:
            logger.info(
                "claude_code: reusing installed claude %s (version %s)",
                claude_path, installed or "unknown",
            )
        self._claude_path = claude_path
        self.actual_cli_version = installed
        self.cli_source = (
            "official" if (cfg.cli_version or "").startswith("@anthropic-ai/claude-code") else "custom"
        )
        logger.info("claude_code: claude CLI ok — version %s", installed or "unknown")

        # 3. Make work_dir.
        wd = Path(self.executor.work_dir)
        wd.mkdir(parents=True, exist_ok=True)

        # 4. Ensure the cua MCP bridge is installed at sandbox.mcp_server_dir
        # (idempotent: no-op when prebaked, install when missing).
        from ale_run.agents._bootstrap import cua_bridge_env, ensure_cua_mcp_server
        await ensure_cua_mcp_server(sandbox)

        # 5. MCP config. Paths reference the sandbox's baked node +
        # mcp_server_dir — these are valid because the deployer runs INSIDE
        # the sandbox (SandboxExecutor) and the cua MCP server is on the
        # same machine. CUA_SERVER_URL points the bridge at the image's
        # cua-server port (the bridge otherwise defaults to 5000).
        mcp_config = {
            "mcpServers": {
                "cua": {
                    "command": sandbox.node,
                    "args": [self._join(sandbox.mcp_server_dir, "src", "index.js",
                                        is_linux=is_linux)],
                    "env": cua_bridge_env(self.executor),
                },
            },
        }
        mcp_path = wd / "mcp_config.json"
        mcp_path.write_text(json.dumps(mcp_config, indent=2), encoding="utf-8")
        logger.info("claude_code: mcp_config staged at %s", mcp_path)

    # =========================================================================
    # launch
    # =========================================================================

    async def launch(self, prompt: str) -> AgentRunResult:
        cfg: ClaudeCodeConfig = self.config  # type: ignore[assignment]
        wd = Path(self.executor.work_dir)
        wd.mkdir(parents=True, exist_ok=True)

        prompt_file = wd / "prompt.txt"
        transcript_file = wd / "transcript.jsonl"
        stderr_log = wd / "stderr.log"
        pid_file = wd / "claude.pid"
        mcp_config = wd / "mcp_config.json"
        collector = ClaudeCodeOtelCollector(wd) if cfg.otel_enabled else None

        # Reset prior-run files so the puller's "rotation detected" logic
        # sees a clean slate.
        for f in (transcript_file, stderr_log, pid_file):
            if f.exists():
                try:
                    f.unlink()
                except OSError:
                    pass

        prompt_file.write_text(prompt, encoding="utf-8")

        argv = self._build_argv(
            claude_path=self._claude_path,
            cfg=cfg,
            mcp_config=str(mcp_config),
        )
        # Start the run-local OTLP receiver BEFORE composing env, so its
        # endpoint can be injected into the CLI's telemetry env vars.
        otel_endpoint: str | None = None
        if collector is not None:
            collector.start()
            otel_endpoint = collector.endpoint
            logger.info("claude_code: OTel collector listening at %s", otel_endpoint)
        env = self._build_env(cfg, otel_endpoint=otel_endpoint)

        import sys

        t0 = time.monotonic()
        proc: subprocess.Popen | None = None
        cli_job = None
        linux_tree = None
        natural_exit: int | None = None
        terminal_event: str | None = None

        if sys.platform == "linux":
            try:
                from ale_run.executors._sandbox_entry import _LinuxProcessTree
                linux_tree = _LinuxProcessTree()
            except Exception as exc:  # noqa: BLE001
                logger.debug("claude_code: child subreaper unavailable: %s", exc)

        async def _reap_claude_tree(grace_s: float) -> None:
            if cli_job is not None:
                try:
                    await asyncio.to_thread(cli_job.stop)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("claude_code: Windows Job cleanup warning: %s", exc)
            elif os.name == "nt":
                if proc is not None and proc.poll() is None:
                    try:
                        await asyncio.to_thread(
                            subprocess.run,
                            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            timeout=30,
                        )
                    except Exception:  # noqa: BLE001
                        pass
            elif proc is not None and hasattr(os, "killpg"):
                import signal  # POSIX-only
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except (ProcessLookupError, OSError):
                    pass
                deadline = time.monotonic() + grace_s
                while time.monotonic() < deadline:
                    proc.poll()
                    try:
                        os.killpg(proc.pid, 0)
                    except (ProcessLookupError, OSError):
                        break
                    await asyncio.sleep(0.05)
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
            if proc is not None:
                if proc.poll() is None:
                    try:
                        proc.kill()
                    except (ProcessLookupError, OSError):
                        pass
                try:
                    await asyncio.wait_for(asyncio.to_thread(proc.wait), timeout=10.0)
                except (asyncio.TimeoutError, OSError):
                    pass
            if linux_tree is not None:
                try:
                    await asyncio.to_thread(linux_tree.stop)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("claude_code: Linux process tree cleanup warning: %s", exc)

        try:
            with open(prompt_file, "rb") as pin, \
                 open(transcript_file, "wb") as tout, \
                 open(stderr_log, "wb") as terr:
                proc = subprocess.Popen(
                    argv,
                    stdin=pin,
                    stdout=tout,
                    stderr=terr,
                    env=env,
                    cwd=str(wd),
                    start_new_session=True if hasattr(os, "setsid") else False,
                )
            if os.name == "nt":
                try:
                    from ale_run.executors._sandbox_entry import _WindowsJob
                    cli_job = _WindowsJob()
                    try:
                        cli_job.assign(proc.pid)
                    except OSError:
                        cli_job.stop()
                        cli_job = None
                except Exception as exc:  # noqa: BLE001
                    logger.warning("claude_code: Windows Job setup failed: %s", exc)
                    cli_job = None
            pid_file.write_text(str(proc.pid), encoding="ascii")
            logger.info("claude_code: spawned pid=%s argv0=%s", proc.pid, argv[0])

            terminal_seen_at: float | None = None
            last_tx_size = -1
            while proc.poll() is None:
                try:
                    tx_size = transcript_file.stat().st_size
                except OSError:
                    tx_size = -1
                if tx_size != last_tx_size:
                    last_tx_size = tx_size
                    ev_type = _claude_terminal_event(transcript_file)
                    if ev_type is not None:
                        if terminal_seen_at is None or ev_type != terminal_event:
                            terminal_seen_at = time.monotonic()
                        terminal_event = ev_type
                    else:
                        terminal_event = None
                        terminal_seen_at = None
                if (
                    terminal_seen_at is not None
                    and time.monotonic() - terminal_seen_at >= _CLAUDE_FINAL_EXIT_GRACE_S
                ):
                    logger.info(
                        "claude_code: %s observed and process still alive after %.0fs; "
                        "reaping process tree",
                        terminal_event,
                        _CLAUDE_FINAL_EXIT_GRACE_S,
                    )
                    break
                await asyncio.sleep(_POLL_INTERVAL_S)
        finally:
            natural_exit = proc.poll() if proc is not None else None
            reap_grace_s = _TERM_GRACE_S if natural_exit is None else 1.0
            cleanup = asyncio.create_task(_reap_claude_tree(reap_grace_s))
            cancelled = False
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError:
                    cancelled = True
            try:
                cleanup.result()
            finally:
                if collector is not None:
                    collector.stop()
            if cancelled:
                raise asyncio.CancelledError

        duration_s = time.monotonic() - t0
        terminal_event = _claude_terminal_event(transcript_file) or terminal_event
        if natural_exit is not None:
            exit_code = natural_exit
            if exit_code == 0 and terminal_event == "result_error":
                exit_code = 1
        elif terminal_event == "result_ok":
            exit_code = 0
        elif terminal_event == "result_error":
            exit_code = (
                proc.returncode
                if (proc is not None and proc.returncode not in (None, 0))
                else 1
            )
        else:
            exit_code = proc.returncode if proc is not None else 1
        status = "completed" if exit_code == 0 else "failed"
        error: str | None = None
        if status == "failed":
            error = self._diagnose_failure(
                stderr_log=stderr_log,
                transcript=transcript_file,
                exit_code=exit_code,
            )
        return AgentRunResult(
            status=status,
            pid=proc.pid,
            exit_code=exit_code,
            transcript_path=str(transcript_file),
            stderr_path=str(stderr_log),
            duration_s=duration_s,
            error=error,
        )

    # =========================================================================
    # internals
    # =========================================================================

    @staticmethod
    def _join(*parts: str, is_linux: bool) -> str:
        """OS-aware path join in the substrate convention."""
        sep = "/" if is_linux else "\\"
        head = parts[0].rstrip("/\\")
        tail = sep.join(p.strip("/\\") for p in parts[1:])
        return f"{head}{sep}{tail}" if tail else head

    @staticmethod
    def _build_argv(
        *, claude_path: str, cfg: ClaudeCodeConfig, mcp_config: str,
    ) -> list[str]:
        argv = [
            claude_path,
            "-p", "-",
            "--output-format", "stream-json", "--verbose",
            "--mcp-config", mcp_config,
            "--strict-mcp-config",
            "--model", cfg.model,
        ]
        if cfg.effort_level:
            # Reasoning-effort for adaptive-thinking Claude models (→ API
            # output_config.effort). A CLI flag like --model, not an env var.
            argv += ["--effort", cfg.effort_level]
        if cfg.max_turns is not None and cfg.max_turns >= 0:
            argv += ["--max-turns", str(cfg.max_turns)]
        if cfg.max_budget_usd is not None:
            argv += ["--max-budget-usd", str(cfg.max_budget_usd)]
        if cfg.dangerously_skip_permissions:
            argv += ["--dangerously-skip-permissions"]
        for tool in cfg.disabled_tools:
            argv += ["--disallowedTools", tool]
        return argv

    def _build_env(
        self, cfg: ClaudeCodeConfig, *, otel_endpoint: str | None = None,
    ) -> dict[str, str]:
        """Compose the env dict subprocess will see.

        OpenRouter remap mirrors the previous shell-script logic, just in
        Python so it works identically on linux + windows.
        """
        env = os.environ.copy()
        # Inject framework-supplied env (api keys, base URLs) on top —
        # _sandbox_entry already merged these into os.environ when
        # running in sandbox; this is a belt-and-braces overwrite for
        # the local executor case where install() may not have triggered it.
        for k, v in (self.executor.env or {}).items():
            env[k] = v

        if cfg.context_window is not None:
            env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(cfg.context_window)
        if cfg.auto_compact_token_limit is not None:
            env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(cfg.auto_compact_token_limit)

        # Extended-thinking budget — pin it explicitly via Claude Code's
        # documented MAX_THINKING_TOKENS env var. The CLI already defaults to
        # extended thinking (31999 cap); setting it makes the reasoning level
        # explicit + tunable (parity with codex's reasoning_effort=high).
        # None ⇒ omit the thinking param entirely via Claude Code's
        # CLAUDE_CODE_DISABLE_THINKING=1. Required for adaptive-thinking
        # models (fable-5) over OpenRouter: the CLI otherwise sends
        # thinking={type:"adaptive"}, which the gateway mangles into
        # thinking={type:"disabled"} upstream → 400 ("thinking.type.disabled
        # is not supported"). With the param absent the provider applies the
        # model's native adaptive thinking (the model still thinks).
        # Verified via request capture + e2e tool flow on 2.1.170.
        #
        # When effort_level is set, --effort is the reasoning control: skip the
        # legacy MAX_THINKING_TOKENS/budget path entirely (budget_tokens is
        # removed → 400 on Opus 4.7/4.8) and leave thinking to the model's
        # adaptive default — don't disable it.
        if cfg.effort_level:
            env.pop("MAX_THINKING_TOKENS", None)
            env.pop("CLAUDE_CODE_DISABLE_THINKING", None)
        elif cfg.max_thinking_tokens is not None:
            env["MAX_THINKING_TOKENS"] = str(cfg.max_thinking_tokens)
            env.pop("CLAUDE_CODE_DISABLE_THINKING", None)
        else:
            env.pop("MAX_THINKING_TOKENS", None)
            env["CLAUDE_CODE_DISABLE_THINKING"] = "1"

        if cfg.max_output_tokens is not None:
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(cfg.max_output_tokens)
        else:
            env.pop("CLAUDE_CODE_MAX_OUTPUT_TOKENS", None)

        # Provider-driven routing (explicit, not key-presence heuristic).
        if cfg.provider == "openrouter":
            # A literal cfg.api_key (travels with the serialized config) takes
            # precedence over OPENROUTER_API_KEY and avoids env collisions.
            token = cfg.api_key or env.get("OPENROUTER_API_KEY")
            if not token:
                raise RuntimeError(
                    "claude_code: provider=openrouter but neither config "
                    "api_key nor OPENROUTER_API_KEY is set"
                )
            env["ANTHROPIC_BASE_URL"] = cfg.base_url or "https://openrouter.ai/api"
            env["ANTHROPIC_AUTH_TOKEN"] = token
            env["ANTHROPIC_API_KEY"] = ""
        elif cfg.provider == "direct":
            key = cfg.api_key or env.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError(
                    "claude_code: provider=direct but neither config api_key "
                    "nor ANTHROPIC_API_KEY is set"
                )
            env["ANTHROPIC_API_KEY"] = key
            env.pop("ANTHROPIC_AUTH_TOKEN", None)
            if cfg.base_url:
                env["ANTHROPIC_BASE_URL"] = cfg.base_url
        else:
            raise RuntimeError(
                f"claude_code: unknown provider {cfg.provider!r} "
                "(expected 'openrouter' or 'direct')"
            )

        # Pin all Claude Code model aliases to cfg.model so auxiliary calls
        # (session titles, fast-tier tasks, subagents) and refusal fallbacks
        # stay on the evaluated model instead of hitting 403s or contaminating
        # the run with other models.
        if cfg.model:
            env["ANTHROPIC_MODEL"] = cfg.model
            env["ANTHROPIC_SMALL_FAST_MODEL"] = cfg.model
            env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = cfg.model
            env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = cfg.model
            env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = cfg.model
            env["CLAUDE_CODE_SUBAGENT_MODEL"] = cfg.model

        if cfg.effort_level:
            env["CLAUDE_CODE_EFFORT_LEVEL"] = str(cfg.effort_level)
        else:
            env.pop("CLAUDE_CODE_EFFORT_LEVEL", None)

        env.setdefault("IS_SANDBOX", "1")
        env.setdefault("DISABLE_AUTOUPDATER", "1")
        env.setdefault("DISABLE_ERROR_REPORTING", "1")
        env.setdefault("DISABLE_BUG_COMMAND", "1")
        env.setdefault("CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY", "1")
        env.setdefault("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", "1")
        env.setdefault("CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK", "1")
        env.setdefault("CLAUDE_CODE_DISABLE_BACKGROUND_TASKS", "1")
        env.setdefault("CLAUDE_STREAM_IDLE_TIMEOUT_MS", "3600000")
        env.setdefault("CLAUDE_BYTE_STREAM_IDLE_TIMEOUT_MS", "3600000")
        env.setdefault("API_TIMEOUT_MS", "3600000")
        env.setdefault("API_FORCE_IDLE_TIMEOUT", "0")
        env.setdefault("MCP_TIMEOUT", "300000")
        env.setdefault("MCP_TOOL_TIMEOUT", "900000")
        env.setdefault("MAX_MCP_OUTPUT_TOKENS", "100000")
        env.setdefault("BASH_DEFAULT_TIMEOUT_MS", "1800000")
        env.setdefault("BASH_MAX_TIMEOUT_MS", "3600000")

        # Isolate per-attempt Claude config outside work_dir so gather_dir does
        # not pull file-history / duplicate session trees over CUA HTTP.
        work_dir = self.executor.work_dir if self.executor is not None else None
        if work_dir:
            run_tag = os.path.basename(os.path.abspath(str(work_dir))) or "run"
            claude_cfg_dir = os.path.join(
                os.path.expanduser("~"), ".claude-ale", run_tag
            )
            os.makedirs(claude_cfg_dir, exist_ok=True)
            env["CLAUDE_CONFIG_DIR"] = claude_cfg_dir

        env.setdefault("DISABLE_TELEMETRY", "1")
        env.setdefault("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1")

        if otel_endpoint is not None:
            env.pop("OTEL_SDK_DISABLED", None)
            env.update({
                "CLAUDE_CODE_ENABLE_TELEMETRY": "1",
                "OTEL_LOGS_EXPORTER": "otlp",
                "OTEL_METRICS_EXPORTER": "otlp",
                "OTEL_TRACES_EXPORTER": "none",
                "OTEL_EXPORTER_OTLP_PROTOCOL": "http/json",
                "OTEL_EXPORTER_OTLP_ENDPOINT": otel_endpoint,
                "OTEL_LOGS_EXPORT_INTERVAL": "1000",
                "OTEL_METRIC_EXPORT_INTERVAL": "10000",
                "OTEL_LOG_USER_PROMPTS": "1",
                "OTEL_LOG_TOOL_DETAILS": "1",
            })
        return env

    def _diagnose_failure(
        self, *, stderr_log: Path, transcript: Path, exit_code: int | None,
    ) -> str:
        """Build a diagnostic string from log files (best-effort reads)."""
        parts = [f"agent failed (rc={exit_code})"]
        stderr_text = _read_text_tolerant(stderr_log)
        tx_text = _read_text_tolerant(transcript)
        result_error = _extract_claude_result_error(tx_text)
        if result_error:
            if result_error.startswith("subtype=") and " | " not in result_error:
                trailing_err = _extract_claude_trailing_error(tx_text)
                if trailing_err:
                    result_error = f"{result_error} | {trailing_err}"
            parts.append(f"result: {result_error[:600]}")
        parts.append(f"stderr={len(stderr_text)}B transcript={len(tx_text)}B")
        if result_error:
            diag_lower = result_error.lower()
            if "claude_code_version_too_old" in diag_lower or (
                "does not support this model; version" in diag_lower
            ):
                parts.append("claude_code_version_too_old")
            elif (
                '"authentication_failed"' in result_error
                or "authentication_failed" in diag_lower
                or '"user not found"' in diag_lower
            ):
                parts.append("LLM auth failed (check api keys)")
            elif '"error_status":429' in result_error or "rate_limit_error" in diag_lower:
                parts.append("LLM rate-limited")
            elif '"error_status":5' in result_error or "overloaded_error" in diag_lower:
                parts.append("LLM upstream 5xx")
        else:
            if stderr_text.strip():
                parts.append(f"stderr tail: ...{stderr_text[-800:]}")
            tx_tail = tx_text[-4000:]
            stderr_tail = stderr_text[-4000:]
            tail_raw = tx_tail + " " + stderr_tail
            tail_lower = tail_raw.lower()
            if "claude_code_version_too_old" in tail_lower or (
                "does not support this model; version" in tail_lower
            ):
                parts.append("claude_code_version_too_old")
            elif (
                '"authentication_failed"' in tail_raw
                or '"user not found"' in tail_lower
            ):
                parts.append("LLM auth failed (check api keys)")
            elif '"error_status":429' in tail_raw or '"rate_limit_error"' in tail_lower:
                parts.append("LLM rate-limited")
            elif '"error_status":5' in tail_raw or '"overloaded_error"' in tail_lower:
                parts.append("LLM upstream 5xx")
            elif (
                '"type":"result"' not in tx_tail
                and '"type": "result"' not in tx_tail
                and _claude_terminal_event(transcript) is None
                and exit_code != 0
            ):
                parts.append("agent never produced result event")
            if tx_text.strip():
                parts.append(f"transcript tail: ...{tx_text[-800:]}")
        return " | ".join(parts)

    # =========================================================================
    # parse_artifacts — host-side, runs on gathered transcript.jsonl
    # =========================================================================

    @classmethod
    def parse_artifacts(
        cls,
        *,
        work_dir: Path,
        config: ClaudeCodeConfig,
        run_result: AgentRunResult,
        builder: TrajectoryBuilder,
    ) -> None:
        # Rebuild derived telemetry (telemetry.jsonl / telemetry_metrics.jsonl /
        # telemetry_summary.json) from the incrementally-mirrored raw OTLP WAL,
        # so a task whose final directory gather was interrupted still yields
        # complete telemetry. Best-effort: never let it break artifact parsing.
        try:
            recover_telemetry_artifacts(work_dir)
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("claude_code: could not recover telemetry artifacts: %s", exc)

        transcript_file = work_dir / "transcript.jsonl"
        if not transcript_file.exists():
            builder.add_step(
                source="system",
                message=f"claude-code: no transcript at {transcript_file}",
                extra={"reason": "no_transcript"},
            )
            raw = ""
        else:
            raw = transcript_file.read_text(encoding="utf-8", errors="replace")
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            cls._consume_event(event, builder)

        # Usage/cost reconciliation. Claude Code reports the AUTHORITATIVE
        # cumulative usage (`usage`) + `total_cost_usd` on the final `result`
        # event. Per-message `usage` is frequently all-zero over OpenRouter (the
        # CLI doesn't get token counts back from a non-Anthropic gateway), so the
        # per-step sum alone would be 0. Add a reconciliation step carrying the
        # DELTA between the result-event cumulative and whatever per-step metrics
        # already summed, plus the full cost — so the trajectory's final_metrics
        # equal the result-event total on OpenRouter AND don't double-count on a
        # direct Anthropic run where per-message usage IS populated.
        result = builder.trajectory.extra.get("result") or {}
        ru = result.get("usage") or {}
        cost = result.get("total_cost_usd")
        if not ru:
            # The CLI can time out before emitting a result. Count only observed
            # API calls, not overlapping assistant blocks or cumulative exports.
            records = cls._read_usage_records(work_dir, config, telemetry_only=True)
            provenance = builder.trajectory.extra.setdefault("claude_code", {})
            provenance["usage_is_partial"] = True
            provenance["usage_source"] = "otel_api_calls" if records else "step_sum"
            if records:
                ru = _claude_otel_usage(records)
                provenance["observed_api_calls"] = len(records)
                costs = [record.get("cost_usd") for record in records]
                if cost is None and all(c is not None and c >= 0 for c in costs):
                    cost = sum(costs)
            if cost is None:
                builder.mark_cost_unavailable()
        if ru or cost is not None:
            builder.override_final_metrics(
                total_input_tokens=ru.get("input_tokens"),
                total_output_tokens=ru.get("output_tokens"),
                total_cache_read_tokens=ru.get("cache_read_input_tokens"),
                total_cache_creation_tokens=ru.get("cache_creation_input_tokens"),
                total_cost_usd=cost,
            )

        builder.trajectory.extra.setdefault("claude_code", {}).update({
            "exit_code": run_result.exit_code,
            "transcript_path": str(transcript_file),
            "stderr_path": run_result.stderr_path,
            "telemetry_path": str(work_dir / "telemetry.jsonl"),
            "telemetry_metrics_path": str(work_dir / "telemetry_metrics.jsonl"),
            "telemetry_summary_path": str(work_dir / "telemetry_summary.json"),
        })

    @classmethod
    def _consume_event(cls, event: dict, builder: TrajectoryBuilder) -> None:
        etype = event.get("type")
        if etype == "assistant":
            cls._consume_assistant(event, builder)
        elif etype == "user":
            cls._consume_user(event, builder)
        elif etype == "system":
            builder.trajectory.extra.setdefault("system_events", []).append(event)
        elif etype == "result":
            builder.trajectory.extra["result"] = event

    @staticmethod
    def _consume_assistant(event: dict, builder: TrajectoryBuilder) -> None:
        message = event.get("message", {}) or {}
        content_blocks = message.get("content", []) or []
        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in content_blocks:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(block.get("text", ""))
            elif btype == "thinking":
                thinking = block.get("thinking", "")
                if thinking:
                    thinking_parts.append(thinking)
            elif btype == "tool_use":
                tool_calls.append(ToolCall(
                    id=block.get("id") or "",
                    name=block.get("name") or "",
                    arguments=block.get("input") or {},
                ))
        usage = message.get("usage") or {}
        metrics = StepMetrics(
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            cache_read_tokens=usage.get("cache_read_input_tokens"),
            cache_creation_tokens=usage.get("cache_creation_input_tokens"),
        )
        builder.add_step(
            source="agent",
            message="\n".join(p for p in text_parts if p) or None,
            reasoning="\n".join(p for p in thinking_parts if p) or None,
            tool_calls=tool_calls,
            metrics=metrics,
            extra={"stop_reason": message.get("stop_reason")},
        )

    @staticmethod
    def _consume_user(event: dict, builder: TrajectoryBuilder) -> None:
        message = event.get("message", {}) or {}
        content_blocks = message.get("content", []) or []
        results: list[ToolResult] = []
        text_parts: list[str] = []
        for block in content_blocks:
            btype = block.get("type")
            if btype == "tool_result":
                content = block.get("content")
                parts: list[ContentPart] = []
                if isinstance(content, str):
                    parts.append(ContentPart(type="text", text=content))
                elif isinstance(content, list):
                    for c in content:
                        if not isinstance(c, dict):
                            continue
                        ctype = c.get("type")
                        if ctype == "text":
                            parts.append(ContentPart(type="text", text=c.get("text", "")))
                        elif ctype == "image":
                            # MCP/cua tool results return screenshots as Anthropic
                            # image blocks: {"type":"image","source":{"type":
                            # "base64","media_type":"image/png","data":"..."}}.
                            # Keep them as inline ImageSource so persist_screenshots
                            # writes them to screenshots/ and rewrites to path refs.
                            src = c.get("source") or {}
                            if src.get("type") == "base64" and src.get("data"):
                                parts.append(ContentPart(
                                    type="image",
                                    image=ImageSource(
                                        type="base64",
                                        media_type=src.get("media_type", "image/png"),
                                        data=src.get("data"),
                                    ),
                                ))
                            elif src.get("type") == "url" and src.get("url"):
                                parts.append(ContentPart(
                                    type="image",
                                    image=ImageSource(type="url", url=src.get("url")),
                                ))
                results.append(ToolResult(
                    tool_call_id=block.get("tool_use_id") or "",
                    content=parts,
                    is_error=bool(block.get("is_error")),
                ))
            elif btype == "text":
                text_parts.append(block.get("text", ""))
        builder.add_step(
            source="environment",
            message="\n".join(p for p in text_parts if p) or None,
            observation=Observation(results=results),
        )


    @classmethod
    def token_usage_records(
        cls,
        *,
        work_dir: Path,
        config: ClaudeCodeConfig,
        run_result: AgentRunResult,
    ) -> list[dict] | None:
        """Build per-call ledger records from OTel telemetry or transcript."""
        del run_result
        # The ledger runs before parse_artifacts, which does its own recovery.
        if (work_dir / "otel_requests.jsonl").is_file():
            try:
                recover_telemetry_artifacts(work_dir)
            except (OSError, ValueError, TypeError) as exc:
                logger.warning(
                    "claude_code: token_usage_records telemetry recovery failed: %s",
                    exc,
                )
        return cls._read_usage_records(work_dir, config, telemetry_only=False)

    @classmethod
    def _read_usage_records(
        cls, work_dir: Path, config: ClaudeCodeConfig, *, telemetry_only: bool,
    ) -> list[dict] | None:
        import math
        from ale_run.base_interface.token_usage import build_record

        default_model = config.model or None
        provider = config.provider or "direct"

        def _as_int(val) -> int | None:
            if val is None or isinstance(val, bool):
                return None
            if isinstance(val, float) and not math.isfinite(val):
                return None
            try:
                return int(val)
            except (TypeError, ValueError, OverflowError):
                return None

        def _as_float(val) -> float | None:
            if val is None or isinstance(val, bool):
                return None
            try:
                parsed = float(val)
            except (TypeError, ValueError):
                return None
            return parsed if math.isfinite(parsed) else None

        def _sanitize_json_value(val):
            if isinstance(val, float):
                return val if math.isfinite(val) else None
            if isinstance(val, dict):
                return {k: _sanitize_json_value(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_sanitize_json_value(v) for v in val]
            return val

        def _normalize_anthropic_disjoint(
            *,
            input_tokens,
            cache_read_tokens,
            cache_creation_tokens,
            output_tokens,
        ) -> dict[str, int | None] | None:
            i_tok = _as_int(input_tokens)
            cr_tok = _as_int(cache_read_tokens)
            cc_tok = _as_int(cache_creation_tokens)
            o_tok = _as_int(output_tokens)
            if i_tok is None and cr_tok is None and cc_tok is None and o_tok is None:
                return None
            uncached = max(0, i_tok or 0)
            cached = max(0, cr_tok or 0)
            cache_write = max(0, cc_tok or 0)
            completion = max(0, o_tok or 0)
            prompt = uncached + cached + cache_write
            if prompt == 0 and completion == 0:
                return None
            return {
                "prompt_tokens": prompt,
                "cached_tokens": cached,
                "cache_write_tokens": cache_write,
                "uncached_prompt_tokens": uncached,
                "completion_tokens": completion,
                "reasoning_tokens": None,
                "response_tokens": None,
            }

        def _role_for_query_source(query_source: str | None) -> str:
            if not query_source:
                return "agent"
            qs = query_source.lower()
            if "compact" in qs:
                return "compaction"
            if "subagent" in qs or qs.startswith("agent:") or ":agent" in qs:
                return "subagent"
            if "title" in qs or "suggestion" in qs:
                return "other"
            return "agent"

        records: list[dict] = []
        seen_requests: set[str] = set()
        summary_path = work_dir / "telemetry_summary.json"
        if summary_path.is_file():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError):
                summary = None
            api_calls = summary.get("api_calls") if isinstance(summary, dict) else None
            if isinstance(api_calls, list):
                for call in api_calls:
                    if not isinstance(call, dict):
                        continue
                    normalized = _normalize_anthropic_disjoint(
                        input_tokens=call.get("input_tokens"),
                        cache_read_tokens=call.get("cache_read_tokens"),
                        cache_creation_tokens=call.get("cache_creation_tokens"),
                        output_tokens=call.get("output_tokens"),
                    )
                    if normalized is None:
                        continue
                    qs = call.get("query_source") if isinstance(call.get("query_source"), str) else None
                    call_model = call.get("model") if isinstance(call.get("model"), str) and call.get("model") else default_model
                    req_id = call.get("request_id") if isinstance(call.get("request_id"), str) else None
                    if req_id:
                        if req_id in seen_requests:
                            continue
                        seen_requests.add(req_id)
                    started_at = call.get("started_at") if isinstance(call.get("started_at"), str) else None
                    duration_ms = _as_float(call.get("duration_ms"))
                    cost_usd = _as_float(call.get("cost_usd"))
                    raw_usage = {
                        "input_tokens": call.get("input_tokens"),
                        "cache_read_tokens": call.get("cache_read_tokens"),
                        "cache_creation_tokens": call.get("cache_creation_tokens"),
                        "output_tokens": call.get("output_tokens"),
                    }
                    records.append(build_record(
                        role=_role_for_query_source(qs),
                        model=call_model,
                        provider=provider,
                        api="messages",
                        response_id=req_id,
                        started_at=started_at,
                        latency_ms=duration_ms,
                        cost_usd=cost_usd,
                        call_site=qs,
                        usage=normalized,
                        raw_usage=_sanitize_json_value(raw_usage),
                    ))

        if records or telemetry_only:
            return records

        # Fallback: deduplicate per-message assistant usage from transcript.jsonl,
        # or fall back to cumulative result.usage if per-message usage is absent.
        transcript_file = work_dir / "transcript.jsonl"
        if not transcript_file.is_file():
            return None
        try:
            raw_tx = transcript_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        if raw_tx.startswith("\ufeff"):
            raw_tx = raw_tx[1:]

        by_msg_id: dict[str, tuple[str | None, dict, dict[str, int | None]]] = {}
        msg_order: list[str] = []
        result_event: dict | None = None
        anon_idx = 0

        for line in raw_tx.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            etype = ev.get("type")
            if etype == "result":
                result_event = ev
                continue
            if etype != "assistant":
                continue
            msg = ev.get("message")
            if not isinstance(msg, dict):
                continue
            msg_model = msg.get("model") if isinstance(msg.get("model"), str) else None
            if msg_model == "<synthetic>":
                continue
            raw_usage = msg.get("usage")
            if not isinstance(raw_usage, dict):
                continue
            normalized = _normalize_anthropic_disjoint(
                input_tokens=raw_usage.get("input_tokens"),
                cache_read_tokens=raw_usage.get("cache_read_input_tokens"),
                cache_creation_tokens=raw_usage.get("cache_creation_input_tokens"),
                output_tokens=raw_usage.get("output_tokens"),
            )
            if normalized is None:
                continue
            msg_id = msg.get("id")
            if isinstance(msg_id, str) and msg_id:
                key = msg_id
            else:
                anon_idx += 1
                key = f"__anon_{anon_idx}"
            if key not in by_msg_id:
                msg_order.append(key)
                by_msg_id[key] = (msg_model or default_model, raw_usage, normalized)
            else:
                prev_model, prev_raw, prev_norm = by_msg_id[key]
                # Keep the event with the largest output_tokens (stream-json
                # updates output_tokens on later content blocks for the same id).
                if (normalized["completion_tokens"] or 0) >= (prev_norm["completion_tokens"] or 0):
                    by_msg_id[key] = (msg_model or prev_model, raw_usage, normalized)

        for key in msg_order:
            msg_model, raw_usage, normalized = by_msg_id[key]
            records.append(build_record(
                role="agent",
                model=msg_model,
                provider=provider,
                api="messages",
                response_id=None if key.startswith("__anon_") else key,
                usage=normalized,
                raw_usage=_sanitize_json_value(raw_usage),
            ))

        if records:
            return records

        if isinstance(result_event, dict):
            ru = result_event.get("usage")
            if isinstance(ru, dict):
                normalized = _normalize_anthropic_disjoint(
                    input_tokens=ru.get("input_tokens"),
                    cache_read_tokens=ru.get("cache_read_input_tokens"),
                    cache_creation_tokens=ru.get("cache_creation_input_tokens"),
                    output_tokens=ru.get("output_tokens"),
                )
                if normalized is not None:
                    records.append(build_record(
                        role="agent",
                        model=default_model,
                        provider=provider,
                        api="messages",
                        cost_usd=_as_float(result_event.get("total_cost_usd")),
                        usage=normalized,
                        raw_usage=_sanitize_json_value(ru),
                    ))

        return records or None


def _claude_otel_usage(records: list[dict]) -> dict[str, int]:
    # Claude's input count excludes both cache reads and cache writes.
    usage = [record["usage"] for record in records]
    return {
        "input_tokens": sum(u["uncached_prompt_tokens"] for u in usage),
        "output_tokens": sum(u["completion_tokens"] for u in usage),
        "cache_read_input_tokens": sum(u["cached_tokens"] for u in usage),
        "cache_creation_input_tokens": sum(u["cache_write_tokens"] for u in usage),
    }


_CLAUDE_FINAL_EXIT_GRACE_S = 15.0


def _claude_terminal_event(transcript_file: Path) -> str | None:
    try:
        size = transcript_file.stat().st_size
        if size <= 0:
            return None
        chunk_size = 65536
        max_scan = 8 * 1024 * 1024
        with open(transcript_file, "rb") as fh:
            read_len = min(size, chunk_size)
            while True:
                fh.seek(size - read_len)
                raw = fh.read(read_len)
                raw_lines = raw.splitlines()
                if read_len < size and len(raw_lines) > 1:
                    candidate_lines = raw_lines[1:]
                elif read_len >= size or read_len >= max_scan:
                    candidate_lines = raw_lines
                else:
                    candidate_lines = []
                for raw_line in reversed(candidate_lines):
                    line = raw_line.decode("utf-8", errors="replace").lstrip("\ufeff").strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(ev, dict):
                        continue
                    if ev.get("type") == "result":
                        is_err = bool(ev.get("is_error"))
                        subtype = ev.get("subtype")
                        if is_err or (isinstance(subtype, str) and subtype and subtype != "success"):
                            return "result_error"
                        return "result_ok"
                    return None
                if read_len >= size or read_len >= max_scan:
                    return None
                read_len = min(size, max_scan, read_len * 2)
    except OSError:
        return None


def _extract_claude_result_error(tx_text: str) -> str:
    if not tx_text:
        return ""
    for line in reversed(tx_text.splitlines()):
        line = line.lstrip("\ufeff").strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict) or ev.get("type") != "result":
            continue
        subtype = ev.get("subtype")
        errors = ev.get("errors")
        err_strs = (
            [str(e).strip() for e in errors if str(e).strip()]
            if isinstance(errors, list)
            else []
        )
        is_err = (
            bool(ev.get("is_error"))
            or (isinstance(subtype, str) and bool(subtype) and subtype != "success")
            or bool(err_strs)
        )
        if not is_err:
            break
        parts: list[str] = []
        if isinstance(subtype, str) and subtype and subtype != "success":
            parts.append(f"subtype={subtype}")
        result_msg = ev.get("result")
        if isinstance(result_msg, str) and result_msg.strip():
            parts.append(result_msg.strip())
        if err_strs:
            parts.append("; ".join(err_strs))
        if parts:
            return " | ".join(parts)
        break
    return ""


def _extract_claude_trailing_error(tx_text: str) -> str:
    if not tx_text:
        return ""
    seen_result = False
    for line in reversed(tx_text.splitlines()):
        line = line.lstrip("\ufeff").strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        if etype == "result" and not seen_result:
            seen_result = True
            continue
        if etype == "assistant":
            msg = ev.get("message")
            if isinstance(msg, dict):
                texts = [
                    b.get("text", "").strip()
                    for b in (msg.get("content") or [])
                    if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
                ]
                if texts:
                    return " ".join(texts)[:600]
            return ""
        if etype == "error" or ev.get("error"):
            return json.dumps(ev)[:600]
        return ""
    return ""


def _read_text_tolerant(path: Path) -> str:
    """Best-effort text read; never raises."""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, OSError):
        return ""
