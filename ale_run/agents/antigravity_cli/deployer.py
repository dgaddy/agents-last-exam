"""AntigravityCliDeployer — drives the Google Antigravity CLI (``agy``).

Shape: in-sandbox CLI (``executor=sandbox``), same as gemini_cli/claude_code.

The default ALE integration forwards an OAuth credential file the operator
produced by logging in once on the host:

  1. host (one-time):   ``agy``  → browser login → writes
     ``~/.gemini/antigravity-cli/antigravity-oauth-token`` (contains a refresh_token).
  2. env passthrough:   the lifecycle materialises that file's content into
     ``ANTIGRAVITY_OAUTH_TOKEN`` (or passes ``ANTIGRAVITY_OAUTH_TOKEN_PATH``).
  3. install() here:    writes it back to the same path inside the sandbox and
     ``chmod 600`` it, after which ``agy`` silent-auths headlessly.

GUI comes from the cua MCP bridge declared in ``agy``'s native
``~/.gemini/config/mcp_config.json`` (NOT the gemini-cli ``settings.json``).
Modern ``agy`` releases expose an NDJSON event stream, which is captured as
``transcript.jsonl``. ALE normalizes its per-generation usage and per-tool
duration into a task-level metrics summary.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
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

_EAGER_CUA_TOOL_NAMES: tuple[str, ...] = (
    "screenshot",
    "launch_app",
    "click",
    "mouse_move",
    "mouse_down",
    "mouse_up",
    "drag",
    "scroll",
    "key",
    "key_down",
    "key_up",
    "hold_key",
    "type",
    "wait",
    "cursor_position",
    "get_screen_size",
)

_ALE_AGY_GLOBAL_RULES = """# Sandbox Environment & Execution Guidelines

1. **Web Fetching (`mcp_web_fetch`)**:
   - `mcp_web_fetch` is pre-loaded and directly callable to fetch and extract readable Markdown or text from public HTTP(S) URLs (such as documentation, tutorials, papers, or reference files) without browser automation.
   - Standard shell tools (`curl`, `wget`, `pip`/`uv`) are also available in `run_command` when downloading files or packages.

2. **Desktop GUI Interaction & Persistent GUI Applications (`mcp_cua_*`)**:
   - All desktop GUI tools (`mcp_cua_screenshot`, `mcp_cua_launch_app`, `mcp_cua_click`, `mcp_cua_type`, `mcp_cua_key`, `mcp_cua_scroll`, `mcp_cua_drag`, etc.) are pre-loaded and directly callable.
   - `mcp_cua_screenshot` attaches the captured screenshot **inline** in the tool result — inspect the attached image directly without calling `read_file` on the saved copy.
   - **CRITICAL**: Always use `mcp_cua_launch_app` (never `run_command`) to launch desktop GUI applications (such as MuseScore, LibreOffice, Chrome, FreeCAD, or Windows `.exe` GUI programs):
     - Processes spawned via `run_command` are terminated when the CLI session exits and run with non-desktop/elevated tokens on Windows (which disables Windows UAC Registry/File `VirtualStore` virtualization).
     - `mcp_cua_launch_app` launches apps in the interactive desktop user session and keeps them running after exit when a task requires an application to remain open.

3. **Command Execution & Anti-Polling (`run_command`)**:
   - `WaitMsBeforeAsync` supports up to `300000` ms (5 minutes). For compilations, simulations, numerical solvers, rendering, or test scripts expected to finish within a few minutes, set `WaitMsBeforeAsync` to `60000`–`300000` so they complete synchronously in one turn.
   - If a long command backgrounds as a task, set `NotificationTimeoutSeconds` (e.g., `60`–`180`) and wait for the completion notification; do not poll `manage_task` repeatedly or run `sleep` loops.

4. **Pre-Completion Verification**:
   - Before finishing, verify every required output file at its exact requested path:
     - Confirm files exist, are non-empty, and parse cleanly without syntax, schema, or formula errors (`#REF!`, `#DIV/0!`, `#VALUE!`, `#NAME?`, `NaN`).
     - Double-check units, rounding, column headers, row counts, and edge cases against the prompt requirements.
     - For visual, document, presentation, spreadsheet, CAD, web, or GUI deliverables, inspect rendered pages or take a fresh `mcp_cua_screenshot` to verify visual fidelity, ensure changes are saved to disk, and leave any required GUI application open if requested.
"""

from .config import AntigravityCliConfig
from .metrics import build_metrics_summary

logger = logging.getLogger(__name__)

_POLL_INTERVAL_S = 2.0
_TERM_GRACE_S = 2.0
_RETRY_BACKOFF_BASE_S = 5.0
_RETRYABLE_ERROR_SUBSTRINGS: tuple[str, ...] = (
    "error 500",
    "error 502",
    "error 503",
    "error 504",
    "error 429",
    "status code 500",
    "status code 502",
    "status code 503",
    "status code 504",
    "status code 429",
    "http 500",
    "http 502",
    "http 503",
    "http 504",
    "http 429",
    "502 bad gateway",
    "503 service unavailable",
    "504 gateway timeout",
    "model api cannot be reached",
    "remote end closed connection",
    "use of closed network connection",
    "connection closed",
    "connection reset",
    "connection refused",
    "broken pipe",
    "unexpected eof",
    ": eof",
    "stream interrupted",
    "unavailable",
    "deadline_exceeded",
    "resource_exhausted",
    "exceeded the output token limit",
    "max_tokens",
)
_NON_RETRYABLE_ERROR_SUBSTRINGS: tuple[str, ...] = (
    "individual quota reached",
    "authentication failed",
    "permission_denied",
    "permission denied",
    "unauthenticated",
    "invalid api key",
)
_RESUME_PROMPT = (
    "Your previous response hit the single-turn output token limit or encountered "
    "a transient transport error. Continue from where you left off using concise "
    "steps and tool calls to complete the task."
)
_VERSION_RE = re.compile(r"(\d+\.\d+\.\d+)")
_UPDATER_BASE_URL = "https://antigravity-cli-auto-updater-974169037036.us-central1.run.app"
_PINNED_RELEASES: dict[tuple[str, str], tuple[str, str]] = {
    ("1.4.7", "linux_amd64"): (
        (
            "https://storage.googleapis.com/antigravity-public/antigravity-cli/"
            "1.4.7-5900205422411776/linux-x64/cli_linux_x64.tar.gz"
        ),
        (
            "beda760587589f5827b0b516c3ec2c5bd5cd2e91eb0e2533807ba1e990a27dcd"
            "63aef0191e0b76fb60feab0d16eaa8210fb79842c34dd4809e257e1712edd152"
        ),
    ),
    ("1.4.7", "windows_amd64"): (
        (
            "https://storage.googleapis.com/antigravity-public/antigravity-cli/"
            "1.4.7-5900205422411776/windows-x64/cli_windows_x64.exe"
        ),
        (
            "e9e69f036ef0a9c3329cd0608474711dfdbbf62df10a98e237c9fb528daf36be"
            "21b4ee65b796b07e0f10ec266f008bb9e40a9c59ba32e4d13ca87bfeb36d3c2a"
        ),
    ),
    ("1.4.1", "linux_amd64"): (
        "https://storage.googleapis.com/antigravity-public/antigravity-cli/"
        "1.4.1-6385551759245312/linux-x64/cli_linux_x64.tar.gz",
        "e291adba20debd0f309297a58fa6355b278c6abc21cfcb2e3245783c4f3708bac"
        "14a7639600973e2d03cca5a63b842f6263e99ffe563f7460663004fee07b38c",
    ),
    ("1.4.1", "windows_amd64"): (
        "https://storage.googleapis.com/antigravity-public/antigravity-cli/"
        "1.4.1-6385551759245312/windows-x64/cli_windows_x64.exe",
        "cebd3d0940c848db88251748f29f4f33a1f06c2ffafbaeeb2b937c4552b9dbab"
        "1117cb74df420ebe35c5e239cb9f160fbe5d2c447cd685c155659028d8e47576",
    ),
    ("1.1.25", "linux_amd64"): (
        (
            "https://storage.googleapis.com/antigravity-public/antigravity-cli/"
            "1.1.25-6680093607723008/linux-x64/cli_linux_x64.tar.gz"
        ),
        (
            "c5af6d1cfc2faf3d183b3497c56cb4951067bb56e8a1d1e5a4f081875aac2b07"
            "3bd97d0eb9458b772f2ddb934222372935f48ae2c7893d7013d975afd7516e6c"
        ),
    ),
    ("1.1.25", "windows_amd64"): (
        (
            "https://storage.googleapis.com/antigravity-public/antigravity-cli/"
            "1.1.25-6680093607723008/windows-x64/cli_windows_x64.exe"
        ),
        (
            "55bfcfe11ac6196ac7c1ff440a9be96efd1bf8e2567b696d0dd92b64f53a37ae9"
            "83fcca571ff93d7b81c347cd124ba64d0769d212295504a4acd43a65f8924f2"
        ),
    ),
}

# agy stores its OAuth credential here (shared ~/.gemini home, agy-specific dir).
_TOKEN_RELPATH = (".gemini", "antigravity-cli", "antigravity-oauth-token")
_ACCOUNTS_RELPATH = (".gemini", "google_accounts.json")
_CREDENTIAL_TRANSPORT_VARS = (
    "ANTIGRAVITY_OAUTH_TOKEN",
    "ANTIGRAVITY_OAUTH_TOKEN_PATH",
    "ANTIGRAVITY_GOOGLE_ACCOUNTS",
)


def _installed_version(agy_path: str) -> str | None:
    try:
        # stdin=DEVNULL: a bare `agy --version` can otherwise wait on a TTY /
        # trip Defender on Windows.
        probe = subprocess.run(
            [agy_path, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    m = _VERSION_RE.search((probe.stdout or "") + (probe.stderr or ""))
    return m.group(1) if probe.returncode == 0 and m else None


def _win_appdata_bin(home: str) -> str:
    """``%LOCALAPPDATA%\\agy\\bin`` — where install.ps1 drops ``agy.exe``."""
    local_appdata = os.environ.get("LOCALAPPDATA") or os.path.join(home, "AppData", "Local")
    return os.path.join(local_appdata, "agy", "bin")


def _find_agy(home: str, *, is_windows: bool) -> str | None:
    """Resolve the agy binary, preferring the installer's drop location.

    The sandbox entry runs without a login shell, so the install dir may not be
    on PATH and ``shutil.which`` misses the installer-dropped binary. Linux:
    ``~/.local/bin/agy``; Windows: ``%LOCALAPPDATA%\\agy\\bin\\agy.exe``."""
    cand = _install_target(home, is_windows=is_windows)
    if cand.is_file():
        return str(cand)
    return shutil.which("agy.exe" if is_windows else "agy") or shutil.which("agy")


def _install_target(home: str, *, is_windows: bool) -> Path:
    if is_windows:
        return Path(_win_appdata_bin(home)) / "agy.exe"
    return Path(home) / ".local" / "bin" / "agy"


def _official_release(version: str, *, is_windows: bool) -> tuple[str, str]:
    """Resolve an exact official release URL and checksum.

    The updater endpoint only exposes the latest release. Keep metadata for the
    pinned default locally so a later upstream release does not make an older,
    reproducible ALE config impossible to install.
    """
    platform_name = "windows_amd64" if is_windows else "linux_amd64"
    pinned = _PINNED_RELEASES.get((version, platform_name))
    if pinned is not None:
        return pinned
    manifest_url = f"{_UPDATER_BASE_URL}/manifests/{platform_name}.json"
    with urllib.request.urlopen(manifest_url, timeout=60) as response:
        manifest = json.load(response)
    actual = str(manifest.get("version", ""))
    if actual != version:
        raise RuntimeError(
            "antigravity_cli: configured version "
            f"{version} is not the current official manifest version {actual}; "
            "set download_url to an archived release or update cli_version"
        )
    url = str(manifest.get("url", ""))
    sha512 = str(manifest.get("sha512", ""))
    if not url or not re.fullmatch(r"[0-9a-fA-F]{128}", sha512):
        raise RuntimeError("antigravity_cli: updater manifest is missing url/sha512")
    return url, sha512.lower()


def _sha512(path: Path) -> str:
    digest = hashlib.sha512()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _install_release(cfg: AntigravityCliConfig, home: str, *, is_windows: bool) -> None:
    """Download and install the configured release, verifying official hashes."""
    target = _install_target(home, is_windows=is_windows)
    target.parent.mkdir(parents=True, exist_ok=True)

    if cfg.download_url:
        url = cfg.download_url
        expected_sha512 = cfg.download_sha512.lower()
        if not re.fullmatch(r"[0-9a-f]{128}", expected_sha512):
            raise RuntimeError(
                "antigravity_cli: download_sha512 must be a SHA-512 hex digest "
                "when download_url is set"
            )
    else:
        url, expected_sha512 = _official_release(cfg.cli_version, is_windows=is_windows)

    with tempfile.TemporaryDirectory(prefix="ale-agy-install-") as tmp:
        payload = Path(tmp) / ("agy.exe" if is_windows else "agy.tar.gz")
        urllib.request.urlretrieve(url, payload)
        if expected_sha512:
            actual_sha512 = _sha512(payload)
            if actual_sha512 != expected_sha512:
                raise RuntimeError(
                    "antigravity_cli: release checksum mismatch "
                    f"({actual_sha512} != {expected_sha512})"
                )

        source = payload
        if not is_windows:
            with tarfile.open(payload, "r:gz") as archive:
                member = next(
                    (
                        item
                        for item in archive.getmembers()
                        if item.isfile() and Path(item.name).name in {"antigravity", "agy"}
                    ),
                    None,
                )
                if member is None:
                    raise RuntimeError("antigravity_cli: release archive has no CLI binary")
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise RuntimeError("antigravity_cli: could not extract CLI binary")
                source = Path(tmp) / "agy"
                source.write_bytes(extracted.read())

        staged = target.with_suffix(target.suffix + ".new")
        shutil.copyfile(source, staged)
        staged.chmod(0o755)
        os.replace(staged, target)


def _spawn_agy(
    argv: list[str],
    *,
    prompt_file: Path,
    transcript_file: Path,
    stderr_log: Path,
    env: dict[str, str],
    cwd: Path,
    append: bool = False,
) -> subprocess.Popen:
    """Open launch files and spawn agy outside the asyncio event loop."""
    mode = "ab" if append else "wb"
    with (
        prompt_file.open("rb") as pin,
        transcript_file.open(mode) as tout,
        stderr_log.open(mode) as terr,
    ):
        return subprocess.Popen(
            argv,
            stdin=pin,
            stdout=tout,
            stderr=terr,
            env=env,
            cwd=str(cwd),
            start_new_session=bool(hasattr(os, "setsid")),
        )


class AntigravityCliDeployer(BaseAgentDeployer):
    """Stdlib-only deployer for the Google ``agy`` CLI."""

    default_executor: ClassVar[str] = "sandbox"
    supported_executors: ClassVar[frozenset[str]] = frozenset({"sandbox"})
    hot_artifacts: ClassVar[tuple[str, ...]] = (
        "transcript.jsonl",
        "stderr.log",
        "agy_cli.log",
    )

    @property
    def version(self) -> str | None:
        cfg: AntigravityCliConfig = self.config  # type: ignore[assignment]
        return cfg.cli_version

    # =========================================================================
    # install
    # =========================================================================

    async def install(self) -> None:
        cfg: AntigravityCliConfig = self.config  # type: ignore[assignment]
        sandbox = self.executor.sandbox
        self._is_windows = not sandbox.is_linux

        home = os.path.expanduser("~")

        # 1. Locate/install agy and enforce the exact configured version. The
        # official bootstrapper installs "latest" and refuses to replace an
        # existing binary, so use the signed updater manifest directly.
        agy = _find_agy(home, is_windows=self._is_windows)
        installed = await asyncio.to_thread(_installed_version, agy) if agy else None
        stale = bool(agy and cfg.cli_version and installed != cfg.cli_version)
        if not agy or stale:
            if stale:
                logger.info(
                    "antigravity_cli: %s != pinned %s — reinstalling", installed, cfg.cli_version
                )
            await self._install_agy(cfg, home)
            agy = _find_agy(home, is_windows=self._is_windows)
            if not agy:
                raise RuntimeError("antigravity_cli: 'agy' not found after install")
            installed = await asyncio.to_thread(_installed_version, agy)
        if cfg.cli_version and installed != cfg.cli_version:
            raise RuntimeError(
                f"antigravity_cli: installed version {installed!r} does not match "
                f"configured {cfg.cli_version!r}"
            )
        self.actual_cli_version = installed
        self.cli_source = "custom" if cfg.download_url else "official"
        self._agy_path = agy
        # Put the install dir on PATH so launch() and any self-update find it.
        bin_dir = (
            _win_appdata_bin(home) if self._is_windows else os.path.join(home, ".local", "bin")
        )
        if bin_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        logger.info("antigravity_cli: CLI ok — agy %s at %s", installed or "?", agy)

        # 2. clean work dir
        wd = Path(self.executor.work_dir)
        wd.mkdir(parents=True, exist_ok=True)

        # 3. inject the OAuth credential unless using direct/proxy Gemini API.
        if cfg.provider != "gemini":
            self._write_oauth_token()

        # 4. cua GUI bridge + agy config. Idempotent bridge install.
        from ale_run.agents._bootstrap import cua_bridge_env, ensure_cua_mcp_server

        await ensure_cua_mcp_server(sandbox)

        gemini_home = Path(home) / ".gemini"
        gemini_home.mkdir(parents=True, exist_ok=True)
        self._gemini_dir = str(gemini_home)
        (gemini_home / "AGENTS.md").write_text(
            _ALE_AGY_GLOBAL_RULES,
            encoding="utf-8",
        )
        cua_env = dict(cua_bridge_env(self.executor))
        if getattr(sandbox, "python", ""):
            cua_env["ALE_SANDBOX_PYTHON"] = sandbox.python
        cua_server = {
            "cua": {
                "command": sandbox.node,
                "args": [
                    self._join(sandbox.mcp_server_dir, "src", "index.js", is_linux=sandbox.is_linux)
                ],
                "env": cua_env,
                "tools": {name: {"eager": True} for name in _EAGER_CUA_TOOL_NAMES},
            },
            "web": {
                "command": sandbox.node,
                "args": [
                    self._join(sandbox.mcp_server_dir, "src", "web-fetch-mcp.js", is_linux=sandbox.is_linux)
                ],
                "tools": {"fetch": {"eager": True}},
            },
        }
        # agy >= 1.1 reads CLI policy from its own app-data directory. Keep the
        # permission mode explicit even though launch also passes the one-run
        # override; this prevents artifact/tool review prompts in headless mode.
        settings: dict[str, object] = {
            "toolPermission": (
                "always-proceed" if cfg.dangerously_skip_permissions else "request-review"
            ),
            "artifactReviewPolicy": (
                "always-proceed" if cfg.dangerously_skip_permissions else "asks-for-review"
            ),
        }
        if cfg.provider == "gemini":
            settings.update(
                {
                    "modelProvider": "gemini",
                    "allowNonWorkspaceAccess": True,
                    "disableSlashCommands": True,
                    "showFeedbackSurvey": False,
                }
            )
            if cfg.model:
                settings["customModelsConfig"] = {
                    "customModels": {
                        cfg.model: {
                            "modelName": cfg.model,
                            "apiProvider": "API_PROVIDER_GOOGLE_GEMINI",
                            "toolFormatterType": "TOOL_FORMATTER_TYPE_NONE",
                        }
                    }
                }
        cli_app_dir = gemini_home / "antigravity-cli"
        cli_app_dir.mkdir(parents=True, exist_ok=True)
        (cli_app_dir / "settings.json").write_text(
            json.dumps(settings, indent=2),
            encoding="utf-8",
        )
        if cfg.provider == "gemini":
            onboarding_payload = json.dumps({"completed": True})
            (cli_app_dir / "onboarding.json").write_text(
                onboarding_payload,
                encoding="utf-8",
            )
            cache_dir = cli_app_dir / "cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "onboarding.json").write_text(
                onboarding_payload,
                encoding="utf-8",
            )

        # 5. Windows: pre-warm node + the cua bridge modules BEFORE activating
        #    mcp_config.json so ``agy models`` does not spawn an MCP stdio child
        #    and exit mid-handshake.
        if self._is_windows:
            self._ensure_grep_windows()
            await self._prewarm_bridge(sandbox)
            await self._prewarm_agy()

        # agy reads its MCP servers from ~/.gemini/config/mcp_config.json (its
        # NATIVE config), NOT the gemini-cli settings.json — that is where the
        # cua GUI tools (screenshot/click/type/…) must be declared to load.
        config_dir = gemini_home / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "mcp_config.json").write_text(
            json.dumps({"mcpServers": cua_server}, indent=2),
            encoding="utf-8",
        )
        logger.info(
            "antigravity_cli: config staged at %s (cua -> config/mcp_config.json)", gemini_home
        )

    def _ensure_grep_windows(self) -> None:
        """Put ``grep`` on PATH for agy's ``grep_search`` tool.

        agy shells out to ``grep``, which isn't on the Windows sandbox PATH by
        default — so ``grep_search`` fails with ``exec: 'grep': ... not found``.
        Git for Windows (baked into ale-win10) already ships a real GNU grep at
        ``…\\Git\\usr\\bin\\grep.exe`` (with its DLLs co-located); it's just not
        on PATH. Prepend that dir. As a fallback for an image WITHOUT Git, fetch
        a single-file busybox-w32 and run it as ``grep.exe``. Best-effort: a
        failure only loses ``grep_search``, not the run.
        """
        if shutil.which("grep"):
            return
        home = os.path.expanduser("~")
        for d in (
            r"C:\Program Files\Git\usr\bin",
            r"C:\Program Files (x86)\Git\usr\bin",
            os.path.join(home, "AppData", "Local", "Programs", "Git", "usr", "bin"),
        ):
            if os.path.isfile(os.path.join(d, "grep.exe")):
                self._prepend_path(d)
                logger.info("antigravity_cli: grep via Git for Windows (%s on PATH)", d)
                return
        # No Git grep — fetch busybox-w32 (single exe; run as grep.exe → grep applet).
        bin_dir = _win_appdata_bin(home)
        try:
            import urllib.request

            os.makedirs(bin_dir, exist_ok=True)
            grep_exe = os.path.join(bin_dir, "grep.exe")
            urllib.request.urlretrieve("https://frippery.org/files/busybox/busybox.exe", grep_exe)
            self._prepend_path(bin_dir)
            logger.info("antigravity_cli: installed busybox grep at %s", grep_exe)
        except Exception as e:  # noqa: BLE001 — best-effort, non-fatal
            logger.warning(
                "antigravity_cli: could not provision grep (grep_search "
                "will be unavailable on Windows): %s",
                e,
            )

    @staticmethod
    def _prepend_path(directory: str) -> None:
        if directory not in os.environ.get("PATH", ""):
            os.environ["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")

    async def _prewarm_agy(self) -> None:
        """Run ``agy models`` once so the FIRST-run side effects (config
        migration, the background auto-updater) are done before the real launch.
        On a fresh Windows VM those first-run steps otherwise race with MCP tool
        discovery, so the cua tools register only intermittently; priming makes
        the real launch a reliable 'subsequent' run.

        Uses ``models`` (a metadata call), NOT a ``-p`` generation turn, so it
        consumes **no model quota** — a per-task generation warm-up would double
        quota usage across a benchmark and exhaust the account.
        """
        # gemini_dir is a global flag. agy 1.1.25 rejects it when it appears
        # after the subcommand (``agy models --gemini_dir=...``).
        cfg: AntigravityCliConfig = self.config  # type: ignore[assignment]
        argv = [self._agy_path, f"--gemini_dir={self._gemini_dir}", "models"]
        env = self._without_credential_transport(os.environ.copy())
        env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "true"
        if cfg.provider == "gemini":
            self._apply_gemini_provider_env(cfg, env)
        try:
            await asyncio.to_thread(
                subprocess.run,
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60,
                env=env,
            )
            logger.info(
                "antigravity_cli: warmed up agy (first-run migration primed, no quota used)"
            )
        except subprocess.TimeoutExpired:
            logger.info("antigravity_cli: agy warm-up timed out (continuing)")
        except (OSError, subprocess.SubprocessError) as e:
            logger.info("antigravity_cli: agy warm-up skipped: %s", e)

    async def _prewarm_bridge(self, sandbox) -> None:
        """Spawn the cua bridge once so node + its modules are warm/cached."""
        from ale_run.agents._bootstrap import cua_bridge_env

        index_js = self._join(sandbox.mcp_server_dir, "src", "index.js", is_linux=sandbox.is_linux)
        env = self._without_credential_transport({**os.environ, **cua_bridge_env(self.executor)})
        try:
            # stdin=DEVNULL → the stdio MCP server gets EOF and idles/exits once
            # its modules are loaded; the timeout caps the (slow, one-time) cold
            # start. We only care that the modules end up cached, not the output.
            await asyncio.to_thread(
                subprocess.run,
                [sandbox.node, index_js],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=45,
                env=env,
            )
        except subprocess.TimeoutExpired:
            pass
        except (OSError, subprocess.SubprocessError) as e:
            logger.info("antigravity_cli: bridge pre-warm skipped: %s", e)
            return
        logger.info("antigravity_cli: pre-warmed cua bridge (node modules cached)")

    async def _install_agy(self, cfg: AntigravityCliConfig, home: str) -> None:
        """Install the exact configured agy release on Linux or Windows."""
        await asyncio.to_thread(_install_release, cfg, home, is_windows=self._is_windows)
        logger.info("antigravity_cli: installed agy %s", cfg.cli_version)

    def _write_oauth_token(self) -> None:
        """Write agy's OAuth credential into place from env passthrough.

        Resolution order (mirrors cursor_cli's auth.json handling):
        1. ``ANTIGRAVITY_OAUTH_TOKEN``       — raw token-file JSON content.
        2. ``ANTIGRAVITY_OAUTH_TOKEN_PATH``  — path to the token file.
        Optional ``ANTIGRAVITY_GOOGLE_ACCOUNTS`` writes google_accounts.json.
        Security: never log the content, only byte counts.
        """
        home = Path(os.path.expanduser("~"))
        token_file = home.joinpath(*_TOKEN_RELPATH)
        token_file.parent.mkdir(parents=True, exist_ok=True)

        content = os.environ.get("ANTIGRAVITY_OAUTH_TOKEN", "").strip()
        if not content:
            path = os.environ.get("ANTIGRAVITY_OAUTH_TOKEN_PATH", "").strip()
            if path and Path(path).expanduser().is_file():
                content = Path(path).expanduser().read_text(encoding="utf-8")
        if not content:
            raise RuntimeError(
                "antigravity_cli: no OAuth credential. Log in once on the host "
                "(`agy`) then set ANTIGRAVITY_OAUTH_TOKEN_PATH to "
                "~/.gemini/antigravity-cli/antigravity-oauth-token (or "
                "ANTIGRAVITY_OAUTH_TOKEN to its content)."
            )
        token_file.write_text(content, encoding="utf-8")
        token_file.chmod(0o600)
        logger.info("antigravity_cli: wrote OAuth token (%d B)", len(content))

        accounts = os.environ.get("ANTIGRAVITY_GOOGLE_ACCOUNTS", "").strip()
        if accounts:
            af = home.joinpath(*_ACCOUNTS_RELPATH)
            af.write_text(accounts, encoding="utf-8")
            logger.info("antigravity_cli: wrote google_accounts.json (%d B)", len(accounts))

    # =========================================================================
    # launch
    # =========================================================================

    async def launch(self, prompt: str) -> AgentRunResult:
        cfg: AntigravityCliConfig = self.config  # type: ignore[assignment]
        wd = Path(self.executor.work_dir)
        wd.mkdir(parents=True, exist_ok=True)

        prompt_file = wd / "prompt.txt"
        resume_prompt_file = wd / "resume_prompt.txt"
        transcript_file = wd / "transcript.jsonl"
        stderr_log = wd / "stderr.log"
        agy_log = wd / "agy_cli.log"
        pid_file = wd / "agy.pid"
        for f in (resume_prompt_file, transcript_file, stderr_log, agy_log, pid_file):
            if f.exists():
                try:
                    f.unlink()
                except OSError:
                    pass
        prompt_file.write_text(prompt, encoding="utf-8")

        # Pin the gemini dir to an ABSOLUTE path: agy resolves a relative
        # ".gemini" against CWD on Windows and falls back to a default, which
        # makes config discovery (incl. the cua MCP server) non-deterministic.
        gemini_dir = getattr(self, "_gemini_dir", "")
        task_data_root = getattr(self.executor.sandbox, "task_data_root", "")

        def _build_argv(
            *,
            log_path: Path,
            prompt_is_empty: bool,
            conv_id: str | None = None,
        ) -> list[str]:
            # Feed non-empty prompts via stdin (prompt_file) with no --print
            # flag so task instructions never appear in argv / /proc/cmdline
            # where agent-run pkill -f commands could match and self-kill agy.
            argv = [self._agy_path]
            if prompt_is_empty:
                argv.append("--print=")
            if gemini_dir:
                argv.append(f"--gemini_dir={gemini_dir}")
            # Give every task its own native agy log. Copying agy's global
            # cli.log symlink after exit races under concurrency and can capture
            # a different task's log.
            argv.append(f"--log-file={log_path}")
            if conv_id:
                argv += ["--conversation", conv_id]
            if cfg.model:
                argv += ["--model", cfg.model]
            if cfg.effort and "2.5" not in (cfg.model or "").lower():
                argv += ["--effort", cfg.effort]
            argv += ["--output-format", "stream-json"]
            # Raise agy's print-mode timeout well above the wall budget — its 5m
            # default silently truncates longer tasks (no output written).
            if getattr(cfg, "print_timeout", ""):
                argv.append(f"--print-timeout={cfg.print_timeout}")
            if cfg.dangerously_skip_permissions:
                argv.append("--dangerously-skip-permissions")
            if cfg.provider == "gemini":
                argv.append("--disable-slash-commands")
            # agy file tools reject paths outside the workspace; explicitly add
            # wd and the task data root (outside cwd) as allowed workspace dirs.
            argv += ["--add-dir", str(wd)]
            if task_data_root and str(task_data_root) != str(wd):
                argv += ["--add-dir", task_data_root]
            return argv

        env = os.environ.copy()
        for k, v in (self.executor.env or {}).items():
            env[k] = v
        env["NO_COLOR"] = "1"
        env["TERM"] = "dumb"
        env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "true"
        env["GEMINI_CLI_TRUST_WORKSPACE"] = "true"
        # The OAuth credential reaches agy via the file written in install(), NOT
        # the env. Strip the transport vars so the long-lived refresh token never
        # enters agy's process env (and thus any shell command the agent runs).
        self._without_credential_transport(env)
        if cfg.provider == "gemini":
            self._apply_gemini_provider_env(cfg, env)

        logger.info(
            "antigravity_cli: launching agy (model=%r, prompt_chars=%d, stream_json=true)",
            cfg.model,
            len(prompt),
        )

        max_retries = max(0, int(getattr(cfg, "max_api_retries", 0) or 0))
        t0 = time.monotonic()
        last_pid: int | None = None
        exit_code: int | None = None
        status = "failed"
        error: str | None = None

        for attempt in range(max_retries + 1):
            conv_id: str | None = None
            active_prompt_file = prompt_file
            append_mode = False
            attempt_log = agy_log
            prompt_is_empty = not bool(prompt)

            if attempt > 0:
                conv_id = _read_conversation_id(transcript_file)
                if conv_id:
                    resume_prompt_file.write_text(_RESUME_PROMPT, encoding="utf-8")
                    active_prompt_file = resume_prompt_file
                    append_mode = True
                    attempt_log = wd / f"agy_cli_attempt_{attempt}.log"
                    prompt_is_empty = False
                else:
                    for f in (transcript_file, stderr_log, agy_log):
                        if f.exists():
                            try:
                                f.unlink()
                            except OSError:
                                pass

            argv = _build_argv(
                log_path=attempt_log,
                prompt_is_empty=prompt_is_empty,
                conv_id=conv_id,
            )
            tx_offset = (
                transcript_file.stat().st_size
                if append_mode and transcript_file.exists()
                else 0
            )
            err_offset = (
                stderr_log.stat().st_size
                if append_mode and stderr_log.exists()
                else 0
            )
            log_offset = (
                agy_log.stat().st_size
                if append_mode and agy_log.exists()
                else 0
            )
            proc = await asyncio.to_thread(
                _spawn_agy,
                argv,
                prompt_file=active_prompt_file,
                transcript_file=transcript_file,
                stderr_log=stderr_log,
                env=env,
                cwd=wd,
                append=append_mode,
            )
            last_pid = proc.pid
            pid_file.write_text(str(proc.pid), encoding="ascii")
            logger.info(
                "antigravity_cli: spawned pid=%s (attempt=%d/%d, conv_id=%r)",
                proc.pid,
                attempt + 1,
                max_retries + 1,
                conv_id,
            )

            try:
                while proc.poll() is None:
                    await asyncio.sleep(_POLL_INTERVAL_S)
            except asyncio.CancelledError:
                self._terminate_proc_group(proc, force=False)
                try:
                    await asyncio.wait_for(asyncio.to_thread(proc.wait), timeout=_TERM_GRACE_S)
                except (TimeoutError, asyncio.CancelledError):
                    self._terminate_proc_group(proc, force=True)
                raise
            finally:
                if attempt_log != agy_log and attempt_log.exists():
                    try:
                        with agy_log.open("ab") as dst, attempt_log.open("rb") as src:
                            shutil.copyfileobj(src, dst)
                        attempt_log.unlink(missing_ok=True)
                    except OSError:
                        pass
                try:
                    self._stage_step_screenshots(gemini_dir, transcript_file, wd)
                except Exception as shot_exc:  # noqa: BLE001
                    logger.warning("antigravity_cli: failed to stage step screenshots: %s", shot_exc)

            exit_code = proc.returncode
            attempt_events = _read_native_events(transcript_file, offset=tx_offset)
            attempt_stderr = _read_text_from_offset(stderr_log, offset=err_offset)
            raw_result = _read_result_envelope(transcript_file, offset=tx_offset)
            native_result = _normalize_recovered_result_envelope(
                raw_result,
                attempt_events,
                exit_code=exit_code,
                stderr_text=attempt_stderr,
            )
            native_status = str((native_result or {}).get("status") or "").upper()
            status = "completed" if exit_code == 0 and native_status == "SUCCESS" else "failed"
            error = None
            if status == "failed":
                native_error = (native_result or {}).get("error")
                if native_status and native_status != "SUCCESS" and native_error:
                    error = f"agy result status={native_status}: {_json_text(native_error)}"
                elif exit_code == 0 and native_status != "SUCCESS":
                    error = "agy exited without a terminal SUCCESS result"
                else:
                    error = self._diagnose_failure(stderr_log, transcript_file, exit_code)

                if (
                    attempt < max_retries
                    and exit_code not in (-9, -15, 137, 143)
                    and _is_retryable_failure(
                        error,
                        stderr_log,
                        agy_log,
                        err_offset=err_offset,
                        log_offset=log_offset,
                    )
                ):
                    delay_s = min(_RETRY_BACKOFF_BASE_S * (2**attempt), 60.0)
                    logger.warning(
                        "antigravity_cli: retryable failure on attempt %d/%d "
                        "(retrying in %.1fs): %s",
                        attempt + 1,
                        max_retries + 1,
                        delay_s,
                        error,
                    )
                    await asyncio.sleep(delay_s)
                    continue
            break

        duration_s = time.monotonic() - t0
        return AgentRunResult(
            status=status,
            pid=last_pid,
            exit_code=exit_code,
            transcript_path=str(transcript_file),
            stderr_path=str(stderr_log),
            duration_s=duration_s,
            error=error,
        )

    @staticmethod
    def _terminate_proc_group(proc: subprocess.Popen, *, force: bool) -> None:
        """Terminate agy and its MCP/subagent child processes together."""
        try:
            if hasattr(os, "killpg") and hasattr(os, "getpgid"):
                os.killpg(
                    os.getpgid(proc.pid),
                    signal.SIGKILL if force else signal.SIGTERM,
                )
            elif force:
                proc.kill()
            else:
                proc.terminate()
        except (ProcessLookupError, OSError):
            pass

    @staticmethod
    def _without_credential_transport(env: dict[str, str]) -> dict[str, str]:
        """Remove host-to-sandbox credential carriers from a child env."""
        for name in _CREDENTIAL_TRANSPORT_VARS:
            env.pop(name, None)
        return env

    @staticmethod
    def _stage_step_screenshots(
        gemini_dir: str,
        transcript_file: Path,
        work_dir: Path,
    ) -> None:
        """Copy agy step media files into work_dir/agy_screenshots for gather_dir."""
        if not gemini_dir:
            return
        gdir = Path(gemini_dir)
        if not gdir.is_dir():
            return
        conv_id = _read_conversation_id(transcript_file) if transcript_file.is_file() else None
        search_roots: list[Path] = []
        if conv_id:
            for sub in ("antigravity-cli", "antigravity"):
                cand = gdir / sub / "brain" / conv_id / ".system_generated" / "steps"
                if cand.is_dir():
                    search_roots.append(cand)
        if not search_roots:
            search_roots = [p for p in gdir.rglob("steps") if p.is_dir() and ".system_generated" in p.parts]
        if not search_roots:
            return

        out_dir = work_dir / "agy_screenshots"
        allowed_exts = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
        copied = 0
        for steps_root in search_roots:
            for step_dir in sorted(steps_root.iterdir()):
                if not step_dir.is_dir() or not step_dir.name.isdigit():
                    continue
                step_idx = int(step_dir.name)
                for media_file in sorted(step_dir.glob("media_0.*")):
                    ext = media_file.suffix.lower()
                    if ext not in allowed_exts or not media_file.is_file():
                        continue
                    out_dir.mkdir(parents=True, exist_ok=True)
                    dst = out_dir / f"agy_step_{step_idx}{ext}"
                    shutil.copyfile(media_file, dst)
                    copied += 1
                    break
        if copied:
            logger.info("antigravity_cli: staged %d step screenshot(s) into %s", copied, out_dir)

    @staticmethod
    def _apply_gemini_provider_env(cfg: AntigravityCliConfig, env: dict[str, str]) -> None:
        """Populate Gemini API / sidecar proxy routing env vars."""
        env.setdefault("AGY_CLI_MCP_MAX_OUTPUT_BYTES", "10485760")
        env.setdefault("AGY_CLI_MAX_WAIT_MS", "300000")
        env.setdefault("AGY_CLI_DISABLE_SEARCH_WEB", "1")
        env["GEMINI_API_KEY"] = (
            cfg.api_key
            or env.get("GEMINI_API_KEY")
            or env.get("GOOGLE_API_KEY")
            or "unused"
        )
        env.pop("GOOGLE_API_KEY", None)
        if cfg.base_url:
            env["GOOGLE_GEMINI_BASE_URL"] = cfg.base_url
            proxy_host = urllib.parse.urlparse(cfg.base_url).hostname or ""
            no_proxy_hosts = ["localhost", "127.0.0.1"]
            if proxy_host and proxy_host not in no_proxy_hosts:
                no_proxy_hosts.append(proxy_host)
            for proxy_var in ("NO_PROXY", "no_proxy"):
                existing = [
                    host.strip()
                    for host in env.get(proxy_var, "").split(",")
                    if host.strip()
                ]
                for host in no_proxy_hosts:
                    if host not in existing:
                        existing.append(host)
                env[proxy_var] = ",".join(existing)

    # =========================================================================
    # internals
    # =========================================================================

    @staticmethod
    def _join(*parts: str, is_linux: bool) -> str:
        sep = "/" if is_linux else "\\"
        head = parts[0].rstrip("/\\")
        tail = sep.join(p.strip("/\\") for p in parts[1:])
        return f"{head}{sep}{tail}" if tail else head

    def _diagnose_failure(self, stderr_log: Path, transcript: Path, exit_code: int | None) -> str:
        parts = [f"agent failed (rc={exit_code})"]
        st = _read_text_tolerant(stderr_log)
        tx = _read_text_tolerant(transcript)
        if st.strip():
            parts.append(f"stderr tail: ...{st[-800:]}")
        if tx.strip():
            parts.append(f"transcript tail: ...{tx[-800:]}")
        return " | ".join(parts)

    # =========================================================================
    # parse_artifacts
    # =========================================================================

    @classmethod
    def parse_artifacts(
        cls,
        *,
        work_dir: Path,
        config: AntigravityCliConfig,
        run_result: AgentRunResult,
        builder: TrajectoryBuilder,
    ) -> None:
        """Convert agy's native event stream into an ATIF trajectory."""
        transcript_file = work_dir / "transcript.jsonl"
        if not transcript_file.exists():
            builder.add_step(
                source="system",
                message=f"antigravity-cli: no transcript at {transcript_file}",
                extra={"reason": "no_transcript"},
            )
            try:
                metrics = build_metrics_summary(work_dir, model=config.model or None)
            except (OSError, TypeError, ValueError) as exc:
                logger.warning("antigravity_cli: could not build metrics summary: %s", exc)
            else:
                builder.trajectory.extra.setdefault("antigravity_cli", {}).update(
                    {
                        "exit_code": run_result.exit_code,
                        "transcript_path": str(transcript_file),
                        "agy_log_path": str(work_dir / "agy_cli.log"),
                        "metrics_summary_path": str(work_dir / "metrics_summary.json"),
                        "metrics_availability": metrics.get("availability"),
                    }
                )
            return
        raw = _strip_ansi(transcript_file.read_text(encoding="utf-8", errors="replace"))
        native_events: list[dict] = []
        for line in raw.splitlines():
            try:
                decoded = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(decoded, dict):
                native_events.append(decoded)

        envelope: dict | None = None
        for event in native_events:
            if event.get("event") == "result" and isinstance(event.get("result"), dict):
                envelope = event["result"]
        if (
            envelope is None
            and len(native_events) == 1
            and (
                "response" in native_events[0]
                or "status" in native_events[0]
                or "usage" in native_events[0]
            )
        ):
            envelope = native_events[0]
        init_count = sum(1 for event in native_events if event.get("event") == "init")
        stderr_for_envelope = (
            ""
            if run_result.status == "completed" or init_count > 1
            else _read_text_tolerant(work_dir / "stderr.log")
        )
        envelope = _normalize_recovered_result_envelope(
            envelope,
            native_events,
            exit_code=run_result.exit_code,
            stderr_text=stderr_for_envelope,
        )

        metadata: dict = {
            "exit_code": run_result.exit_code,
            "transcript_path": str(transcript_file),
        }
        before_stream_steps = len(builder.trajectory.steps)
        added_generation = cls._consume_stream_steps(native_events, builder, work_dir=work_dir)
        shots_dir = work_dir / "agy_screenshots"
        if shots_dir.is_dir():
            shutil.rmtree(shots_dir, ignore_errors=True)
        stream_steps_added = len(builder.trajectory.steps) > before_stream_steps
        if envelope is not None and (
            "response" in envelope or "status" in envelope or "usage" in envelope
        ):
            usage = envelope.get("usage")
            if not isinstance(usage, dict):
                usage = {}
            response = envelope.get("response")
            if not added_generation and isinstance(response, str) and response.strip():
                builder.add_step(
                    source="agent",
                    message=response,
                    metrics=StepMetrics(
                        input_tokens=_optional_int(usage.get("input_tokens")),
                        output_tokens=_optional_int(usage.get("output_tokens")),
                        cache_read_tokens=_optional_int(usage.get("cache_read_tokens")),
                        duration_ms=_duration_ms(envelope.get("duration_seconds")),
                    ),
                    extra={"thinking_tokens": _optional_int(usage.get("thinking_tokens"))},
                )
            error = envelope.get("error")
            if isinstance(error, str) and error.strip():
                builder.add_step(
                    source="system",
                    message=error,
                    extra={"reason": "agy_error", "status": envelope.get("status")},
                )
            builder.override_final_metrics(
                total_input_tokens=_optional_int(usage.get("input_tokens")),
                total_output_tokens=_optional_int(usage.get("output_tokens")),
                total_cache_read_tokens=_optional_int(usage.get("cache_read_tokens")),
            )
            metadata.update(
                {
                    "conversation_id": envelope.get("conversation_id"),
                    "status": envelope.get("status"),
                    "num_turns": envelope.get("num_turns"),
                    "usage": usage,
                }
            )
        elif not native_events:
            lines = [line.rstrip() for line in raw.splitlines() if line.strip()]
            if lines:
                builder.add_step(source="agent", message="\n".join(lines))
        elif not stream_steps_added:
            builder.add_step(
                source="system",
                message="antigravity-cli: native stream ended without result or usable steps",
                extra={"reason": "incomplete_native_stream"},
            )

        try:
            metrics = build_metrics_summary(
                work_dir,
                model=config.model or None,
                run_completed=(run_result.status == "completed"),
            )
        except (OSError, TypeError, ValueError) as exc:
            logger.warning("antigravity_cli: could not build metrics summary: %s", exc)
        else:
            metadata.update(
                {
                    "agy_log_path": str(work_dir / "agy_cli.log"),
                    "metrics_summary_path": str(work_dir / "metrics_summary.json"),
                    "metrics_availability": metrics.get("availability"),
                }
            )
        builder.trajectory.extra.setdefault("antigravity_cli", {}).update(metadata)

    @classmethod
    def token_usage_records(
        cls,
        *,
        work_dir: Path,
        config: AntigravityCliConfig,
        run_result: AgentRunResult,
    ) -> list[dict] | None:
        """One ledger record per agy model generation, from ``transcript.jsonl``."""
        from .metrics import build_token_usage_records

        return build_token_usage_records(
            work_dir,
            model=config.model or None,
            provider=config.provider or None,
        )

    @classmethod
    def _consume_stream_steps(
        cls,
        native_events: list[dict],
        builder: TrajectoryBuilder,
        *,
        work_dir: Path | None = None,
    ) -> bool:
        """Map agy's step stream to ordered ATIF generation/tool steps.

        ``agy`` emits multiple ACTIVE ``text_delta`` records followed by a DONE
        record for one agent response. Tool records similarly have ACTIVE and
        terminal copies. Grouping by ``step_index`` preserves the complete text
        while emitting every tool exactly once.
        """
        updates: dict[int, list[dict]] = {}
        order: list[int] = []
        for event in native_events:
            if event.get("event") != "step_update":
                continue
            update = event.get("step_update")
            if not isinstance(update, dict):
                continue
            step_index = _optional_int(update.get("step_index"))
            if step_index is None:
                continue
            if step_index not in updates:
                updates[step_index] = []
                order.append(step_index)
            updates[step_index].append(update)

        added_generation = False
        for step_index in order:
            records = updates[step_index]
            terminal = next(
                (
                    record
                    for record in reversed(records)
                    if record.get("state") in {"DONE", "ERROR"}
                ),
                None,
            )
            if terminal is None:
                latest = records[-1]
                if latest.get("step_type") == "tool":
                    cls._consume_tool_step(
                        latest, step_index, builder, include_result=False, work_dir=work_dir
                    )
                elif latest.get("step_type") == "agent_response":
                    chunks = [
                        record["text_delta"]
                        for record in records
                        if isinstance(record.get("text_delta"), str) and record["text_delta"]
                    ]
                    if chunks:
                        builder.add_step(
                            source="agent",
                            message="".join(chunks),
                            extra={
                                "agy_step_index": step_index,
                                "agy_step_type": "agent_response",
                                "incomplete": True,
                            },
                        )
                        added_generation = True
                continue
            step_type = str(terminal.get("step_type") or "")
            if step_type == "agent_response":
                chunks = [
                    record["text_delta"]
                    for record in records
                    if isinstance(record.get("text_delta"), str) and record["text_delta"]
                ]
                step_usage = terminal.get("usage")
                if not isinstance(step_usage, dict):
                    step_usage = {}
                builder.add_step(
                    source="agent",
                    message="".join(chunks) or None,
                    metrics=StepMetrics(
                        input_tokens=_optional_int(step_usage.get("input_tokens")),
                        output_tokens=_optional_int(step_usage.get("output_tokens")),
                        cache_read_tokens=_optional_int(step_usage.get("cache_read_tokens")),
                        duration_ms=_duration_ms(terminal.get("duration_seconds")),
                    ),
                    extra={
                        "thinking_tokens": _optional_int(step_usage.get("thinking_tokens")),
                        "agy_step_index": step_index,
                        "agy_step_type": step_type,
                    },
                )
                added_generation = True
            elif step_type == "tool":
                cls._consume_tool_step(terminal, step_index, builder, work_dir=work_dir)
            elif step_type not in {"", "user_input"}:
                builder.add_step(
                    source="system",
                    message=None,
                    extra={
                        "agy_step_index": step_index,
                        "agy_step_type": step_type,
                        "state": terminal.get("state"),
                    },
                )
        return added_generation

    @staticmethod
    def _consume_tool_step(
        update: dict,
        step_index: int,
        builder: TrajectoryBuilder,
        *,
        include_result: bool = True,
        work_dir: Path | None = None,
    ) -> None:
        tool_info = update.get("tool_info")
        if not isinstance(tool_info, dict):
            tool_info = {}
        tool_name = str(update.get("tool_name") or tool_info.get("name") or "unknown")
        arguments = tool_info.get("parameters")
        if not isinstance(arguments, dict):
            arguments = {"value": arguments} if arguments is not None else {}
        call_id = f"agy_step_{step_index}"
        builder.add_step(
            source="agent",
            tool_calls=[ToolCall(id=call_id, name=tool_name, arguments=arguments)],
            extra={
                "agy_step_index": step_index,
                "state": update.get("state"),
                "duration_ms": _duration_ms(update.get("duration_seconds")),
                "incomplete": not include_result,
            },
        )

        if not include_result:
            return

        output = tool_info.get("output")
        error = tool_info.get("error")
        content: list[ContentPart] = []
        if output is not None:
            content.append(ContentPart(type="text", text=_json_text(output)))
        if error is not None:
            content.append(ContentPart(type="text", text=_json_text(error)))
        if work_dir is not None:
            shots_dir = work_dir / "agy_screenshots"
            if shots_dir.is_dir():
                for ext, media_type in (
                    (".png", "image/png"),
                    (".jpg", "image/jpeg"),
                    (".jpeg", "image/jpeg"),
                    (".webp", "image/webp"),
                    (".gif", "image/gif"),
                ):
                    shot_file = shots_dir / f"agy_step_{step_index}{ext}"
                    if shot_file.is_file():
                        try:
                            b64_data = base64.b64encode(shot_file.read_bytes()).decode("ascii")
                            content.append(
                                ContentPart(
                                    type="image",
                                    image=ImageSource(
                                        type="base64",
                                        media_type=media_type,
                                        data=b64_data,
                                    ),
                                )
                            )
                            shot_file.unlink(missing_ok=True)
                        except OSError:
                            pass
                        break
        builder.add_step(
            source="environment",
            observation=Observation(
                results=[
                    ToolResult(
                        tool_call_id=call_id,
                        content=content,
                        is_error=update.get("state") == "ERROR" or error is not None,
                    )
                ],
            ),
            extra={
                "agy_step_index": step_index,
                "state": update.get("state"),
                "duration_ms": _duration_ms(update.get("duration_seconds")),
            },
        )


_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")


def _strip_ansi(s: str) -> str:
    return _ANSI_RE.sub("", s)


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _duration_ms(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return round(value * 1000)
    return None


def _read_text_tolerant(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except (FileNotFoundError, OSError):
        return ""


def _json_text(value: object) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _read_text_from_offset(path: Path, *, offset: int = 0) -> str:
    try:
        with path.open("rb") as stream:
            if offset > 0:
                stream.seek(offset)
            return stream.read().decode("utf-8", errors="replace")
    except (FileNotFoundError, OSError):
        return ""


def _read_native_events(path: Path, *, offset: int = 0) -> list[dict]:
    events: list[dict] = []
    for line in _strip_ansi(_read_text_from_offset(path, offset=offset)).splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            events.append(record)
    return events


def _read_result_envelope(path: Path, *, offset: int = 0) -> dict | None:
    """Return the last native result record after ``offset`` bytes."""
    for record in reversed(_read_native_events(path, offset=offset)):
        result = record.get("result")
        if record.get("event") == "result" and isinstance(result, dict):
            return result
        if any(key in record for key in ("response", "status", "usage")):
            return record
    return None


def _has_fatal_stderr_marker(stderr_text: str) -> bool:
    """Return True if agy print mode wrote a fatal EmitError marker to stderr."""
    for raw_line in _strip_ansi(stderr_text).splitlines():
        line = raw_line.strip()
        if line.startswith("error:") or line.startswith("AGY_ERROR"):
            return True
    return False


def _segment_ended_with_completed_output(
    native_events: list[dict],
    envelope: dict,
) -> bool:
    """Return True if the active segment's final step completed cleanly."""
    segment_events = native_events
    for idx in range(len(native_events) - 1, -1, -1):
        if native_events[idx].get("event") == "init":
            segment_events = native_events[idx + 1 :]
            break

    step_records: dict[int, list[dict]] = {}
    for event in segment_events:
        if event.get("event") != "step_update":
            continue
        update = event.get("step_update")
        if not isinstance(update, dict):
            continue
        step_index = _optional_int(update.get("step_index"))
        if step_index is None:
            continue
        step_records.setdefault(step_index, []).append(update)

    if not step_records:
        return False

    final_step_index = max(step_records)
    records = step_records[final_step_index]
    terminal = next(
        (
            record
            for record in reversed(records)
            if record.get("state") in {"DONE", "ERROR"}
        ),
        None,
    )
    if terminal is None or terminal.get("state") != "DONE":
        return False

    step_type = str(terminal.get("step_type") or "")
    if step_type == "agent_response":
        has_chunks = any(
            isinstance(r.get("text_delta"), str) and r["text_delta"].strip()
            for r in records
        )
        has_envelope_response = (
            isinstance(envelope.get("response"), str)
            and bool(envelope["response"].strip())
        )
        return has_chunks or has_envelope_response

    if step_type == "tool" and str(terminal.get("tool_name") or "") == "finish":
        return envelope.get("structured_output") is not None

    return False


def _normalize_recovered_result_envelope(
    envelope: dict | None,
    native_events: list[dict],
    *,
    exit_code: int | None,
    stderr_text: str = "",
) -> dict | None:
    """Clear stale ERROR status when agy recovered from a mid-run error and exited 0.

    In single-shot ``--output-format stream-json``, agy exits non-zero and writes
    ``error: ...`` to stderr whenever a turn genuinely fails or truncates after a
    partial response. However, its JSON envelope builder scans the full step
    history backward without stopping at the final completed response step, so an
    earlier transient API error that agy retried and recovered from in-process
    (or during an earlier resumed turn) still leaves ``status == "ERROR"`` on a
    clean ``exit_code == 0`` exit.
    """
    if exit_code != 0 or not isinstance(envelope, dict):
        return envelope
    if str(envelope.get("status") or "").upper() != "ERROR":
        return envelope
    if _has_fatal_stderr_marker(stderr_text):
        return envelope
    finished_reason = str(envelope.get("finished_reason") or "").strip().lower()
    if finished_reason in {"print_timeout", "interrupted"}:
        return envelope
    raw_error = str(envelope.get("error") or "").strip()
    if raw_error.startswith("finish tool returned malformed JSON:"):
        return envelope
    if not _segment_ended_with_completed_output(native_events, envelope):
        return envelope

    normalized = dict(envelope)
    normalized["status"] = "SUCCESS"
    normalized.pop("error", None)
    if finished_reason == "error":
        normalized.pop("finished_reason", None)
    return normalized


def _read_conversation_id(path: Path) -> str | None:
    """Extract the most recent conversation_id from agy's stream-json output."""
    for line in reversed(_read_text_tolerant(path).splitlines()):
        try:
            record = json.loads(_strip_ansi(line))
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        for candidate in (
            record.get("conversation_id"),
            (record.get("result") if isinstance(record.get("result"), dict) else {}).get(
                "conversation_id"
            ),
            (
                record.get("step_update")
                if isinstance(record.get("step_update"), dict)
                else {}
            ).get("conversation_id"),
            (record.get("init") if isinstance(record.get("init"), dict) else {}).get(
                "conversation_id"
            ),
        ):
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()
    return None


def _strip_benign_monitor_log_lines(log_text: str) -> str:
    """Drop fail-open background safety-monitor lines that log 403/PERMISSION_DENIED."""
    return "\n".join(
        line
        for line in log_text.splitlines()
        if "llm_monitor.go:" not in line and "] Monitor " not in line
    )


def _is_retryable_failure(
    error: str | None,
    stderr_log: Path,
    agy_log: Path,
    *,
    err_offset: int = 0,
    log_offset: int = 0,
) -> bool:
    """Return True if a failed turn aborted on a transient error or token cap."""
    primary = "\n".join(
        (
            error or "",
            _read_text_from_offset(stderr_log, offset=err_offset)[-4000:],
        )
    ).lower()
    if any(marker in primary for marker in _NON_RETRYABLE_ERROR_SUBSTRINGS):
        return False
    if any(marker in primary for marker in _RETRYABLE_ERROR_SUBSTRINGS):
        return True

    filtered_log = _strip_benign_monitor_log_lines(
        _read_text_from_offset(agy_log, offset=log_offset)[-8000:]
    ).lower()
    if any(marker in filtered_log for marker in _NON_RETRYABLE_ERROR_SUBSTRINGS):
        return False
    return any(marker in filtered_log for marker in _RETRYABLE_ERROR_SUBSTRINGS)
