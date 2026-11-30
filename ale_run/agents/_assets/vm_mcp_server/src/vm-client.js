/**
 * HTTP client for the CUA computer-server, covering the non-GUI surface:
 *   - one-shot commands via POST /cmd (SSE-framed JSON response)
 *   - PTY sessions via the /pty* REST + SSE-stream endpoints
 *
 * Uses Node's built-in http/https modules for /cmd and /pty/.../stream so long
 * commands (>300s) and quiet PTY streams are never terminated early by
 * undici's default 300s fetch headersTimeout/bodyTimeout.
 */

import http from "node:http";
import https from "node:https";

const CONNECT_RETRY_DELAYS_MS = [1000, 2000];

function parseSseJson(body) {
  const cleaned = body.replace(/^\uFEFF/, "").trim();
  if (!cleaned) return null;
  let result = null;
  for (const rawLine of cleaned.split("\n")) {
    const line = rawLine.trim();
    if (!line.startsWith("data:")) continue;
    const payload = line.slice(5).replace(/^\uFEFF/, "").trim();
    if (!payload) continue;
    try {
      const parsed = JSON.parse(payload);
      if (parsed && typeof parsed === "object") result = parsed;
    } catch {
      // skip malformed lines
    }
  }
  if (result) return result;
  try {
    const parsed = JSON.parse(cleaned);
    if (parsed && typeof parsed === "object") return parsed;
  } catch {
    // ignore
  }
  return null;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class VmClient {
  /**
   * @param {string} serverUrl - CUA server base URL (default: http://localhost:5000)
   * @param {number} timeout - Request timeout in ms for one-shot commands (default: 30000)
   */
  constructor(serverUrl = "http://localhost:5000", timeout = 30000) {
    this.serverUrl = serverUrl.replace(/\/+$/, "");
    this.timeout = timeout;
  }

  /**
   * Single HTTP POST /cmd attempt using node:http/https (no 300s undici cap).
   * Rejects with an error having `connectFailed = true` only when TCP connect
   * failed before the request was delivered.
   * @param {string} bodyStr
   * @param {number} timeoutMs
   * @returns {Promise<{statusCode: number, body: string}>}
   */
  _postCmdOnce(bodyStr, timeoutMs) {
    return new Promise((resolve, reject) => {
      const url = new URL(`${this.serverUrl}/cmd`);
      const transport = url.protocol === "https:" ? https : http;
      let settled = false;
      let responseStarted = false;

      const finish = (err, val) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (err) reject(err);
        else resolve(val);
      };

      const req = transport.request(
        url,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "Content-Length": Buffer.byteLength(bodyStr, "utf8"),
          },
        },
        (res) => {
          responseStarted = true;
          const chunks = [];
          res.on("data", (chunk) => chunks.push(chunk));
          res.on("end", () => {
            finish(null, {
              statusCode: res.statusCode ?? 0,
              body: Buffer.concat(chunks).toString("utf8"),
            });
          });
          res.on("error", (err) => finish(err));
        },
      );

      const timer = setTimeout(() => {
        const err = new Error(`CUA command timed out after ${Math.round(timeoutMs / 1000)}s`);
        err.name = "TimeoutError";
        req.destroy(err);
        finish(err);
      }, timeoutMs);

      req.on("error", (err) => {
        if (!responseStarted && err?.code === "ECONNREFUSED") {
          err.connectFailed = true;
        }
        finish(err);
      });

      req.write(bodyStr);
      req.end();
    });
  }

  /**
   * Send a one-shot command to the CUA server and return the parsed result.
   * The server frames its JSON reply as a single SSE `data:` line.
   * @param {string} command
   * @param {Record<string, unknown>} params
   * @param {number} [timeoutMs] - per-call timeout override (ms)
   * @returns {Promise<Record<string, unknown>>}
   */
  async sendCommand(command, params = {}, timeoutMs) {
    const effectiveTimeout = timeoutMs ?? this.timeout;
    const bodyStr = JSON.stringify({ command, params });
    const deadline = Date.now() + effectiveTimeout;

    let resp;
    for (let attempt = 0; attempt <= CONNECT_RETRY_DELAYS_MS.length; attempt++) {
      const remaining = deadline - Date.now();
      if (remaining <= 0) {
        throw new Error(`Command '${command}' timed out after ${Math.round(effectiveTimeout / 1000)}s`);
      }
      try {
        resp = await this._postCmdOnce(bodyStr, remaining);
        break;
      } catch (err) {
        if (!err?.connectFailed || attempt >= CONNECT_RETRY_DELAYS_MS.length) {
          throw err;
        }
        const delay = Math.min(CONNECT_RETRY_DELAYS_MS[attempt], Math.max(0, deadline - Date.now() - 500));
        if (delay <= 0) throw err;
        await sleep(delay);
      }
    }

    if (resp.statusCode < 200 || resp.statusCode >= 300) {
      throw new Error(`CUA server HTTP ${resp.statusCode}: ${resp.body}`);
    }

    const result = parseSseJson(resp.body);
    if (!result) {
      throw new Error(`No valid response for command '${command}'`);
    }
    if (result.success === false) {
      throw new Error(`Command '${command}' failed: ${result.error ?? "unknown error"}`);
    }
    return result;
  }

  // ------------------------------------------------------------------
  // PTY session endpoints
  // ------------------------------------------------------------------

  /**
   * Create a PTY session.
   * @param {{command?: string, cols?: number, rows?: number, cwd?: string, envs?: Record<string,string>}} opts
   * @returns {Promise<{pid: number, cols: number, rows: number}>}
   */
  async ptyCreate(opts = {}) {
    const resp = await fetch(`${this.serverUrl}/pty`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(opts),
    });
    if (!resp.ok) {
      const text = await resp.text().catch(() => "");
      throw new Error(`PTY create HTTP ${resp.status}: ${text}`);
    }
    return resp.json();
  }

  /**
   * Write raw bytes to a PTY's stdin.
   * @param {number} pid
   * @param {Buffer} data
   */
  async ptyStdin(pid, data) {
    const resp = await fetch(`${this.serverUrl}/pty/${pid}/stdin`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data: data.toString("base64") }),
    });
    if (!resp.ok) {
      const text = await resp.text().catch(() => "");
      throw new Error(`PTY stdin HTTP ${resp.status}: ${text}`);
    }
    return resp.json();
  }

  /** Resize a PTY. */
  async ptyResize(pid, cols, rows) {
    const resp = await fetch(`${this.serverUrl}/pty/${pid}/resize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cols, rows }),
    });
    if (!resp.ok) {
      const text = await resp.text().catch(() => "");
      throw new Error(`PTY resize HTTP ${resp.status}: ${text}`);
    }
    return resp.json();
  }

  /** Kill a PTY session. */
  async ptyKill(pid) {
    const resp = await fetch(`${this.serverUrl}/pty/${pid}`, { method: "DELETE" });
    if (!resp.ok) {
      const text = await resp.text().catch(() => "");
      throw new Error(`PTY kill HTTP ${resp.status}: ${text}`);
    }
    return resp.json();
  }

  /**
   * Subscribe to a PTY's SSE output stream. Invokes callbacks as events
   * arrive and resolves when the stream ends (process exit or abort).
   *
   * IMPORTANT: call this immediately after ptyCreate — output is only
   * delivered to subscribers connected at the time it is produced; the
   * server keeps no backlog for late subscribers.
   *
   * @param {number} pid
   * @param {{onOutput: (buf: Buffer) => void, onExit: (code: number) => void}} cbs
   * @param {AbortSignal} signal
   */
  async ptyStream(pid, { onOutput, onExit }, signal) {
    if (signal?.aborted) return;
    return new Promise((resolve, reject) => {
      const url = new URL(`${this.serverUrl}/pty/${pid}/stream`);
      const transport = url.protocol === "https:" ? https : http;
      let settled = false;
      let activeRes = null;

      const finish = (err) => {
        if (settled) return;
        settled = true;
        if (signal) signal.removeEventListener("abort", onAbort);
        if (err) reject(err);
        else resolve();
      };

      const req = transport.request(
        url,
        {
          method: "GET",
          headers: { Accept: "text/event-stream" },
          timeout: 0,
        },
        (res) => {
          activeRes = res;
          if ((res.statusCode ?? 0) < 200 || (res.statusCode ?? 0) >= 300) {
            const chunks = [];
            res.on("data", (c) => chunks.push(c));
            res.on("end", () => {
              const text = Buffer.concat(chunks).toString("utf8");
              finish(new Error(`PTY stream HTTP ${res.statusCode}: ${text}`));
            });
            res.on("error", (err) => finish(err));
            return;
          }

          const decoder = new TextDecoder();
          let buf = "";

          res.on("data", (chunk) => {
            buf += decoder.decode(chunk, { stream: true });
            let idx;
            while ((idx = buf.indexOf("\n\n")) !== -1) {
              const event = buf.slice(0, idx);
              buf = buf.slice(idx + 2);
              for (const rawLine of event.split("\n")) {
                const line = rawLine.trim();
                if (!line.startsWith("data:")) continue;
                let payload;
                try {
                  payload = JSON.parse(line.slice(5).trim());
                } catch {
                  continue;
                }
                if (payload.type === "output") {
                  onOutput(Buffer.from(payload.data ?? "", "base64"));
                } else if (payload.type === "exit") {
                  onExit(payload.code ?? 0);
                  res.destroy();
                  finish(null);
                  return;
                }
              }
            }
          });
          res.on("end", () => finish(null));
          res.on("error", (err) => {
            if (signal?.aborted) finish(null);
            else finish(err);
          });
        },
      );

      const onAbort = () => {
        if (activeRes) activeRes.destroy();
        req.destroy();
        finish(null);
      };
      if (signal) signal.addEventListener("abort", onAbort, { once: true });

      req.on("error", (err) => {
        if (signal?.aborted) finish(null);
        else finish(err);
      });

      req.end();
    });
  }
}
