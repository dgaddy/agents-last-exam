#!/usr/bin/env node
/**
 * SSRF-guarded Web Fetch MCP Server (stdio).
 *
 * Exposes a lightweight `fetch` tool (surfaced as `mcp_web_fetch` in AGY CLI)
 * for parity with ALE-Claw's `web_fetch` tool: HTTP(S) GET with SSRF checks on
 * every redirect hop, HTML-to-Markdown/text extraction, size/char caps, and a
 * per-process TTL cache.
 *
 * Security note: This server runs inside the task VM (where the agent already
 * has shell access to `curl`/`wget`) and does not pin DNS across `dns.lookup`
 * in `assertUrlSafe` and the subsequent `fetch()` call. The SSRF checks are
 * defense-in-depth for `mcp_web_fetch` (and GCP metadata at `169.254.169.254`
 * separately requires `Metadata-Flavor: Google`, which this client never sends).
 */

import dns from "node:dns/promises";
import net from "node:net";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { z } from "zod";

const DEFAULT_MAX_CHARS = 20000;
const MIN_MAX_CHARS = 100;
const MAX_MAX_CHARS = 100000;
const MAX_RESPONSE_BYTES = 750000;
const MAX_REDIRECTS = 5;
const FETCH_TIMEOUT_MS = 30000;
const CACHE_TTL_MS = 10 * 60 * 1000;
const USER_AGENT =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_7_2) AppleWebKit/537.36 " +
  "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36";

const FETCH_CACHE = new Map();

function isBlockedIpv4(ip) {
  const parts = ip.split(".").map((p) => Number.parseInt(p, 10));
  if (parts.length !== 4 || parts.some((n) => Number.isNaN(n) || n < 0 || n > 255)) {
    return true;
  }
  const [a, b, c] = parts;
  if (a === 0 || a === 10 || a === 127) return true;
  if (a === 100 && b >= 64 && b <= 127) return true;
  if (a === 169 && b === 254) return true;
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 168) return true;
  if (a === 192 && b === 0 && (c === 0 || c === 2)) return true;
  if (a === 198 && (b === 18 || b === 19)) return true;
  if (a >= 224) return true;
  return false;
}

function expandIpv6(raw) {
  const clean = raw.toLowerCase().split("%", 1)[0];
  const v4Tail = clean.match(/^(.*):(\d+\.\d+\.\d+\.\d+)$/);
  let addr = clean;
  if (v4Tail) {
    const octets = v4Tail[2].split(".").map((n) => Number.parseInt(n, 10));
    if (octets.length !== 4 || octets.some((n) => Number.isNaN(n) || n < 0 || n > 255)) {
      return null;
    }
    const hi = ((octets[0] << 8) | octets[1]).toString(16);
    const lo = ((octets[2] << 8) | octets[3]).toString(16);
    addr = `${v4Tail[1]}:${hi}:${lo}`;
  }
  const halves = addr.split("::");
  if (halves.length > 2) return null;
  const left = halves[0] ? halves[0].split(":").filter(Boolean) : [];
  const right = halves.length === 2 && halves[1] ? halves[1].split(":").filter(Boolean) : [];
  const missing = 8 - left.length - right.length;
  if (halves.length === 1 && missing !== 0) return null;
  if (halves.length === 2 && missing < 0) return null;
  const groups = [...left, ...Array(Math.max(0, missing)).fill("0"), ...right];
  if (groups.length !== 8) return null;
  const words = groups.map((g) => Number.parseInt(g, 16));
  if (words.some((w) => Number.isNaN(w) || w < 0 || w > 0xffff)) return null;
  return words;
}

function isBlockedIp(rawIp) {
  const clean = String(rawIp || "").trim().replace(/^\[|\]$/g, "").split("%", 1)[0];
  if (net.isIPv4(clean)) return isBlockedIpv4(clean);
  if (!net.isIPv6(clean)) return true;
  const w = expandIpv6(clean);
  if (!w) return true;
  const allZeroPrefix5 = w[0] === 0 && w[1] === 0 && w[2] === 0 && w[3] === 0 && w[4] === 0;
  // IPv4-mapped (::ffff:0:0/96): evaluate the embedded IPv4 address.
  if (allZeroPrefix5 && w[5] === 0xffff) {
    const v4 = `${w[6] >> 8}.${w[6] & 0xff}.${w[7] >> 8}.${w[7] & 0xff}`;
    return isBlockedIpv4(v4);
  }
  // Reject everything outside global unicast (2000::/3). This covers ::, ::1,
  // IPv4-compatible (::/96), IPv4-translated (::ffff:0:0:0/96),
  // NAT64 (64:ff9b::/96, 64:ff9b:1::/48), discard (100::/64),
  // unique local (fc00::/7), link/site-local (fe80::/10, fec0::/10),
  // and multicast (ff00::/8).
  if ((w[0] & 0xe000) !== 0x2000) return true;
  // Reject transition and special-purpose ranges inside 2000::/3:
  // Teredo (2001::/32), documentation (2001:db8::/32), and 6to4 (2002::/16).
  if (w[0] === 0x2001 && (w[1] === 0 || w[1] === 0x0db8)) return true;
  if (w[0] === 0x2002) return true;
  return false;
}

async function assertUrlSafe(urlStr) {
  let parsed;
  try {
    parsed = new URL(urlStr);
  } catch (err) {
    throw new Error(`Invalid URL ${JSON.stringify(urlStr)}: ${err.message}`);
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(`URL scheme ${JSON.stringify(parsed.protocol)} is not allowed (only http/https).`);
  }
  const host = parsed.hostname.replace(/^\[|\]$/g, "").replace(/\.+$/, "").toLowerCase();
  if (!host) {
    throw new Error(`URL ${JSON.stringify(urlStr)} is missing a host.`);
  }
  if (
    host === "localhost" ||
    host.endsWith(".localhost") ||
    host.endsWith(".local") ||
    host.endsWith(".internal") ||
    host === "metadata.google.internal" ||
    host === "metadata.goog"
  ) {
    throw new Error(`URL ${JSON.stringify(urlStr)} targets a blocked host (${host}).`);
  }
  if (net.isIP(host)) {
    if (isBlockedIp(host)) {
      throw new Error(`URL ${JSON.stringify(urlStr)} resolves to blocked address ${host}.`);
    }
    return parsed.toString();
  }
  let records;
  try {
    records = await dns.lookup(host, { all: true });
  } catch (err) {
    throw new Error(`DNS resolution failed for host ${JSON.stringify(host)}: ${err.message}`);
  }
  if (!records || records.length === 0) {
    throw new Error(`DNS resolution returned no addresses for host ${JSON.stringify(host)}.`);
  }
  for (const rec of records) {
    if (isBlockedIp(rec.address)) {
      throw new Error(
        `URL ${JSON.stringify(urlStr)} resolves to blocked address ${rec.address} for host ${JSON.stringify(host)}.`
      );
    }
  }
  return parsed.toString();
}

function decodeHtmlEntities(text) {
  const named = {
    amp: "&",
    lt: "<",
    gt: ">",
    quot: '"',
    apos: "'",
    nbsp: " ",
    mdash: "—",
    ndash: "–",
    hellip: "...",
    copy: "©",
    reg: "®",
  };
  return text.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, code) => {
    const lower = code.toLowerCase();
    if (lower.startsWith("#x")) {
      const cp = Number.parseInt(lower.slice(2), 16);
      return Number.isInteger(cp) && cp >= 0 && cp <= 0x10ffff
        ? String.fromCodePoint(cp)
        : m;
    }
    if (lower.startsWith("#")) {
      const cp = Number.parseInt(lower.slice(1), 10);
      return Number.isInteger(cp) && cp >= 0 && cp <= 0x10ffff
        ? String.fromCodePoint(cp)
        : m;
    }
    return Object.hasOwn(named, lower) ? named[lower] : m;
  });
}

function stripTags(html) {
  return decodeHtmlEntities(html.replace(/<[^>]+>/g, " "))
    .replace(/[ \t]+/g, " ")
    .trim();
}

function htmlToReadable(html, baseUrl, mode) {
  const titleMatch = html.match(/<title[^>]*>([\s\S]*?)<\/title>/i);
  const title = titleMatch ? stripTags(titleMatch[1]) : "";

  let cleaned = html
    .replace(/<!--[\s\S]*?-->/g, "")
    .replace(/<(script|style|noscript|svg|template|iframe|nav|aside|footer)\b[^>]*>[\s\S]*?<\/\1>/gi, "\n");

  const bodyMatch = cleaned.match(/<body\b[^>]*>([\s\S]*?)<\/body>/i);
  if (bodyMatch) cleaned = bodyMatch[1];

  const codeBlocks = [];
  if (mode === "markdown") {
    cleaned = cleaned.replace(/<pre\b[^>]*>([\s\S]*?)<\/pre>/gi, (_, inner) => {
      const rawCode = decodeHtmlEntities(inner.replace(/<[^>]+>/g, "")).replace(/^\n+|\n+$/g, "");
      const token = `__WEB_FETCH_CODE_BLOCK_${codeBlocks.length}__`;
      codeBlocks.push(`\n\`\`\`\n${rawCode}\n\`\`\`\n`);
      return token;
    });
    cleaned = cleaned.replace(/<code\b[^>]*>([\s\S]*?)<\/code>/gi, (_, inner) => {
      const inline = decodeHtmlEntities(inner.replace(/<[^>]+>/g, "")).replace(/\s+/g, " ").trim();
      return inline ? `\`${inline}\`` : "";
    });
    for (let lvl = 1; lvl <= 6; lvl += 1) {
      const re = new RegExp(`<h${lvl}\\b[^>]*>([\\s\\S]*?)<\\/h${lvl}>`, "gi");
      cleaned = cleaned.replace(re, (_, inner) => {
        const heading = stripTags(inner);
        return heading ? `\n\n${"#".repeat(lvl)} ${heading}\n\n` : "\n";
      });
    }
    cleaned = cleaned.replace(/<a\b[^>]*href=(["'])(.*?)\1[^>]*>([\s\S]*?)<\/a>/gi, (_, _q, href, inner) => {
      const label = stripTags(inner);
      if (!label) return "";
      if (!href || href.startsWith("#") || /^\s*javascript:/i.test(href)) return label;
      let resolved = href;
      try {
        resolved = new URL(href, baseUrl).toString();
      } catch {
        resolved = href;
      }
      return `[${label}](${resolved})`;
    });
    cleaned = cleaned
      .replace(/<li\b[^>]*>/gi, "\n- ")
      .replace(/<t[hd]\b[^>]*>/gi, " | ")
      .replace(/<\/tr>/gi, " |\n")
      .replace(/<hr\b[^>]*\/?>/gi, "\n\n---\n\n");
  } else {
    cleaned = cleaned
      .replace(/<li\b[^>]*>/gi, "\n- ")
      .replace(/<t[hd]\b[^>]*>/gi, "\t")
      .replace(/<\/tr>/gi, "\n");
  }

  cleaned = cleaned
    .replace(/<br\b[^>]*\/?>/gi, "\n")
    .replace(/<\/(p|div|section|article|header|main|blockquote|ul|ol|dl|dt|dd|table|pre)>/gi, "\n\n")
    .replace(/<[^>]+>/g, "");

  let out = decodeHtmlEntities(cleaned)
    .replace(/\r\n?/g, "\n")
    .replace(/[ \t]+\n/g, "\n")
    .replace(/\n[ \t]+/g, "\n")
    .replace(/[ \t]{2,}/g, " ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  for (let i = 0; i < codeBlocks.length; i += 1) {
    out = out.replace(`__WEB_FETCH_CODE_BLOCK_${i}__`, () => codeBlocks[i]);
  }
  return { title, text: out.replace(/\n{3,}/g, "\n\n").trim() };
}

function extractContent(bodyText, contentType, finalUrl, mode) {
  const ct = String(contentType || "").split(";", 1)[0].trim().toLowerCase();
  const looksHtml =
    ct === "text/html" ||
    ct === "application/xhtml+xml" ||
    (!ct && /^\s*(?:<!doctype\s+html|<html\b)/i.test(bodyText));
  if (looksHtml) {
    return htmlToReadable(bodyText, finalUrl, mode);
  }
  return { title: "", text: bodyText };
}

function truncateText(text, maxChars) {
  if (text.length <= maxChars) return { text, truncated: false };
  return {
    text: `${text.slice(0, maxChars)}\n\n[... truncated at ${maxChars} of ${text.length} chars]`,
    truncated: true,
  };
}

async function fetchUrl(rawUrl, extractMode, maxChars) {
  const mode = extractMode === "text" ? "text" : "markdown";
  const cap = Math.min(
    MAX_MAX_CHARS,
    Math.max(MIN_MAX_CHARS, Number.isFinite(maxChars) ? Math.floor(maxChars) : DEFAULT_MAX_CHARS)
  );
  const cacheKey = `${rawUrl}\0${mode}\0${cap}`;
  const cached = FETCH_CACHE.get(cacheKey);
  if (cached && cached.expiresAt > Date.now()) {
    return { ...cached.value, cached: true };
  }

  let currentUrl = await assertUrlSafe(rawUrl);
  let response = null;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);

  try {
    for (let hops = 0; hops <= MAX_REDIRECTS; hops += 1) {
      // Defense-in-depth: `fetch` performs its own DNS lookup (no IP pinning
      // across `assertUrlSafe` and `fetch`); see file header security note.
      response = await fetch(currentUrl, {
        method: "GET",
        redirect: "manual",
        signal: controller.signal,
        headers: {
          "User-Agent": USER_AGENT,
          Accept: "text/markdown, text/html;q=0.9, application/json;q=0.8, text/plain;q=0.8, */*;q=0.1",
          "Accept-Language": "en-US,en;q=0.9",
        },
      });
      if (response.status >= 300 && response.status < 400 && response.headers.get("location")) {
        if (hops === MAX_REDIRECTS) {
          throw new Error(`Too many redirects (>${MAX_REDIRECTS}) while fetching ${rawUrl}.`);
        }
        const nextUrl = new URL(response.headers.get("location"), currentUrl).toString();
        if (response.body) {
          try {
            await response.body.cancel();
          } catch {
            // Best-effort cleanup of redirect body.
          }
        }
        currentUrl = await assertUrlSafe(nextUrl);
        continue;
      }
      break;
    }

    const chunks = [];
    let totalBytes = 0;
    let truncatedBody = false;
    if (response.body) {
      const reader = response.body.getReader();
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!value) continue;
          if (totalBytes + value.byteLength > MAX_RESPONSE_BYTES) {
            const remaining = MAX_RESPONSE_BYTES - totalBytes;
            if (remaining > 0) chunks.push(value.subarray(0, remaining));
            truncatedBody = true;
            await reader.cancel();
            break;
          }
          chunks.push(value);
          totalBytes += value.byteLength;
        }
      } finally {
        reader.releaseLock();
      }
    }
    const bodyText = Buffer.concat(chunks.map((c) => Buffer.from(c))).toString("utf8");
    if (response.status >= 400) {
      throw new Error(`HTTP ${response.status} fetching ${currentUrl}: ${bodyText.slice(0, 400)}`);
    }
    const contentType = response.headers.get("content-type") || "";
    const { title, text } = extractContent(bodyText, contentType, currentUrl, mode);
    const { text: finalText, truncated: truncatedChars } = truncateText(text, cap);
    const result = {
      url: rawUrl,
      finalUrl: currentUrl,
      status: response.status,
      contentType: contentType.split(";", 1)[0].trim().toLowerCase(),
      title,
      truncated: truncatedBody || truncatedChars,
      text: finalText,
    };
    FETCH_CACHE.set(cacheKey, { value: result, expiresAt: Date.now() + CACHE_TTL_MS });
    return result;
  } finally {
    clearTimeout(timer);
  }
}

async function runSelfTest() {
  const blockedUrls = [
    "http://127.0.0.1/",
    "http://169.254.169.254/latest/meta-data/",
    "http://10.0.0.1/",
    "http://172.16.0.1/",
    "http://192.168.1.1/",
    "http://[::]/",
    "http://[::1]/",
    "http://[::127.0.0.1]/",
    "http://[::169.254.169.254]/",
    "http://[::ffff:127.0.0.1]/",
    "http://[::ffff:0:127.0.0.1]/",
    "http://[64:ff9b::127.0.0.1]/",
    "http://[64:ff9b:1::127.0.0.1]/",
    "http://[2002:7f00:0001::]/",
    "http://[2001::1]/",
    "http://[2001:db8::1]/",
    "http://[fc00::1]/",
    "http://[fe80::1]/",
    "http://metadata.google.internal/",
    "http://localhost:8080/",
    "file:///etc/passwd",
  ];
  for (const u of blockedUrls) {
    let blocked = false;
    try {
      await assertUrlSafe(u);
    } catch {
      blocked = true;
    }
    if (!blocked) throw new Error(`SSRF self-test failed: ${u} was not blocked`);
  }
  const publicIps = [
    "8.8.8.8",
    "140.82.112.4",
    "2001:4860:4860::8888",
    "2606:4700:4700::1111",
    "::ffff:8.8.8.8",
  ];
  for (const ip of publicIps) {
    if (isBlockedIp(ip)) {
      throw new Error(`SSRF self-test failed: public IP ${ip} was falsely blocked`);
    }
  }
  const decodedEdge = decodeHtmlEntities(
    "&#9999999; &#x110000; &constructor; &toString; &amp; &#x41; &#66;"
  );
  if (decodedEdge !== "&#9999999; &#x110000; &constructor; &toString; & A B") {
    throw new Error(`Entity decode edge-case failed: ${decodedEdge}`);
  }
  const sampleHtml =
    "<html><head><title>Demo &amp; Guide</title><script>evil()</script></head>" +
    '<body><nav>Nav</nav><h1>Title</h1><p>Read <a href="/docs/a.html">Doc&#39;s</a></p>' +
    "<pre><code>x = 1 &lt; 2\necho $$ $&amp; $' $`</code></pre></body></html>";
  const md = extractContent(sampleHtml, "text/html; charset=utf-8", "https://example.org/p", "markdown");
  if (md.title !== "Demo & Guide") throw new Error(`Unexpected title: ${md.title}`);
  if (md.text.includes("evil()") || md.text.includes("Nav")) {
    throw new Error(`Script/nav not stripped: ${md.text}`);
  }
  if (!md.text.includes("# Title") || !md.text.includes("[Doc's](https://example.org/docs/a.html)")) {
    throw new Error(`Markdown conversion failed: ${md.text}`);
  }
  if (!md.text.includes("x = 1 < 2") || !md.text.includes("echo $$ $& $' $`")) {
    throw new Error(`Code block decode failed: ${md.text}`);
  }
  const tr = truncateText("abcdefghij", 5);
  if (!tr.truncated || !tr.text.startsWith("abcde")) {
    throw new Error(`Truncation self-test failed: ${JSON.stringify(tr)}`);
  }
  console.log("web-fetch-mcp self-test passed.");
}

if (process.argv.includes("--self-test")) {
  await runSelfTest();
  process.exit(0);
}

const server = new McpServer({
  name: "web-fetch",
  version: "0.1.0",
});

server.tool(
  "fetch",
  "Fetch and extract readable Markdown or text from an HTTP(S) URL. Use for lightweight web page, documentation, paper, or raw file access without browser automation.",
  {
    url: z.string().describe("HTTP or HTTPS URL to fetch."),
    extractMode: z
      .enum(["markdown", "text"])
      .optional()
      .describe("Output format: 'markdown' (default) or 'text'."),
    maxChars: z
      .number()
      .int()
      .optional()
      .describe(`Character cap on returned text (default ${DEFAULT_MAX_CHARS}, max ${MAX_MAX_CHARS}).`),
  },
  async ({ url, extractMode, maxChars }) => {
    try {
      const res = await fetchUrl(url, extractMode, maxChars);
      const header = [
        `URL: ${res.finalUrl}`,
        `Status: ${res.status}`,
        res.contentType ? `Content-Type: ${res.contentType}` : null,
        res.title ? `Title: ${res.title}` : null,
        res.truncated ? "Truncated: true" : null,
      ]
        .filter(Boolean)
        .join("\n");
      return {
        content: [{ type: "text", text: `${header}\n\n${res.text}` }],
      };
    } catch (err) {
      return {
        isError: true,
        content: [{ type: "text", text: `Error: ${err?.message || String(err)}` }],
      };
    }
  }
);

const transport = new StdioServerTransport();
await server.connect(transport);
