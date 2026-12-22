#!/usr/bin/env node
// Minimal static server for the PinyinASR browser demo.
// COOP/COEP enable SharedArrayBuffer so ONNX Runtime Web can use 4 WASM threads.
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
const port = Number(process.env.PORT || 8787);
const host = process.env.HOST || "127.0.0.1";
const mime = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
  ".wav": "audio/wav",
  ".mp3": "audio/mpeg",
  ".webm": "audio/webm",
  ".txt": "text/plain; charset=utf-8",
  ".md": "text/markdown; charset=utf-8",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".ico": "image/x-icon",
};

const server = http.createServer((req, res) => {
  try {
    const url = new URL(req.url || "/", "http://localhost");
    let rel = decodeURIComponent(url.pathname);
    if (rel === "/") rel = "/index.html";
    const filePath = path.resolve(root, "." + rel);
    if (!filePath.startsWith(root + path.sep)) {
      res.writeHead(403); res.end("Forbidden"); return;
    }
    if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" }); res.end("Not found"); return;
    }
    const stat = fs.statSync(filePath);
    const ext = path.extname(filePath).toLowerCase();
    const isAsset = rel.startsWith("/model/") || rel.startsWith("/ort/");
    const headers = {
      "Content-Type": mime[ext] || "application/octet-stream",
      "Content-Length": stat.size,
      "Cache-Control": isAsset ? "public, max-age=86400" : "no-store",
      // Enable cross-origin isolation for multi-threaded WASM.
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Resource-Policy": "same-origin",
      "Access-Control-Allow-Origin": "*",
    };
    if (req.method === "HEAD") {
      res.writeHead(200, headers); res.end(); return;
    }
    if (req.method !== "GET") {
      res.writeHead(405, { "Content-Type": "text/plain" }); res.end("Method not allowed"); return;
    }
    res.writeHead(200, headers);
    fs.createReadStream(filePath).pipe(res);
  } catch (e) {
    res.writeHead(500, { "Content-Type": "text/plain; charset=utf-8" });
    res.end(String(e?.message || e));
  }
});
server.listen(port, host, () => {
  console.log(`PinyinASR demo: http://${host}:${port}/`);
});
