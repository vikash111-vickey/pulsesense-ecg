import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import net from "node:net";
import path from "node:path";

const ROOT = path.resolve(import.meta.dirname, "..");
const KEY_PATH = path.join(ROOT, "deploy", "certs", "key.pem");
const CERT_PATH = path.join(ROOT, "deploy", "certs", "cert.pem");
const HTTPS_PORT = Number(process.env.PULSESENSE_HTTPS_PORT || 3443);

const options = {
  key: fs.readFileSync(KEY_PATH),
  cert: fs.readFileSync(CERT_PATH),
};

function targetForUrl(url = "/") {
  const isBackend =
    url.startsWith("/api/") || url.startsWith("/health") || url.startsWith("/ws/");
  return { host: "127.0.0.1", port: isBackend ? 8000 : 3000 };
}

const server = https.createServer(options, (req, res) => {
  const target = targetForUrl(req.url || "/");
  const proxyReq = http.request(
    {
      hostname: target.host,
      port: target.port,
      path: req.url,
      method: req.method,
      headers: {
        ...req.headers,
        host: `${target.host}:${target.port}`,
      },
    },
    (proxyRes) => {
      res.writeHead(proxyRes.statusCode || 502, proxyRes.headers);
      proxyRes.pipe(res, { end: true });
    }
  );
  proxyReq.on("error", (err) => {
    res.writeHead(502, { "Content-Type": "text/plain" });
    res.end(`Proxy error: ${err.message}`);
  });
  req.pipe(proxyReq, { end: true });
});

server.on("upgrade", (req, socket, head) => {
  const target = targetForUrl(req.url || "/");
  const upstream = net.connect(target.port, target.host, () => {
    const reqHeaders = Object.entries(req.headers)
      .map(([k, v]) => `${k}: ${Array.isArray(v) ? v.join(", ") : v}`)
      .join("\r\n");
    upstream.write(`${req.method} ${req.url} HTTP/1.1\r\n${reqHeaders}\r\n\r\n`);
    if (head && head.length) upstream.write(head);
    socket.pipe(upstream);
    upstream.pipe(socket);
  });
  upstream.on("error", () => socket.destroy());
});

server.listen(HTTPS_PORT, "0.0.0.0", () => {
  console.log(`PulseSense HTTPS proxy listening on https://0.0.0.0:${HTTPS_PORT}`);
});
