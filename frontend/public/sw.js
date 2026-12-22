const CACHE_NAME = "pulsesense-shell-v2";
const STATIC_URLS = [
  "/",
  "/analyze",
  "/live-listen",
  "/camera",
  "/sensor",
  "/history",
  "/model-lab",
  "/learn",
  "/about",
  "/offline/metadata.json",
  "/offline/sample_library.json",
  "/offline/phase2_evaluation.json",
  "/offline/dl_weights.bin",
  "/offline/rf_weights.bin",
];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(STATIC_URLS)).catch(() => undefined)
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  // Never cache API, health, or WebSocket requests so history/delete-all stays accurate
  if (event.request.method !== "GET" || url.pathname.startsWith("/api/") || url.pathname.startsWith("/health")) {
    return;
  }
  event.respondWith(
    fetch(event.request).catch(() => caches.match(event.request))
  );
});
