// Keeps the whole app on the phone, so that it opens and plays offline. `node stamp.mjs` fills
// in the two lines below; a new version downloads in the background and opens next time.
const VERSION = "table-peak-a995024c1354";
const FILES = ["./","index.html","style.css","manifest.webmanifest","fonts/fredoka.woff2","net/quoridor_net.wasm","icons/icon-192.png","icons/icon-512.png","icons/maskable-512.png","js/agents.js","js/brain.js","js/main.js","js/quoridor-agent.js","js/quoridor-ui.js","js/quoridor.js","js/skyjo-agent.js","js/skyjo-ui.js","js/skyjo.js","js/tictactoe.js","js/ui.js","js/weights.js","js/worker.js","weights/quoridor5.bin","weights/quoridor7.bin","weights/quoridor9.bin","weights/skyjo-many.bin","weights/skyjo.bin"];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(VERSION).then((cache) => cache.addAll(FILES.map((f) => new Request(f, { cache: "reload" })))));
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(
      keys.filter((k) => k.startsWith("table-peak-") && k !== VERSION).map((k) => caches.delete(k)),
    )),
  );
});

self.addEventListener("fetch", (event) => {
  if (event.request.method !== "GET") return;
  event.respondWith(
    caches.open(VERSION)
      .then((cache) => cache.match(event.request, { ignoreSearch: true }))
      .then((hit) => hit ?? fetch(event.request)),
  );
});
