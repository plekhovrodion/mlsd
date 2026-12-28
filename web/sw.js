// Service worker: оболочка игры и onnxruntime-web кэшируются, чтобы после первой
// загрузки игра открывалась без сети. Модель кэширует detector.js по SHA-256.
// При установке берём только лёгкую оболочку: WASM (~3 МБ в gzip) страница качает
// сама, и предзагрузка здесь скачала бы его второй раз по мобильной сети. Он попадёт
// в кэш через обработчик fetch ниже, как только страница перейдёт под контроль.
const SHELL = "photoquest-shell-v2";
const FILES = ["./", "index.html", "style.css", "app.js", "detector.js"];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(SHELL).then((cache) => cache.addAll(FILES)));
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys
            .filter((key) => key.startsWith("photoquest-shell-") && key !== SHELL)
            .map((key) => caches.delete(key)),
        ),
      ),
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== "GET" || url.origin !== location.origin) return;
  // API: сначала сеть, при её отсутствии — последний ответ (каталог и манифест).
  if (url.pathname.includes("/api/")) {
    event.respondWith(
      fetch(event.request)
        .then((response) => {
          const copy = response.clone();
          caches.open(SHELL).then((cache) => cache.put(event.request, copy));
          return response;
        })
        .catch(() => caches.match(event.request)),
    );
    return;
  }
  // Оболочка: из кэша, обновление в фоне.
  event.respondWith(
    caches.match(event.request).then((cached) => {
      const network = fetch(event.request).then((response) => {
        if (response.ok && !url.pathname.startsWith("/models/")) {
          const copy = response.clone();
          caches.open(SHELL).then((cache) => cache.put(event.request, copy));
        }
        return response;
      });
      if (cached) {
        network.catch(() => {});
        return cached;
      }
      return network;
    }),
  );
});
