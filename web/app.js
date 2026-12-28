// Игровой сценарий: задание → фото → проверка на устройстве → ответ и событие без фото.

import { Detector, fetchModel, wasmThreads } from "./detector.js";

const API = new URL("./api/v1/", location.href);
const sessionId = crypto.randomUUID();
const pending = [];
const $ = (id) => document.getElementById(id);

const TEXT = {
  confirmed: { title: "Верно! Молодец!", hint: "" },
  uncertain: {
    title: "Не уверен…",
    hint: "Подойди ближе, чтобы предмет был в центре и хорошо освещён, и сфотографируй ещё раз.",
  },
  not_found: {
    title: "Пока не нашёл",
    hint: "Попробуй найти этот предмет и сфотографировать его поближе.",
  },
};

const state = { tasks: [], index: 0, attempts: 0, detector: null, manifest: null, last: null };

function show(id) {
  for (const section of document.querySelectorAll("main > section")) {
    section.hidden = section.id !== id;
  }
}

// Только платформа и браузер с мажорной версией: полный User-Agent почти уникален
// и не нужен для анализа (design doc, раздел 4.5).
function device() {
  const data = navigator.userAgentData;
  if (data?.brands) {
    const brand = data.brands.find((b) => !/Not.A.Brand|Chromium/.test(b.brand)) || data.brands[0];
    return `${data.platform || "?"} / ${brand.brand} ${brand.version}`.slice(0, 128);
  }
  const ua = navigator.userAgent;
  const platform =
    ["iPhone", "iPad", "Android", "Windows", "Mac OS X", "Linux"].find((p) => ua.includes(p)) || "?";
  const browser =
    /(?:CriOS|FxiOS|EdgiOS|Firefox|Edg|YaBrowser|Version)\/(\d+)/.exec(ua) ||
    /Chrome\/(\d+)/.exec(ua);
  const name = browser ? browser[0].split("/")[0].replace("Version", "Safari") : "?";
  return `${platform} / ${name} ${browser?.[1] || ""}`.trim();
}

function track(type, fields = {}) {
  pending.push({
    event_id: crypto.randomUUID(),
    session_id: sessionId,
    ts: new Date().toISOString(),
    type,
    model_version: state.manifest?.model_version,
    rule_version: state.manifest?.rule_version,
    image_size: state.manifest?.image_size,
    device: device(),
    ...fields,
  });
  if (pending.length >= 10) flush();
}

function flush() {
  if (!pending.length) return;
  const body = JSON.stringify({ events: pending.splice(0, 50) });
  // keepalive позволяет дослать события при закрытии вкладки; без сети они теряются —
  // это допустимо: события нужны для оценки, игра от них не зависит.
  fetch(new URL("events", API), {
    method: "POST",
    headers: { "content-type": "application/json" },
    body,
    keepalive: true,
  }).catch(() => {});
}

function currentTask() {
  return state.tasks[state.index % state.tasks.length];
}

function showTask() {
  const task = currentTask();
  state.attempts = 0;
  $("task-room").textContent = task.room;
  $("task-prompt").textContent = task.prompt_ru;
  $("photo").value = "";
  show("task");
}

function speak(word) {
  if (!("speechSynthesis" in self)) return;
  const utterance = new SpeechSynthesisUtterance(word);
  utterance.lang = "en-US";
  utterance.rate = 0.8;
  speechSynthesis.speak(utterance);
}

async function onPhoto(file) {
  const task = currentTask();
  state.attempts += 1;
  show("checking");
  try {
    const result = await state.detector.check(file, task.target);
    state.last = { task, result };
    const text = TEXT[result.status];
    $("result").className = `card ${result.status}`;
    $("result-title").textContent = text.title;
    $("result-word").textContent = result.status === "confirmed" ? task.word_en : "";
    $("result-hint").textContent =
      result.status !== "confirmed" && state.attempts >= 3
        ? "Это задание сложное — можно выбрать другое."
        : text.hint;
    const photo = $("result-photo");
    if (photo.src) URL.revokeObjectURL(photo.src);
    photo.src = URL.createObjectURL(file);
    for (const details of document.querySelectorAll(".adult")) details.open = false;
    show("result");
    if (result.status === "confirmed") speak(task.word_en);
    track("check", {
      task_id: task.task_id,
      status: result.status,
      score: Math.min(1, Math.max(0, result.score)),
      latency_ms: result.timings.total_ms,
      reason: state.attempts > 1 ? `attempt_${state.attempts}` : null,
    });
  } catch (error) {
    fail(error);
  }
}

function fail(error) {
  console.error(error);
  $("error-text").textContent = error.message || String(error);
  show("error");
  track("error", { reason: (error.name || "Error").slice(0, 64) });
  flush();
}

async function start() {
  if ("serviceWorker" in navigator) {
    navigator.serviceWorker.register("sw.js").catch(() => {});
  }
  const [tasks, manifest] = await Promise.all([
    fetch(new URL("tasks", API)).then((r) => r.json()),
    fetch(new URL("model/manifest", API)).then((r) => {
      if (!r.ok) throw new Error("Сервер не отдал описание модели");
      return r.json();
    }),
  ]);
  state.tasks = tasks.tasks;
  state.manifest = manifest;
  track("session_start");

  const loadStarted = performance.now();
  const { buffer, fromCache } = await fetchModel(manifest, (share, cached) => {
    $("loading-progress").value = share;
    $("loading-text").textContent = cached
      ? "Модель уже на устройстве"
      : `Загружаем модель… ${Math.round(share * 100)}%`;
  });
  state.detector = await Detector.create(manifest, buffer);
  track("model_loaded", {
    latency_ms: performance.now() - loadStarted,
    reason: fromCache ? "cache" : "network",
    threads: wasmThreads(),
  });
  $("meta").textContent = `Модель ${manifest.model_version}, правило ${manifest.rule_version}`;
  showTask();
}

$("photo").addEventListener("change", (event) => {
  const [file] = event.target.files;
  if (file) onPhoto(file);
});
$("again").addEventListener("click", () => {
  $("photo").value = "";
  show("task");
});
$("next").addEventListener("click", () => {
  state.index += 1;
  showTask();
});
$("skip").addEventListener("click", () => {
  track("check", { task_id: currentTask().task_id, reason: "skipped" });
  state.index += 1;
  showTask();
});
$("reload").addEventListener("click", () => location.reload());
for (const button of document.querySelectorAll("[data-mark]")) {
  button.addEventListener("click", () => {
    if (!state.last) return;
    track("adult_mark", {
      task_id: state.last.task.task_id,
      status: state.last.result.status,
      adult_mark: button.dataset.mark,
    });
    button.closest("details").open = false;
  });
}
addEventListener("visibilitychange", () => {
  if (document.visibilityState === "hidden") flush();
});
addEventListener("pagehide", flush);

start().catch(fail);
