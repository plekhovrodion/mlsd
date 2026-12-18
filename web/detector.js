// Проверка фото в браузере. Повторяет эталон src/photoquest_eval/onnx_infer.py:
// letterbox → ONNX → голос каждого якоря за свой лучший класс → пороги.
// Фото никуда не отправляется: всё считается на устройстве.

import * as ort from "./vendor/ort/ort.wasm.min.mjs";

export const PAD_VALUE = 114;
const MODEL_CACHE = "photoquest-models-v1";

ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
ort.env.wasm.numThreads = Math.min(4, navigator.hardwareConcurrency || 1);
// Без cross-origin isolation (заголовки COOP/COEP) многопоточный WASM недоступен.
export const wasmThreads = () => (self.crossOriginIsolated ? ort.env.wasm.numThreads : 1);

/** RGBA-пиксели фото → тензор (1, 3, size, size) в [0, 1], как ultralytics LetterBox. */
export function letterbox(rgba, width, height, size) {
  const ratio = Math.min(size / height, size / width);
  const newW = Math.round(width * ratio);
  const newH = Math.round(height * ratio);
  const top = Math.round((size - newH) / 2 - 0.1);
  const left = Math.round((size - newW) / 2 - 0.1);
  const plane = size * size;
  const out = new Float32Array(3 * plane).fill(PAD_VALUE / 255);

  // Билинейная интерполяция с центрами пикселей как в cv2.INTER_LINEAR.
  const grid = (dst, src) => {
    const low = new Int32Array(dst);
    const high = new Int32Array(dst);
    const weight = new Float32Array(dst);
    for (let i = 0; i < dst; i++) {
      let p = (i + 0.5) * (src / dst) - 0.5;
      p = Math.min(Math.max(p, 0), src - 1);
      low[i] = Math.floor(p);
      high[i] = Math.min(low[i] + 1, src - 1);
      weight[i] = p - low[i];
    }
    return { low, high, weight };
  };
  const same = newW === width && newH === height;
  const gy = grid(newH, height);
  const gx = grid(newW, width);

  for (let y = 0; y < newH; y++) {
    const wy = gy.weight[y];
    const row0 = gy.low[y] * width;
    const row1 = gy.high[y] * width;
    for (let x = 0; x < newW; x++) {
      const dst = (top + y) * size + (left + x);
      for (let c = 0; c < 3; c++) {
        let value;
        if (same) {
          value = rgba[(y * width + x) * 4 + c];
        } else {
          const wx = gx.weight[x];
          const a = rgba[(row0 + gx.low[x]) * 4 + c];
          const b = rgba[(row0 + gx.high[x]) * 4 + c];
          const d = rgba[(row1 + gx.low[x]) * 4 + c];
          const e = rgba[(row1 + gx.high[x]) * 4 + c];
          const top_ = a * (1 - wx) + b * wx;
          const bottom = d * (1 - wx) + e * wx;
          value = Math.round(top_ * (1 - wy) + bottom * wy);
        }
        out[c * plane + dst] = Math.min(255, Math.max(0, value)) / 255;
      }
    }
  }
  return new ort.Tensor("float32", out, [1, 3, size, size]);
}

/** Выход YOLO (1, 4 + классы, якоря) → score присутствия каждого класса. */
export function presenceFromOutput(data, dims, conf) {
  const [, channels, anchors] = dims;
  const classes = channels - 4;
  const scores = new Float32Array(classes);
  for (let a = 0; a < anchors; a++) {
    let best = -Infinity;
    let bestClass = 0;
    for (let c = 0; c < classes; c++) {
      const value = data[(4 + c) * anchors + a];
      if (value > best) {
        best = value;
        bestClass = c;
      }
    }
    if (best > conf && best > scores[bestClass]) scores[bestClass] = best;
  }
  return scores;
}

/** Статус задания: как Thresholds.decide в эталоне. */
export function decide(score, rule) {
  if (score > rule.high) return "confirmed";
  if (score <= rule.low) return "not_found";
  return "uncertain";
}

async function sha256Hex(buffer) {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Скачивает модель один раз: кэш по SHA-256, повторные запуски работают офлайн. */
export async function fetchModel(manifest, onProgress = () => {}) {
  const { url, sha256, size_bytes: total } = manifest.model;
  const cacheKey = new URL(`${url}?sha256=${sha256}`, location.href).href;
  const cache = "caches" in self ? await caches.open(MODEL_CACHE) : null;
  const cached = cache && (await cache.match(cacheKey));
  if (cached) {
    onProgress(1, true);
    return { buffer: await cached.arrayBuffer(), fromCache: true };
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Модель не скачалась: HTTP ${response.status}`);
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(total ? received / total : 0, false);
  }
  const buffer = await new Blob(chunks).arrayBuffer();
  const actual = await sha256Hex(buffer);
  if (actual !== sha256) throw new Error("Контрольная сумма модели не совпала");
  if (cache) await cache.put(cacheKey, new Response(buffer));
  return { buffer, fromCache: false };
}

export class Detector {
  static async create(manifest, buffer) {
    const session = await ort.InferenceSession.create(buffer, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    return new Detector(manifest, session);
  }

  constructor(manifest, session) {
    this.manifest = manifest;
    this.session = session;
    this.size = manifest.image_size;
    this.inputName = session.inputNames[0];
  }

  /** RGBA-пиксели → score классов модели в порядке manifest.classes. */
  async scoresFromPixels(rgba, width, height) {
    const input = letterbox(rgba, width, height, this.size);
    const outputs = await this.session.run({ [this.inputName]: input });
    const output = outputs[this.session.outputNames[0]];
    return presenceFromOutput(output.data, output.dims, this.manifest.conf);
  }

  /** Фото (File/Blob) → { score, status } для класса задания и время по шагам. */
  async check(file, target) {
    const started = performance.now();
    const { rgba, width, height } = await decodePhoto(file);
    const decoded = performance.now();
    const scores = await this.scoresFromPixels(rgba, width, height);
    const index = this.manifest.classes.indexOf(target);
    const score = scores[index];
    const status = decide(score, this.manifest.thresholds[target]);
    return {
      score,
      status,
      timings: { decode_ms: decoded - started, total_ms: performance.now() - started },
    };
  }
}

/** Фото → RGBA с учётом EXIF-поворота, как read_rgb в эталоне. */
export async function decodePhoto(file) {
  // Без пересчёта цветового профиля: OpenCV в обучении и оценке его тоже не делал.
  const bitmap = await createImageBitmap(file, {
    imageOrientation: "from-image",
    colorSpaceConversion: "none",
  });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  const { data } = context.getImageData(0, 0, bitmap.width, bitmap.height);
  bitmap.close();
  return { rgba: data, width: canvas.width, height: canvas.height };
}
