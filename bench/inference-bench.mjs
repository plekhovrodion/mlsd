// Замер инференса на устройстве: web/detector.js в Chromium через Playwright.
//
//   node inference-bench.mjs --models yolo11s_hardneg_640_fp16.onnx:640,yolo11s_hardneg_416.onnx:416 \
//        --images ../data/raw/model_eval --runs 30 --throttle 1,4 --out results/inference.json
//
// Для каждой модели и замедления CPU (CDP Emulation.setCPUThrottlingRate: 4 — примерно
// бюджетный Android-телефон относительно ноутбука) меряет создание сессии и время шагов
// проверки фото: декодирование, letterbox, сеть, разбор выхода. Первые прогоны — прогрев.
// Первую загрузку игры по мобильной сети меряет first-load.mjs.

import { readFileSync, readdirSync, writeFileSync, mkdirSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { chromium } from "playwright";

const { values: args } = parseArgs({
  options: {
    base: { type: "string", default: "http://localhost:8088" },
    models: { type: "string" },
    images: { type: "string" },
    runs: { type: "string", default: "30" },
    warmup: { type: "string", default: "3" },
    throttle: { type: "string", default: "1,4" },
    threads: { type: "string", default: "4" },
    out: { type: "string" },
  },
});

const runs = Number(args.runs);
const warmup = Number(args.warmup);
const images = readdirSync(args.images)
  .filter((name) => name.endsWith(".jpg"))
  .sort()
  .slice(0, runs + warmup);
const models = args.models.split(",").map((item) => {
  const [file, size] = item.split(":");
  return { file, size: Number(size) };
});

const quantile = (values, q) => {
  const sorted = [...values].sort((a, b) => a - b);
  const position = (sorted.length - 1) * q;
  const low = Math.floor(position);
  const high = Math.ceil(position);
  return sorted[low] + (sorted[high] - sorted[low]) * (position - low);
};
const summarize = (values) => ({
  p50: quantile(values, 0.5),
  p95: quantile(values, 0.95),
  mean: values.reduce((a, b) => a + b, 0) / values.length,
});

async function openPage(browser, throttle) {
  const context = await browser.newContext({ serviceWorkers: "block" });
  const page = await context.newPage();
  await page.route("**/test-images/*", (route) =>
    route.fulfill({
      body: readFileSync(join(args.images, basename(new URL(route.request().url()).pathname))),
      contentType: "image/jpeg",
      headers: { "Cross-Origin-Resource-Policy": "same-origin" },
    }),
  );
  const cdp = await context.newCDPSession(page);
  await cdp.send("Emulation.setCPUThrottlingRate", { rate: throttle });
  // Пустая страница того же сайта: index.html запустил бы игру и её загрузку модели.
  await page.goto(`${args.base}/health`);
  return { context, page, cdp };
}

async function benchModel(browser, model, throttle) {
  const { context, page } = await openPage(browser, throttle);
  const result = await page.evaluate(
    async ({ model, images, warmup, threads }) => {
      const ort = await import("./vendor/ort/ort.wasm.min.mjs");
      ort.env.wasm.numThreads = threads;
      const { Detector, decodePhoto, letterbox, presenceFromOutput } = await import(
        "./detector.js"
      );
      const buffer = await (await fetch(`/models/${model.file}`)).arrayBuffer();
      const created = performance.now();
      const manifest = { image_size: model.size, conf: 0.001, classes: [], thresholds: {} };
      const detector = await Detector.create(manifest, buffer);
      const sessionMs = performance.now() - created;
      const steps = { decode: [], letterbox: [], run: [], decode_output: [], total: [] };
      for (const [i, name] of images.entries()) {
        const blob = await (await fetch(`/test-images/${name}`)).blob();
        const t0 = performance.now();
        const { rgba, width, height } = await decodePhoto(blob);
        const t1 = performance.now();
        const input = letterbox(rgba, width, height, model.size);
        const t2 = performance.now();
        const outputs = await detector.session.run({ [detector.inputName]: input });
        const t3 = performance.now();
        const output = outputs[detector.session.outputNames[0]];
        presenceFromOutput(output.data, output.dims, 0.001);
        const t4 = performance.now();
        if (i < warmup) continue;
        steps.decode.push(t1 - t0);
        steps.letterbox.push(t2 - t1);
        steps.run.push(t3 - t2);
        steps.decode_output.push(t4 - t3);
        steps.total.push(t4 - t0);
      }
      return {
        sessionMs,
        steps,
        crossOriginIsolated: self.crossOriginIsolated,
        threads: ort.env.wasm.numThreads,
      };
    },
    { model, images, warmup, threads: Number(args.threads) },
  );
  await context.close();
  return {
    model: model.file,
    image_size: model.size,
    cpu_throttle: throttle,
    threads: result.crossOriginIsolated ? result.threads : 1,
    session_create_ms: result.sessionMs,
    ...Object.fromEntries(Object.entries(result.steps).map(([k, v]) => [k, summarize(v)])),
    runs: result.steps.total.length,
  };
}

const browser = await chromium.launch();
const report = { runs, warmup, inference: [] };
for (const model of models) {
  for (const throttle of args.throttle.split(",").map(Number)) {
    const row = await benchModel(browser, model, throttle);
    report.inference.push(row);
    console.log(
      `${model.file} ×${throttle}: run p50 ${row.run.p50.toFixed(0)} мс, ` +
        `total p95 ${row.total.p95.toFixed(0)} мс, threads ${row.threads}`,
    );
  }
}
await browser.close();

if (args.out) {
  mkdirSync(dirname(resolve(args.out)), { recursive: true });
  writeFileSync(args.out, JSON.stringify(report, null, 2) + "\n");
}
