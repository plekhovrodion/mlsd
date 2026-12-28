// Сверка браузерного инференса (web/detector.js в Chromium) с Python-эталоном.
//
//   node parity.mjs --model yolo11s_hardneg_640.onnx --images ../data/raw/model_eval \
//        --reference results/raw/reference_640.json --out results/parity_640.json
//
// Сервис должен работать на --base (по умолчанию http://localhost:8088): он отдаёт
// web/ и /models/. Фото подкладываются в страницу через перехват запросов.

import { readFileSync, readdirSync, writeFileSync, mkdirSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { chromium } from "playwright";

const { values: args } = parseArgs({
  options: {
    base: { type: "string", default: "http://localhost:8088" },
    model: { type: "string" },
    images: { type: "string" },
    reference: { type: "string" },
    limit: { type: "string", default: "200" },
    out: { type: "string" },
    "scores-out": { type: "string" },
  },
});

const reference = JSON.parse(readFileSync(args.reference, "utf8"));
const names = readdirSync(args.images)
  .filter((name) => name.endsWith(".jpg"))
  .sort()
  .slice(0, Number(args.limit));

const browser = await chromium.launch();
// Service worker перехватывает запросы раньше page.route, поэтому в сверке он выключен.
const context = await browser.newContext({ serviceWorkers: "block" });
const page = await context.newPage();
await page.route("**/test-images/*", (route) =>
  route.fulfill({
    body: readFileSync(join(args.images, basename(new URL(route.request().url()).pathname))),
    contentType: "image/jpeg",
    headers: { "Cross-Origin-Resource-Policy": "same-origin" },
  }),
);
// Пустая страница того же сайта: index.html запустил бы игру и её загрузку модели.
  await page.goto(`${args.base}/health`);

const browserScores = await page.evaluate(
  async ({ model, names, imageSize, conf, classes }) => {
    const { Detector, decodePhoto } = await import("./detector.js");
    const buffer = await (await fetch(`/models/${model}`)).arrayBuffer();
    const manifest = { image_size: imageSize, conf, classes, thresholds: {} };
    const detector = await Detector.create(manifest, buffer);
    const out = {};
    for (const name of names) {
      const blob = await (await fetch(`/test-images/${name}`)).blob();
      const { rgba, width, height } = await decodePhoto(blob);
      out[name] = Array.from(await detector.scoresFromPixels(rgba, width, height));
    }
    return out;
  },
  {
    model: args.model,
    names,
    imageSize: reference.image_size,
    conf: reference.conf,
    classes: reference.classes,
  },
);
await browser.close();

const thresholds = reference.classes.map((name) => reference.thresholds[name].high);
let maxAbs = 0;
let agree = 0;
let total = 0;
const diffs = [];
for (const name of names) {
  const ours = browserScores[name];
  const ref = reference.scores[name];
  ours.forEach((score, i) => {
    const diff = Math.abs(score - ref[i]);
    diffs.push(diff);
    maxAbs = Math.max(maxAbs, diff);
    agree += score > thresholds[i] === ref[i] > thresholds[i] ? 1 : 0;
    total += 1;
  });
}
diffs.sort((a, b) => a - b);
const summary = {
  model: args.model,
  images: names.length,
  pairs: total,
  max_abs_diff: maxAbs,
  p99_abs_diff: diffs[Math.floor(0.99 * (diffs.length - 1))],
  mean_abs_diff: diffs.reduce((a, b) => a + b, 0) / diffs.length,
  decision_agreement: agree / total,
};
console.log(JSON.stringify(summary, null, 2));
if (args["scores-out"]) {
  // Тот же формат, что у scripts/reference_scores.py: можно сравнить с любым эталоном.
  mkdirSync(dirname(resolve(args["scores-out"])), { recursive: true });
  writeFileSync(
    args["scores-out"],
    JSON.stringify({ model: `browser:${args.model}`, scores: browserScores }),
  );
}
if (args.out) {
  mkdirSync(dirname(resolve(args.out)), { recursive: true });
  writeFileSync(args.out, JSON.stringify(summary, null, 2) + "\n");
}
