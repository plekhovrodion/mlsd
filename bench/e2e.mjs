// Сквозная проверка игры на стенде: фото в поле камеры → ответ на экране → события.
// Заодно проверяет главное требование приватности: ни один запрос со страницы
// не уходит с телом крупнее 64 КБ и ни один не содержит байты фото.
//
//   node e2e.mjs --base http://localhost:8088 --photo ../data/raw/model_eval/000000181499.jpg

import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
import { parseArgs } from "node:util";
import { chromium } from "playwright";

const { values: args } = parseArgs({
  options: {
    base: { type: "string", default: "http://localhost:8088" },
    photo: { type: "string" },
  },
});

const photo = readFileSync(args.photo);
// Фрагмент из середины файла: если фото уйдёт хоть в каком-то виде без перекодирования,
// эти байты окажутся в теле запроса.
const probe = photo.subarray(photo.length >> 1, (photo.length >> 1) + 64);

const browser = await chromium.launch();
const context = await browser.newContext();
const page = await context.newPage();
const sent = [];
context.on("request", (request) => {
  if (process.env.DEBUG) console.error(request.method(), request.url());
  const body = request.postDataBuffer();
  if (body) sent.push({ url: request.url(), bytes: body.length, leak: body.includes(probe) });
});

page.on("console", (m) => (process.env.DEBUG || m.type() === "error") && console.error("console:", m.type(), m.text()));
page.on("pageerror", (e) => console.error("pageerror:", e.message));
await page.goto(`${args.base}/`);
await page.waitForSelector("#task:not([hidden])", { timeout: 120000 });
const prompt = await page.textContent("#task-prompt");
await page.setInputFiles("#photo", args.photo);
await page.waitForSelector("#result:not([hidden])", { timeout: 60000 });
const result = {
  prompt,
  title: await page.textContent("#result-title"),
  word: await page.textContent("#result-word"),
  status: await page.getAttribute("#result", "class"),
};
assert.equal(result.word, "laptop");
assert.match(result.status, /\bconfirmed\b/);
await page.click(".adult summary");
await page.click('[data-mark="correct"]');
const postedEvents = page.waitForResponse(
  (response) => new URL(response.url()).pathname === "/api/v1/events" &&
    response.request().method() === "POST",
);
// Сворачивание вкладки отправляет накопленные события.
await page.evaluate(() => {
  Object.defineProperty(document, "visibilityState", { value: "hidden", configurable: true });
  document.dispatchEvent(new Event("visibilitychange", { bubbles: true }));
});
const response = await postedEvents;
assert.equal(response.status(), 202);
assert.ok((await response.json()).accepted > 0, "API должен принять события");
const threads = await page.evaluate(() => self.crossOriginIsolated);
await browser.close();

console.log(JSON.stringify({ result, crossOriginIsolated: threads, requests_with_body: sent }, null, 2));
const leaks = sent.filter((r) => r.leak || r.bytes > 64 * 1024);
if (leaks.length || !sent.length) {
  console.error("FAIL: фото или слишком большое тело ушло на сервер, либо события не отправлены");
  process.exit(1);
}
console.log(`OK: фото размером ${photo.length} байт не покинуло страницу`);
