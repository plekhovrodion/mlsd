// Первый запуск игры без кэша при эмуляции мобильной сети: от перехода по ссылке
// до карточки задания (страница, onnxruntime-web, манифест, модель, создание сессии).
// Модель выбирает сервер (PHOTOQUEST_MODEL_FILE), поэтому скрипт меряет то, что
// сейчас отдаёт стенд; второй прогон в том же профиле показывает запуск из кэша
// (HTTP-кэш и Cache API). Service worker выключен: его загрузки идут мимо эмуляции
// сети страницы, и первый запуск выглядел бы быстрее, чем есть.
//
//   node first-load.mjs --base http://localhost:8088 --network 20/10/40,10/5/60 \
//        --runs 3 --out results/first_load_int8.json

import { writeFileSync, mkdirSync, existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { parseArgs } from "node:util";
import { chromium } from "playwright";

const { values: args } = parseArgs({
  options: {
    base: { type: "string", default: "http://localhost:8088" },
    network: { type: "string", default: "20/10/40,10/5/60" },
    runs: { type: "string", default: "3" },
    out: { type: "string" },
  },
});

async function emulate(context, page, network) {
  const [downMbit, upMbit, rttMs] = network.split("/").map(Number);
  const cdp = await context.newCDPSession(page);
  await cdp.send("Network.enable");
  await cdp.send("Network.emulateNetworkConditions", {
    offline: false,
    latency: rttMs,
    downloadThroughput: (downMbit * 1e6) / 8,
    uploadThroughput: (upMbit * 1e6) / 8,
  });
  return { cdp, conditions: { down_mbit: downMbit, up_mbit: upMbit, rtt_ms: rttMs } };
}

async function openGame(page) {
  const started = Date.now();
  await page.goto(`${args.base}/`);
  await page.waitForSelector("#task:not([hidden])", { timeout: 300000 });
  return Date.now() - started;
}

const browser = await chromium.launch();
const rows = [];
for (const network of args.network.split(",")) {
  for (let run = 0; run < Number(args.runs); run += 1) {
    // Новый профиль: пустые HTTP-кэш и Cache API.
    const context = await browser.newContext({ serviceWorkers: "block" });
    const page = await context.newPage();
    let bytes = 0;
    const { cdp, conditions } = await emulate(context, page, network);
    // Байты по сети с учётом сжатия (content-length при gzip не приходит).
    cdp.on("Network.loadingFinished", (event) => {
      bytes += event.encodedDataLength;
    });
    const coldMs = await openGame(page);
    const manifest = await page.evaluate(() =>
      fetch("/api/v1/model/manifest").then((r) => r.json()),
    );
    const transferred = bytes;
    // Повторный запуск: модель из Cache API, оболочка и WASM из HTTP-кэша.
    const page2 = await context.newPage();
    await emulate(context, page2, network);
    const warmMs = await openGame(page2);
    await context.close();
    const row = {
      model: manifest.model.url.split("/").pop(),
      model_bytes: manifest.model.size_bytes,
      transferred_bytes: transferred,
      network: conditions,
      cold_ms: coldMs,
      warm_ms: warmMs,
    };
    rows.push(row);
    console.log(
      `${row.model} ${network}: первый запуск ${(coldMs / 1000).toFixed(1)} с ` +
        `(${(transferred / 1e6).toFixed(1)} МБ), повторный ${(warmMs / 1000).toFixed(1)} с`,
    );
  }
}
await browser.close();

if (args.out) {
  mkdirSync(dirname(resolve(args.out)), { recursive: true });
  const previous = existsSync(args.out) ? JSON.parse(readFileSync(args.out, "utf8")) : [];
  writeFileSync(args.out, JSON.stringify([...previous, ...rows], null, 2) + "\n");
}
