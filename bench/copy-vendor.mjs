// Копирует сборку onnxruntime-web (WASM) в web/vendor/ort. Папка не хранится в git:
// файлы WASM весят ~10 МБ, а в продакшене их раздаёт CDN вместе со статикой.
import { cpSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const source = join(here, "node_modules/onnxruntime-web/dist");
const target = join(here, "../web/vendor/ort");
mkdirSync(target, { recursive: true });
for (const file of [
  "ort.wasm.min.mjs",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
]) {
  cpSync(join(source, file), join(target, file));
}
console.log(`onnxruntime-web скопирован в ${target}`);
