"""Собирает ноутбук ДЗ №4 для Kaggle: качество сжатой модели на полной оценке ДЗ №3.

Запуск: ``python notebooks/build_hw4_notebook.py && ruff format notebooks``.

Выборка Open Images test и COCO val2017 берётся теми же ячейками, что в
``03_evaluate_models.ipynb``. Эталонный инференс без Ultralytics вставляется из
``src/photoquest_eval/onnx_infer.py``: пакет ставится из ветки ``hw_3``, где этого
модуля ещё нет.
"""

from __future__ import annotations

import json
from pathlib import Path

from build_notebooks import COCO_VAL_CELL, EVAL_CELLS, INSTALL, build

HERE = Path(__file__).parent
ROOT = HERE.parent

ONNX_INFER = (ROOT / "src/photoquest_eval/onnx_infer.py").read_text(encoding="utf-8")
ONNX_INFER = ONNX_INFER.split("from __future__ import annotations\n", 1)[1].strip()
THRESHOLDS = json.loads(
    (ROOT / "reports/hw3/kaggle_eval_v3/thresholds_yolo11s_hardneg_640.json").read_text(
        encoding="utf-8"
    )
)

# SHA-256 файлов, на которых сделаны замеры ДЗ №4 (design doc, раздел 4.7).
MODELS = {
    "fp32": (
        "yolo11s_hardneg_640.onnx",
        "2b9a8709b262ff10776760b558d95c8a2139d09aff3a3894077948d561ce4fd7",
    ),
    "int8": (
        "yolo11s_hardneg_640_int8.onnx",
        "d99540aabfbbefb222924886cc5b56f7ef653ea2a6f1ac0f8a144ff091831006",
    ),
}
# Отсортированные ImageID выборки Open Images из ДЗ №3 (openimages_manifest.csv).
OI_IDS_SHA256 = "51711341ebe608933b399549e4690c9b77f9e4d80d60a7790c228634c58661fc"
OI_ANNOTATIONS = next(source for _, source in EVAL_CELLS if "test-images-with-rotation" in source)

CELLS = [
    (
        "markdown",
        """# ДЗ №4. Качество сжатой YOLO11s на полной оценке ДЗ №3

В игре работает YOLO11s-hardneg 640, сжатая до INT8 (статическая квантизация QDQ,
голова детектора в FP32): только она укладывается в первую загрузку ≤ 10 с на 4G
(design doc, раздел 4.7). На 704 фото COCO её решения совпали с FP32 на 97,8%.
Здесь проверяется главное: не ухудшилось ли различение предмета и похожего предмета.

**Что сравнивается.** FP32 и INT8 одного и того же ONNX, один и тот же
эталонный инференс на onnxruntime (CPU), пороги `high` из ДЗ №3 без пересчёта.

**Данные.** Open Images V7 test — 4 315 фото выборки ДЗ №3 (до 400 положительных и
до 800 проверенных отрицательных на класс) и COCO val2017 — 5 000 фото.

**Критерий (записан до запуска).** INT8 принимается без пересчёта порогов, если на
Open Images средний по классам AUC «предмет против проверенного негатива» ниже FP32
не больше чем на 0,01, а recall и FAR при пороге ДЗ №3 отличаются от FP32 не больше
чем на 2 п.п. (парный bootstrap по фото).

**Входные данные:** датасет с двумя файлами ONNX из `models/` репозитория
(SHA-256 сверяются ниже). Ускоритель не нужен: инференс идёт на CPU, как на устройстве.""",
    ),
    ("code", INSTALL),
    (
        "code",
        """import hashlib
import importlib.metadata
import json
import platform
import time
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from photoquest_eval.config import SEED, TARGETS, YOLO_SETTINGS
from photoquest_eval.data import (
    OPENIMAGES_URLS,
    copy_images,
    download_openimages,
    load_coco,
    load_openimages,
    sample_openimages,
)
from photoquest_eval.evaluate import transfer_metrics
from photoquest_eval.inference import Thresholds
from photoquest_eval.metrics import paired_bootstrap_diff

STARTED_UTC = datetime.now(UTC).isoformat()
STARTED = time.perf_counter()
OUTPUT = Path("/kaggle/working/hw4_int8_eval")
OUTPUT.mkdir(parents=True, exist_ok=True)
OI_SAMPLE = {"positives_per_class": 400, "negatives_per_class": 800, "seed": SEED}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_versions(*names):
    return {name: importlib.metadata.version(name) for name in names}""",
    ),
    (
        "markdown",
        """## Эталонный инференс без Ultralytics

Копия `src/photoquest_eval/onnx_infer.py` из ветки `hw_4`: letterbox как в Ultralytics,
score класса — максимум по якорям, у которых этот класс лучший и выше `conf`.
Тот же алгоритм работает в браузере (`web/detector.js`).""",
    ),
    ("code", ONNX_INFER),
    ("markdown", "## Данные\n\n### COCO val2017"),
    ("code", COCO_VAL_CELL),
    ("markdown", "### Open Images V7 test — та же выборка, что в ДЗ №3"),
    ("code", OI_ANNOTATIONS),
    (
        "code",
        """oi_ids = sample_openimages(csv_paths["image_labels"], TARGETS, **OI_SAMPLE)
failed = download_openimages(oi_ids, OI_DIR / "images")
for retry in range(1, 4):
    if not failed:
        break
    print(f"Повтор {retry}: не скачалось {len(failed)} фото — {failed[:5]}", flush=True)
    time.sleep(2 ** retry)
    failed = download_openimages(failed, OI_DIR / "images", workers=4)
if failed:
    raise RuntimeError(f"Open Images: не скачалось {len(failed)} фото — {failed[:10]}")

oi = load_openimages(csv_paths["image_labels"], csv_paths["boxes"], OI_DIR / "images", TARGETS)
oi_meta = pd.read_csv(csv_paths["meta"]).set_index("ImageID")
manifest = oi_meta.reindex(oi.image_ids)[["License", "Author", "OriginalLandingURL", "Rotation"]]
manifest.reset_index(names="ImageID").to_csv(OUTPUT / "openimages_manifest.csv", index=False)
print(f"Open Images: {len(oi.image_ids):,} фото")""",
    ),
    (
        "code",
        f"""ids_sha = hashlib.sha256("\\n".join(sorted(oi.image_ids)).encode()).hexdigest()
expected_ids_sha = "{OI_IDS_SHA256}"
assert ids_sha == expected_ids_sha, "Выборка Open Images отличается от ДЗ №3"
assert not failed, failed[:5]""",
    ),
    ("markdown", "## Модели и score"),
    (
        "code",
        f"""MODELS = {json.dumps(MODELS, indent=4)}
THRESHOLDS_JSON = OUTPUT / "thresholds_yolo11s_hardneg_640.json"
# Пороги ДЗ №3: reports/hw3/kaggle_eval_v3/thresholds_yolo11s_hardneg_640.json.
THRESHOLDS = {json.dumps(THRESHOLDS, indent=4, ensure_ascii=False)}
THRESHOLDS_JSON.write_text(json.dumps(THRESHOLDS, ensure_ascii=False))
thresholds = Thresholds.from_json(THRESHOLDS_JSON)
assert thresholds.image_size == 640

paths = {{}}
for variant, (filename, expected) in MODELS.items():
    found = sorted(Path("/kaggle/input").rglob(filename))
    if not found:
        raise FileNotFoundError(f"Добавьте во входные данные датасет с {{filename}}")
    if sha256(found[0]) != expected:
        raise ValueError(f"SHA-256 {{filename}} не совпал с файлом замеров ДЗ №4")
    paths[variant] = found[0]
{{variant: f"{{path.stat().st_size / 1e6:.1f}} МБ" for variant, path in paths.items()}}""",
    ),
    (
        "code",
        """import onnxruntime as ort

sessions = {
    variant: ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for variant, path in paths.items()
}
input_name = sessions["fp32"].get_inputs()[0].name
conf = YOLO_SETTINGS["conf"]

scores, timings = {}, []
for dataset in (oi, coco):
    # Фото декодируется и проходит letterbox один раз для всех вариантов модели.
    result = {variant: np.zeros((len(dataset.image_ids), len(TARGETS)), np.float32)
              for variant in sessions}
    seconds = dict.fromkeys(sessions, 0.0)
    started = time.perf_counter()
    for row, path in enumerate(dataset.image_paths):
        tensor = letterbox(read_rgb(path), 640)
        for variant, session in sessions.items():
            t0 = time.perf_counter()
            output = session.run(None, {input_name: tensor})[0]
            seconds[variant] += time.perf_counter() - t0
            result[variant][row] = presence_from_output(output, conf)[: len(TARGETS)]
        if row % 1000 == 0:
            print(f"{dataset.name}: {row}/{len(dataset.image_ids)}, "
                  f"{time.perf_counter() - started:.0f} с")
    for variant in sessions:
        scores[(dataset.name, variant)] = result[variant]
        timings.append({"dataset": dataset.name, "variant": variant,
                        "images": len(dataset.image_ids),
                        "ms_per_image": 1000 * seconds[variant] / len(dataset.image_ids)})
np.savez_compressed(
    OUTPUT / "scores_int8.npz",
    **{f"{dataset}__yolo11s_hardneg_{variant}__640": value
       for (dataset, variant), value in scores.items()},
    openimages_ids=np.array(oi.image_ids),
    coco_ids=np.array(coco.image_ids),
)
timings = pd.DataFrame(timings)
timings.to_csv(OUTPUT / "timings_cpu.csv", index=False)
display(timings.round(1))""",
    ),
    (
        "markdown",
        """## Метрики при порогах ДЗ №3

На Open Images негативы — только проверенные человеком, поэтому AUC здесь — различение
предмета и похожего предмета (как 0,805 у FP32 в ДЗ №3). На COCO пороги не подбираются
заново по фолдам: всем вариантам ставится один и тот же порог из `thresholds.json`.""",
    ),
    (
        "code",
        """rows = []
predictions = {}
for dataset in (oi, coco):
    for variant in sessions:
        per_class, predicted = transfer_metrics(
            dataset, scores[(dataset.name, variant)], thresholds, f"yolo11s_hardneg_{variant}"
        )
        for item in per_class:
            item["variant"] = variant
        rows.extend(per_class)
        predictions[(dataset.name, variant)] = predicted
per_class = pd.DataFrame(rows)
per_class.to_csv(OUTPUT / "per_class.csv", index=False)
summary = (
    per_class.groupby(["dataset", "variant"], sort=False)
    .agg(macro_ap=("average_precision", "mean"), macro_auc=("roc_auc", "mean"),
         recall=("recall", "mean"), far=("far", "mean"))
    .reset_index()
)
agreement = []
for dataset in (oi, coco):
    reference = scores[(dataset.name, "fp32")]
    high = np.array([thresholds.rules[t].high for t in TARGETS])
    for variant in sessions:
        current = scores[(dataset.name, variant)]
        known = dataset.labels >= 0
        agreement.append({
            "dataset": dataset.name, "variant": variant,
            "decision_agreement": float(((current > high) == (reference > high))[known].mean()),
            "max_abs_diff": float(np.abs(current - reference).max()),
            "p99_abs_diff": float(np.quantile(np.abs(current - reference), 0.99)),
        })
summary = summary.merge(pd.DataFrame(agreement), on=["dataset", "variant"])
summary.to_csv(OUTPUT / "summary.csv", index=False)
display(summary.round(4))""",
    ),
    (
        "code",
        """diff_rows = []
for dataset in (oi, coco):
    for variant in ("int8",):
        for column, target in enumerate(TARGETS):
            known = dataset.mask(column)
            y = dataset.labels[known, column] == 1
            diff = paired_bootstrap_diff(
                y,
                predictions[(dataset.name, variant)][target][known],
                predictions[(dataset.name, "fp32")][target][known],
            )
            for metric in ("recall", "far"):
                estimate, low, high = diff[metric]
                diff_rows.append({"dataset": dataset.name, "variant": variant, "target": target,
                                  "metric": metric, "diff": estimate, "low": low, "high": high,
                                  "significant": not (low <= 0 <= high)})
significance = pd.DataFrame(diff_rows)
significance.to_csv(OUTPUT / "paired_bootstrap_vs_fp32.csv", index=False)
display(
    significance.groupby(["dataset", "variant", "metric"])
    .agg(mean_diff=("diff", "mean"), significant_classes=("significant", "sum"))
    .round(4)
)""",
    ),
    (
        "code",
        """oi_rows = summary.set_index(["dataset", "variant"]).loc["openimages"]
auc_drop = oi_rows.loc["fp32", "macro_auc"] - oi_rows.loc["int8", "macro_auc"]
recall_diff = oi_rows.loc["int8", "recall"] - oi_rows.loc["fp32", "recall"]
far_diff = oi_rows.loc["int8", "far"] - oi_rows.loc["fp32", "far"]
verdict = {
    "auc_drop": float(auc_drop),
    "recall_diff_pp": float(100 * recall_diff),
    "far_diff_pp": float(100 * far_diff),
    "accepted": bool(auc_drop <= 0.01 and abs(recall_diff) <= 0.02 and abs(far_diff) <= 0.02),
}
verdict""",
    ),
    (
        "code",
        """metadata = {
    "repo_ref": REPO_REF,
    "repo_commit": REPO_COMMIT,
    "targets": list(TARGETS),
    "yolo_settings": YOLO_SETTINGS,
    "openimages_sample": OI_SAMPLE,
    "openimages_images": len(oi.image_ids),
    "openimages_ids_sha256": ids_sha,
    "coco_val_images": len(coco.image_ids),
    "model_sha256": {variant: sha256(path) for variant, path in paths.items()},
    "verdict": verdict,
    "python": platform.python_version(),
    "cpu_count": __import__("os").cpu_count(),
    "packages": package_versions("numpy", "pandas", "scikit-learn", "onnxruntime", "pillow"),
    "started_utc": STARTED_UTC,
    "elapsed_seconds": round(time.perf_counter() - STARTED, 1),
}
(OUTPUT / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
with zipfile.ZipFile("/kaggle/working/hw4_int8_eval.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(OUTPUT.rglob("*")):
        if path.is_file():
            z.write(path, path.relative_to(OUTPUT))
print(json.dumps(metadata, indent=2, ensure_ascii=False))""",
    ),
]


if __name__ == "__main__":
    build(CELLS, HERE / "07_evaluate_int8.ipynb")
