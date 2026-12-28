"""Эталонные score ONNX-модели на локальных фото COCO val2017.

Пример::

    python scripts/reference_scores.py --model models/yolo11s_hardneg_640.onnx \\
        --thresholds reports/hw3/kaggle_eval_v3/thresholds_yolo11s_hardneg_640.json \\
        --images data/raw/model_eval --out bench/results/raw/reference_640.json \\
        --kaggle-key coco__yolo11s_hardneg__640

С ``--kaggle-key`` score сравниваются с сохранёнными в оценке ДЗ №3
(``scores.npz``, где фото COCO упорядочены по id) — это проверка того, что
эталон без Ultralytics повторяет её предобработку и постобработку.
С ``--compare`` сравниваются с другой моделью (например, сжатая против FP32),
плюс считаются recall и FAR на этих фото по разметке COCO.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from photoquest_eval.config import TARGETS, YOLO_SETTINGS
from photoquest_eval.data import load_coco
from photoquest_eval.onnx_infer import OnnxDetector, target_scores

ROOT = Path(__file__).resolve().parents[1]


def agreement(ours: np.ndarray, other: np.ndarray, high: np.ndarray) -> dict:
    diff = np.abs(ours - other)
    return {
        "max_abs_diff": float(diff.max()),
        "p99_abs_diff": float(np.quantile(diff, 0.99)),
        "mean_abs_diff": float(diff.mean()),
        "decision_agreement": float(((ours > high) == (other > high)).mean()),
    }


def recall_far(scores: np.ndarray, labels: np.ndarray, high: np.ndarray) -> dict:
    """Макро-средние recall и FAR по классам; labels — 1/0 на фото и класс."""
    predicted = scores > high
    recall = [predicted[labels[:, c] == 1, c].mean() for c in range(len(high))]
    far = [predicted[labels[:, c] == 0, c].mean() for c in range(len(high))]
    return {"recall": float(np.mean(recall)), "far": float(np.mean(far))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True)
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw/model_eval")
    parser.add_argument(
        "--annotations", type=Path, default=ROOT / "data/raw/annotations/instances_val2017.json"
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--kaggle-key")
    parser.add_argument(
        "--compare",
        type=Path,
        nargs="+",
        default=[],
        help="JSON других запусков этого скрипта или bench/parity.mjs --scores-out",
    )
    parser.add_argument(
        "--scores",
        type=Path,
        help="Не запускать модель, а взять score из JSON (например, из браузера)",
    )
    args = parser.parse_args()

    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    size = thresholds["image_size"]
    high = np.array([thresholds["rules"][name]["high"] for name in TARGETS])
    paths = sorted(args.images.glob("*.jpg"))

    if args.scores:
        saved = json.loads(args.scores.read_text(encoding="utf-8"))["scores"]
        paths = [path for path in paths if path.name in saved]
        scores = np.array([saved[path.name] for path in paths])
        elapsed = float("nan")
    else:
        detector = OnnxDetector(args.model, size, conf=YOLO_SETTINGS["conf"])
        started = time.perf_counter()
        scores = target_scores(detector, paths, TARGETS)
        elapsed = time.perf_counter() - started

    coco = load_coco(args.annotations, args.images, TARGETS)
    row = {image_id: i for i, image_id in enumerate(coco.image_ids)}
    rows = [row[str(int(path.stem))] for path in paths]
    labels = coco.labels[rows]

    summary = {
        "model": ("browser:" if args.scores else "") + args.model.name,
        "model_bytes": args.model.stat().st_size,
        "image_size": size,
        "images": len(paths),
        "cpu_ms_per_image": 1000 * elapsed / len(paths),
        **recall_far(scores, labels, high),
    }
    if args.kaggle_key:
        saved = np.load(ROOT / "reports/hw3/kaggle_eval_v3/scores.npz")[args.kaggle_key]
        summary["vs_kaggle"] = agreement(scores, saved[rows], high)
    for path_ in args.compare:
        other = json.loads(path_.read_text(encoding="utf-8"))
        other_scores = np.array([other["scores"][path.name] for path in paths])
        summary["vs_" + other["model"]] = agreement(scores, other_scores, high)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            **summary,
            "conf": YOLO_SETTINGS["conf"],
            "classes": list(TARGETS),
            "thresholds": thresholds["rules"],
            "scores": {path.name: scores[i].tolist() for i, path in enumerate(paths)},
        }
        args.out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
