"""Графики нагрузочного тестирования ДЗ №4 (design doc, раздел 4.5).

Пример::

    python scripts/plot_hw4.py --inference reports/hw4/inference.json \\
        --locust bench/results/raw/locust_stats_history.csv --out reports/hw4
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
LIMIT = "#ec4647"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 150,
    }
)


def label(model: str) -> str:
    """yolo11s_hardneg_640_fp16.onnx → «11s 640 fp16»."""
    name = model.removesuffix(".onnx").replace("yolo", "").replace("_hardneg", "")
    name = name.replace("_v2", " v2")
    parts = name.split("_")
    return " ".join(parts + (["fp32"] if len(parts) == 2 else []))


def grouped_barh(ax, labels, groups, names, limit, limit_text, unit):
    height = 0.8 / len(groups)
    for i, (values, name) in enumerate(zip(groups, names, strict=False)):
        positions = [y + (i - (len(groups) - 1) / 2) * height for y in range(len(labels))]
        bars = ax.barh(positions, values, height=height - 0.04, color=SERIES[i], label=name)
        for bar, value in zip(bars, values, strict=False):
            ax.text(
                bar.get_width() + limit * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}" if unit == "с" else f"{value:.0f}",
                va="center",
                fontsize=8,
                color=TEXT,
            )
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(limit, color=LIMIT, linewidth=1.5, linestyle="--")
    ax.text(
        limit,
        0.995,
        f" {limit_text}",
        color=LIMIT,
        fontsize=9,
        va="top",
        ha="left",
        transform=ax.get_xaxis_transform(),
    )
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")


def plot_inference(report: dict, out: Path) -> None:
    rows = report["inference"]
    models = list(dict.fromkeys(row["model"] for row in rows))
    throttles = sorted({row["cpu_throttle"] for row in rows})
    by_key = {(row["model"], row["cpu_throttle"]): row for row in rows}
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(models) + 1.5))
    grouped_barh(
        ax,
        [label(m) for m in models],
        [[by_key[(m, t)]["total"]["p95"] for m in models] for t in throttles],
        [
            "ноутбук (CPU ×1)" if t == 1 else f"CPU замедлен ×{t} ≈ бюджетный телефон"
            for t in throttles
        ],
        2000,
        "SLA p95 ≤ 2 с",
        "мс",
    )
    ax.set_xlabel("p95 времени проверки фото в браузере, мс")
    ax.set_title("Проверка фото на устройстве: onnxruntime-web, WASM")
    fig.tight_layout()
    fig.savefig(out / "inference_p95.png")
    plt.close(fig)


def plot_first_load(rows: list[dict], out: Path) -> list[dict]:
    """Медиана холодного запуска по модели и сети; повторный запуск — в сводке."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        n = row["network"]
        groups[(row["model"], f"{n['down_mbit']:g} Мбит/с, RTT {n['rtt_ms']} мс")].append(row)
    models = list(dict.fromkeys(model for model, _ in groups))
    networks = list(dict.fromkeys(network for _, network in groups))

    summary = []
    for (model, network), items in groups.items():
        summary.append(
            {
                "model": model,
                "network": network,
                "runs": len(items),
                "transferred_mb": median([r["transferred_bytes"] for r in items]) / 1e6,
                "cold_s": median([r["cold_ms"] for r in items]) / 1000,
                "warm_s": median([r["warm_ms"] for r in items]) / 1000,
            }
        )
    by_key = {(row["model"], row["network"]): row for row in summary}
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(models) * len(networks) / 2 + 1.8))
    grouped_barh(
        ax,
        [f"{label(m)} · {by_key[(m, networks[0])]['transferred_mb']:.1f} МБ" for m in models],
        [[by_key[(m, n)]["cold_s"] for m in models] for n in networks],
        networks,
        10,
        "SLA ≤ 10 с",
        "с",
    )
    ax.set_xlabel("от перехода по ссылке до карточки задания, с (медиана)")
    ax.set_title("Первый запуск игры без кэша: nginx + gzip")
    fig.tight_layout()
    fig.savefig(out / "first_load.png")
    plt.close(fig)
    return summary


def plot_locust(path: Path, out: Path, sla_ms: float, steps_env: str, name: str) -> list[dict]:
    """Графики по истории locust и сводка по ступеням нагрузки."""
    with path.open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["Name"] == "Aggregated"]
    start = int(rows[0]["Timestamp"])
    t = [int(row["Timestamp"]) - start for row in rows]
    users = [int(row["User Count"]) for row in rows]
    rps = [float(row["Requests/s"]) for row in rows]
    fails = [float(row["Failures/s"]) for row in rows]

    def num(value: str) -> float:
        return float(value) if value not in ("", "N/A") else float("nan")

    p50 = [num(row["50%"]) for row in rows]
    p95 = [num(row["95%"]) for row in rows]
    p99 = [num(row["99%"]) for row in rows]

    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    axes[0].plot(t, users, color=SERIES[0], linewidth=2)
    axes[0].set_ylabel("пользователи")
    axes[0].set_title("Нагрузка ступенями: число виртуальных пользователей")
    axes[1].plot(t, rps, color=SERIES[0], linewidth=2, label="успешные")
    axes[1].plot(t, fails, color=LIMIT, linewidth=2, label="ошибки")
    axes[1].set_ylabel("запросов/с")
    axes[1].set_title("Пропускная способность")
    axes[1].legend(loc="upper left")
    for values, series, color in zip((p50, p95, p99), ("p50", "p95", "p99"), SERIES, strict=True):
        axes[2].plot(t, values, color=color, linewidth=2, label=series)
    axes[2].axhline(sla_ms, color=LIMIT, linewidth=1.5, linestyle="--")
    axes[2].text(0, sla_ms, f" SLA p95 ≤ {sla_ms:.0f} мс", color=LIMIT, va="bottom", fontsize=9)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("мс (лог. шкала)")
    axes[2].set_xlabel("время теста, с")
    axes[2].set_title("Время ответа API (скользящее окно locust)")
    axes[2].legend(loc="upper left", ncols=3)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png")
    plt.close(fig)

    # Сводка по ступеням: только точки, где число пользователей уже равно целевому
    # (промежуточные значения — разгон), без первых 15 с каждой ступени.
    targets = [int(x) for x in steps_env.split(",")]
    summary = []
    for count in targets:
        indexes = [i for i, value in enumerate(users) if value == count]
        if not indexes:
            continue
        settled = [i for i in indexes if t[i] - t[indexes[0]] >= 15] or indexes
        summary.append(
            {
                "users": count,
                "rps": median(rps[i] for i in settled),
                "failures_per_s": median(fails[i] for i in settled),
                "p50_ms": median(p50[i] for i in settled),
                "p95_ms": median(p95[i] for i in settled),
                "p99_ms": median(p99[i] for i in settled),
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inference", type=Path)
    parser.add_argument("--first-load", type=Path)
    parser.add_argument("--locust", type=Path)
    parser.add_argument("--sla-ms", type=float, default=300)
    parser.add_argument("--steps", default="50,100,200,400,600,800,1200")
    parser.add_argument("--name", default="loadtest_api")
    parser.add_argument("--out", type=Path, default=Path("reports/hw4"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.inference:
        plot_inference(json.loads(args.inference.read_text(encoding="utf-8")), args.out)
    if args.first_load:
        summary = plot_first_load(json.loads(args.first_load.read_text(encoding="utf-8")), args.out)
        (args.out / "first_load_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for row in summary:
            print(row)
    if args.locust:
        summary = plot_locust(args.locust, args.out, args.sla_ms, args.steps, args.name)
        (args.out / f"{args.name}_steps.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for row in summary:
            print(row)


if __name__ == "__main__":
    main()
