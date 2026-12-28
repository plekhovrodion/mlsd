"""Сжатие экспортированной YOLO для браузера: FP16 и INT8.

Пример::

    python scripts/quantize_onnx.py models/yolo11s_hardneg_640.onnx \\
        --calibration data/raw/openimages/images --calibration-size 200

Создаёт рядом файлы ``*_fp16.onnx``, ``*_int8dyn.onnx`` и ``*_int8.onnx``:

- FP16 — веса и вычисления в половинной точности, входы и выходы остаются FP32;
- INT8 dynamic — веса в INT8, активации квантуются на лету;
- INT8 static (QDQ) — веса и активации в INT8, масштабы активаций калибруются на фото.

Голова детектора после последних свёрток (склейка рамок и вероятностей классов,
декодирование DFL) не квантуется: в одном тензоре лежат координаты до 640 и
вероятности до 1, и общий масштаб INT8 обнулил бы вероятности.
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path

import numpy as np
import onnx

from photoquest_eval.onnx_infer import letterbox, read_rgb

HEAD_PATTERN = re.compile(r"^/model\.\d+/(?!cv[23]\.)")
"""Узлы последнего блока вне ветвей свёрток cv2 (рамки) и cv3 (классы)."""


def head_nodes(model: onnx.ModelProto) -> list[str]:
    last_block = max(
        int(match.group(1))
        for node in model.graph.node
        if (match := re.match(r"^/model\.(\d+)/", node.name))
    )
    prefix = f"/model.{last_block}/"
    return [
        node.name
        for node in model.graph.node
        if node.name.startswith(prefix) and HEAD_PATTERN.match(node.name)
    ]


def to_fp16(source: Path, target: Path) -> None:
    from onnxconverter_common import float16

    model = onnx.load(source)
    # Устаревшие типы промежуточных тензоров сбивают конвертер: он ставит Cast
    # с неверным типом. Без value_info типы выводятся заново при загрузке.
    del model.graph.value_info[:]
    # Resize в FP16 ломает типы после конвертации — оставляем его в FP32.
    converted = float16.convert_float_to_float16(
        model, keep_io_types=True, op_block_list=[*float16.DEFAULT_OP_BLOCK_LIST, "Resize"]
    )
    onnx.save(converted, target)


def to_int8_dynamic(source: Path, target: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        source,
        target,
        weight_type=QuantType.QUInt8,
        nodes_to_exclude=head_nodes(onnx.load(source)),
    )


class PhotoReader:
    """Отдаёт калибровочные фото в той же предобработке, что и при инференсе."""

    def __init__(self, paths: list[Path], image_size: int, input_name: str) -> None:
        self._items = iter(paths)
        self._size = image_size
        self._input = input_name

    def get_next(self) -> dict[str, np.ndarray] | None:
        path = next(self._items, None)
        if path is None:
            return None
        return {self._input: letterbox(read_rgb(path), self._size)}

    def rewind(self) -> None:  # нужен некоторым версиям onnxruntime
        raise NotImplementedError


def to_int8_static(source: Path, target: Path, photos: list[Path], image_size: int) -> None:
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quant_pre_process,
        quantize_static,
    )

    prepared = target.with_name(target.stem + "_prep.onnx")
    quant_pre_process(str(source), str(prepared), skip_symbolic_shape=True)
    model = onnx.load(prepared)
    quantize_static(
        prepared,
        target,
        PhotoReader(photos, image_size, model.graph.input[0].name),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        # MinMax: Percentile на 640×640 держит в памяти все активации и уходит в своп.
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=head_nodes(model),
    )
    prepared.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path)
    parser.add_argument("--calibration", type=Path, required=True, help="Папка с фото")
    parser.add_argument("--calibration-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["fp16", "int8dyn", "int8"],
        choices=["fp16", "int8dyn", "int8"],
    )
    args = parser.parse_args()

    image_size = int(onnx.load(args.model).graph.input[0].type.tensor_type.shape.dim[2].dim_value)
    photos = sorted(args.calibration.glob("*.jpg"))
    random.Random(args.seed).shuffle(photos)
    photos = photos[: args.calibration_size]

    stem = args.model.with_suffix("")
    variants = set(args.variants)
    if "fp16" in variants:
        to_fp16(args.model, Path(f"{stem}_fp16.onnx"))
    if "int8dyn" in variants:
        to_int8_dynamic(args.model, Path(f"{stem}_int8dyn.onnx"))
    if "int8" in variants:
        to_int8_static(args.model, Path(f"{stem}_int8.onnx"), photos, image_size)
    for path in sorted(args.model.parent.glob(f"{args.model.stem}*.onnx")):
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} МБ")


if __name__ == "__main__":
    main()
