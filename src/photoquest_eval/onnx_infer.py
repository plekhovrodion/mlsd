"""Инференс экспортированной YOLO в ONNX без Ultralytics и torch.

Повторяет то, что делает ``predict_scores`` из ДЗ №3, по шагам:

1. ``letterbox`` — как ``ultralytics.data.augment.LetterBox(auto=False)``: масштаб с
   сохранением пропорций, билинейная интерполяция как в ``cv2.INTER_LINEAR``
   (без сглаживания при уменьшении), поля цвета 114 по центру, RGB, деление на 255.
2. ``presence_from_output`` — как ``non_max_suppression(multi_label=False)`` и
   ``best_boxes``: каждый якорь голосует только за свой лучший класс, якоря с
   уверенностью не выше ``conf`` отбрасываются, score класса — максимум голосов.
   Подавление рамок (NMS) на score не влияет: самая уверенная рамка класса его
   переживает. Ограничение ``max_det`` тоже не влияет: оно отбрасывает слабые рамки.

Тот же алгоритм реализован в браузере (``web/detector.js``); совпадение
проверяется тестом ``tests/test_onnx_infer.py`` и сверкой ``bench/parity``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

PAD_VALUE = 114


def _resize_bilinear(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Билинейное изменение размера с центрами пикселей как в cv2.INTER_LINEAR."""
    src_h, src_w = image.shape[:2]
    if (src_w, src_h) == (width, height):
        return image.astype(np.float32)

    def grid(dst: int, src: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        position = (np.arange(dst, dtype=np.float64) + 0.5) * (src / dst) - 0.5
        position = np.clip(position, 0, src - 1)
        low = np.floor(position).astype(np.int64)
        high = np.minimum(low + 1, src - 1)
        return low, high, (position - low).astype(np.float32)

    y0, y1, wy = grid(height, src_h)
    x0, x1, wx = grid(width, src_w)
    image = image.astype(np.float32)
    top = image[y0][:, x0] * (1 - wx)[None, :, None] + image[y0][:, x1] * wx[None, :, None]
    bottom = image[y1][:, x0] * (1 - wx)[None, :, None] + image[y1][:, x1] * wx[None, :, None]
    return top * (1 - wy)[:, None, None] + bottom * wy[:, None, None]


def letterbox(image: np.ndarray, size: int) -> np.ndarray:
    """RGB-изображение (H, W, 3) uint8 → тензор (1, 3, size, size) float32 в [0, 1]."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Ожидается RGB (H, W, 3), получено {image.shape}")
    height, width = image.shape[:2]
    ratio = min(size / height, size / width)
    new_w, new_h = int(round(width * ratio)), int(round(height * ratio))
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    resized = _resize_bilinear(image, new_w, new_h)
    # cv2 хранит результат в uint8 с округлением — повторяем, чтобы не копить расхождение.
    resized = np.clip(np.rint(resized), 0, 255)
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.float32)
    canvas[top : top + new_h, left : left + new_w] = resized
    return (canvas / 255.0).transpose(2, 0, 1)[None].astype(np.float32)


def presence_from_output(output: np.ndarray, conf: float = 0.001) -> np.ndarray:
    """Выход YOLO (1, 4 + классы, якоря) → score присутствия каждого класса."""
    output = np.asarray(output)
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] <= 4:
        raise ValueError(f"Ожидается выход (1, 4 + классы, якоря), получено {output.shape}")
    class_scores = output[0, 4:, :]
    best_class = class_scores.argmax(axis=0)
    best_score = class_scores.max(axis=0)
    keep = best_score > conf
    scores = np.zeros(class_scores.shape[0], dtype=np.float32)
    np.maximum.at(scores, best_class[keep], best_score[keep])
    return scores


class OnnxDetector:
    """Детектор на onnxruntime: фото → score присутствия классов модели."""

    def __init__(self, model_path: str | Path, image_size: int, conf: float = 0.001) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.image_size = image_size
        self.conf = conf

    def scores(self, image: np.ndarray) -> np.ndarray:
        output = self.session.run(None, {self.input_name: letterbox(image, self.image_size)})[0]
        return presence_from_output(output, self.conf)


def read_rgb(path: str | Path) -> np.ndarray:
    """Читает фото в RGB с учётом EXIF-поворота, как ``cv2.imread``."""
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def target_scores(
    detector: OnnxDetector, image_paths: Sequence[str | Path], targets: Sequence[str]
) -> np.ndarray:
    """Матрица score (фото × targets); порядок классов модели совпадает с targets."""
    return np.stack([detector.scores(read_rgb(path))[: len(targets)] for path in image_paths])
