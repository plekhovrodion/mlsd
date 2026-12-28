import numpy as np
import pytest

from photoquest_eval.onnx_infer import PAD_VALUE, _resize_bilinear, letterbox, presence_from_output


def test_letterbox_wide_image_padded_top_and_bottom():
    image = np.full((50, 100, 3), 200, dtype=np.uint8)
    tensor = letterbox(image, 64)
    assert tensor.shape == (1, 3, 64, 64)
    assert tensor.dtype == np.float32
    # 100×50 → 64×32, поля по 16 строк сверху и снизу.
    assert np.allclose(tensor[0, :, :16], PAD_VALUE / 255)
    assert np.allclose(tensor[0, :, 48:], PAD_VALUE / 255)
    assert np.allclose(tensor[0, :, 16:48], 200 / 255)


def test_letterbox_keeps_rgb_order():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[..., 0] = 255
    tensor = letterbox(image, 32)
    assert np.allclose(tensor[0, 0], 1.0)
    assert np.allclose(tensor[0, 1:], 0.0)


def test_letterbox_rejects_grayscale():
    with pytest.raises(ValueError):
        letterbox(np.zeros((10, 10), dtype=np.uint8), 32)


def test_resize_bilinear_matches_half_pixel_centers():
    image = np.array([[0, 100], [200, 255]], dtype=np.uint8)[..., None].repeat(3, axis=2)
    resized = _resize_bilinear(image, 4, 4)[..., 0]
    # Как cv2.resize(..., INTER_LINEAR): края повторяют крайние пиксели.
    expected_row0 = [0, 25, 75, 100]
    assert np.allclose(resized[0], expected_row0)
    assert np.isclose(resized[3, 3], 255)
    assert np.isclose(
        resized[1, 1], 0.75 * 0.75 * 0 + 0.75 * 0.25 * 100 + 0.25 * 0.75 * 200 + 0.25 * 0.25 * 255
    )


def test_resize_bilinear_identity():
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    assert np.array_equal(_resize_bilinear(image, 5, 4), image.astype(np.float32))


def test_presence_counts_only_best_class_of_each_anchor():
    # 3 класса, 4 якоря. Якорь 0 голосует за класс 1 (0.6), хотя класс 0 у него 0.5.
    output = np.zeros((1, 4 + 3, 4), dtype=np.float32)
    output[0, 4:, 0] = [0.5, 0.6, 0.0]
    output[0, 4:, 1] = [0.3, 0.1, 0.0]
    output[0, 4:, 2] = [0.0, 0.0, 0.0005]  # ниже conf — не учитывается
    output[0, 4:, 3] = [0.2, 0.9, 0.0]
    scores = presence_from_output(output, conf=0.001)
    assert np.allclose(scores, [0.3, 0.9, 0.0])


def test_presence_rejects_wrong_shape():
    with pytest.raises(ValueError):
        presence_from_output(np.zeros((7, 10)))
