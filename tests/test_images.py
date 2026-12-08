import cv2
import numpy as np

from stem3d.io.images import read_display_image
from stem3d.resources import DEMO_IMAGES


def test_8bit_frames_use_opencv_greyscale():
    path = DEMO_IMAGES / "33.tif"
    np.testing.assert_array_equal(
        read_display_image(path), cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    )


def test_float_frames_are_stretched_to_8bit(tmp_path):
    values = np.linspace(-3.0, 260.0, 48 * 64, dtype=np.float32).reshape(48, 64)
    values[0, 0] = np.nan
    path = tmp_path / "frame.tif"
    assert cv2.imwrite(str(path), values)
    assert cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) is None
    image = read_display_image(path)
    assert image.dtype == np.uint8 and image.shape == values.shape
    assert image[0, 0] == 0 and image[0, 1] == 0 and image[-1, -1] == 255
    assert np.all(np.diff(image.ravel()[1:].astype(int)) >= 0)


def test_unreadable_file(tmp_path):
    assert read_display_image(tmp_path / "missing.tif") is None
