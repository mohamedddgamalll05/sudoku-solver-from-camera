"""Deterministic checks of the OpenCV stages on the committed sample photo (no TensorFlow needed)."""
import json
import os
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sudoku_cv import vision  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
IMG = os.path.join(ROOT, "samples", "phone_photo.jpg")
TRUTH = json.load(open(os.path.join(ROOT, "samples", "phone_photo_truth.json")))


@pytest.fixture(scope="module")
def image():
    img = cv2.imread(IMG)
    assert img is not None
    return img


def test_grid_is_found_and_large(image):
    corners, area = vision.find_grid(vision.preprocess(image))
    assert corners is not None and len(corners) == 4
    assert area > 0.3 * image.shape[0] * image.shape[1]


def test_corner_ordering():
    pts = np.array([[[90, 10]], [[10, 10]], [[95, 90]], [[5, 95]]])
    tl, tr, bl, br = vision.order_corners(pts)
    assert tuple(tl) == (10, 10) and tuple(tr) == (90, 10)
    assert tuple(bl) == (5, 95) and tuple(br) == (95, 90)


def test_empty_vs_filled_cells_match_ground_truth(image):
    _warped, crops = vision.board_cells(image)
    detected = [[crops[r][c] is not None for c in range(9)] for r in range(9)]
    expected = [[TRUTH[r][c] != 0 for c in range(9)] for r in range(9)]
    assert detected == expected


def test_blank_image_raises():
    with pytest.raises(ValueError):
        vision.board_cells(np.full((300, 300, 3), 255, np.uint8))
