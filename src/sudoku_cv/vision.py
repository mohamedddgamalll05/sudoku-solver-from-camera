"""OpenCV stages: preprocess -> find grid -> perspective warp -> 81 cells -> 28x28 digit crops."""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

WARP_SIZE = 450  # 9 cells x 50 px


def preprocess(image_bgr: np.ndarray) -> np.ndarray:
    """Grayscale, blur, adaptive threshold (inverted) and morphological close."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    return cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


def find_grid(binary: np.ndarray, min_area: float = 1000.0) -> Tuple[Optional[np.ndarray], float]:
    """Largest external contour that approximates to 4 corners. Returns (corners or None, area)."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, best_area = None, 0.0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        if len(approx) == 4 and area > best_area:
            best, best_area = approx, area
    return best, best_area


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order 4 points as top-left, top-right, bottom-left, bottom-right."""
    pts = points.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(d)], pts[np.argmax(s)]],
                    dtype=np.float32)


def warp(image: np.ndarray, corners: np.ndarray, size: int = WARP_SIZE) -> np.ndarray:
    """Perspective-correct the grid to a size x size square."""
    dst = np.float32([[0, 0], [size, 0], [0, size], [size, size]])
    m = cv2.getPerspectiveTransform(order_corners(corners), dst)
    return cv2.warpPerspective(image, m, (size, size))


def split_cells(warped_gray: np.ndarray) -> List[List[np.ndarray]]:
    """Split a square grayscale board into a 9x9 list of cell images."""
    step = warped_gray.shape[0] // 9
    return [[warped_gray[r * step:(r + 1) * step, c * step:(c + 1) * step] for c in range(9)]
            for r in range(9)]


def _center(digit: np.ndarray, canvas: int = 28, box: int = 20) -> np.ndarray:
    h, w = digit.shape
    scale = box / max(h, w)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    out = np.zeros((canvas, canvas), dtype=np.uint8)
    x0, y0 = (canvas - nw) // 2, (canvas - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(digit, (nw, nh))
    return out


def extract_digit(cell: np.ndarray, min_area: float = 35.0) -> Optional[np.ndarray]:
    """Return an MNIST-style 28x28 crop (white digit on black), or None for an empty cell.

    Borders are trimmed first so grid lines are not mistaken for digits.
    """
    h, w = cell.shape
    m = int(min(h, w) * 0.14)
    inner = cell[m:h - m, m:w - m]
    th = cv2.adaptiveThreshold(cv2.GaussianBlur(inner, (3, 3), 0), 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None
    x, y, bw, bh = cv2.boundingRect(largest)
    if bw > inner.shape[1] * 0.9 or bh > inner.shape[0] * 0.9:
        return None  # a grid line, not a digit
    return _center(th[y:y + bh, x:x + bw])


def board_cells(image_bgr: np.ndarray):
    """Run the vision stages. Returns (warped_bgr, 9x9 list of digit crops or None)."""
    corners, _area = find_grid(preprocess(image_bgr))
    if corners is None:
        raise ValueError("no Sudoku grid found: make sure the whole grid is visible and in focus")
    warped = warp(image_bgr, corners)
    cells = split_cells(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY))
    return warped, [[extract_digit(c) for c in row] for row in cells]
