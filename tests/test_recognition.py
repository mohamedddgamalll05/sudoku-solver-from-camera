"""End-to-end recognition on the one committed photo (n = 1: a regression check, not an accuracy estimate).
Skipped automatically when TensorFlow or the trained model is unavailable (e.g. in light CI)."""
import json
import os
import sys

import pytest

pytest.importorskip("tensorflow")
cv2 = pytest.importorskip("cv2")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sudoku_cv import recognition, solver, vision  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODEL = os.path.join(ROOT, "models", "digit_cnn.keras")


@pytest.mark.skipif(not os.path.exists(MODEL), reason="run scripts/train_digit_model.py first")
def test_sample_photo_is_read_and_solved():
    truth = json.load(open(os.path.join(ROOT, "samples", "phone_photo_truth.json")))
    _w, crops = vision.board_cells(cv2.imread(os.path.join(ROOT, "samples", "phone_photo.jpg")))
    board, _conf = recognition.predict_board(recognition.load_model(MODEL), crops)
    assert board == truth
    assert solver.is_complete_solution(solver.solve(board))
