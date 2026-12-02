"""End-to-end: photo -> grid -> digits -> solution overlay.

Usage:
    python scripts/solve_image.py samples/phone_photo.jpg --model models/digit_cnn.keras \
        [--truth samples/phone_photo_truth.json] [--out docs/figures]
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sudoku_cv import recognition, solver, vision  # noqa: E402


def overlay_solution(warped_bgr, given, solved):
    out = warped_bgr.copy()
    step = out.shape[0] // 9
    for r in range(9):
        for c in range(9):
            if given[r][c] == 0:
                cv2.putText(out, str(solved[r][c]), (c * step + 15, r * step + 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 160, 40), 2, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="models/digit_cnn.keras")
    ap.add_argument("--truth", help="JSON 9x9 ground-truth board for scoring recognition")
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"cannot read image: {args.image}")
    warped, crops = vision.board_cells(img)
    model = recognition.load_model(args.model)
    board, conf = recognition.predict_board(model, crops)
    print("Recognised board (0 = empty/uncertain):")
    print(np.array(board))

    report = {"image": os.path.basename(args.image), "recognised": board}
    if args.truth:
        truth = json.load(open(args.truth))
        cells_ok = sum(board[r][c] == truth[r][c] for r in range(9) for c in range(9))
        givens = [(r, c) for r in range(9) for c in range(9) if truth[r][c]]
        givens_ok = sum(board[r][c] == truth[r][c] for r, c in givens)
        report.update(cells_correct=cells_ok, cells_total=81, givens_correct=givens_ok, givens_total=len(givens))
        print(f"Cells correct: {cells_ok}/81; given digits read correctly: {givens_ok}/{len(givens)}")

    conflicts = solver.find_conflicts(board)
    stats = solver.SolveStats()
    t0 = time.perf_counter()
    solved = solver.solve(board, stats)
    report.update(conflicts=conflicts, solved=solved is not None, recursive_calls=stats.recursive_calls,
                  backtracks=stats.backtracks, solve_ms=round((time.perf_counter() - t0) * 1000, 2))
    os.makedirs(args.out, exist_ok=True)
    cv2.imwrite(os.path.join(args.out, "warped_grid.png"), warped)
    if solved:
        print("Solution:")
        print(np.array(solved))
        cv2.imwrite(os.path.join(args.out, "solution_overlay.png"), overlay_solution(warped, board, solved))
    else:
        print("Not solvable as recognised:", conflicts or "no solution exists")
    os.makedirs("results", exist_ok=True)
    with open("results/sample_run.json", "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
