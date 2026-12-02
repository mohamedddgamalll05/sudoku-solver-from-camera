# Changelog

## 2026-12 — Portfolio release (AI-assisted refactor)
The changes below were made with AI assistance (Claude) and reviewed against the original notebook.
- Split the notebook into modules: `vision.py` (OpenCV stages), `recognition.py` (CNN) and `solver.py` (pure Python, no CV dependencies).
- **Bug fix:** the notebook warned when the recognised givens broke Sudoku rules but solved anyway. `solve()` now rejects such boards.
- The solver no longer mutates its input; it returns a solved copy plus statistics.
- Added `scripts/train_digit_model.py` (seeded; saves `.keras`, loaded with `safe_mode=True`) and `scripts/solve_image.py` (end-to-end, optional ground-truth scoring).
- Added a sample photo (cropped from the original webcam capture to remove the room background) and its hand-labelled ground truth.
- Added 15 tests (solver, vision, recognition) and a CI workflow using light dependencies.
- Retrained the digit CNN with the original architecture: MNIST test accuracy 99.20% (the notebook recorded 99.16%).

## 2025 — Original course mini-project (own work)
- `notebooks/Sudoku_Solver_From_Camera.ipynb`: the preprocessing pipeline, contour grid detection, perspective warp, cell extraction, MNIST CNN, MRV backtracking solver, confidence map, webcam capture and debug report.
