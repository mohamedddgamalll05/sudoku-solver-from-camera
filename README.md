# Sudoku Solver from Camera Images

Reads a Sudoku puzzle from a photo, recognises the digits with a CNN and solves it. The project has two clearly separated parts:

- **Computer vision** (`vision.py`, `recognition.py`): find the grid, correct the perspective, cut out 81 cells, and classify each digit with a CNN.
- **Algorithm** (`solver.py`): pure-Python validation and backtracking search with the MRV heuristic. It has no OpenCV or TensorFlow dependency and is fully unit-tested.

<p align="center"><img src="docs/figures/solution_overlay.png" width="360" alt="Solved grid: green digits were filled in by the solver"></p>

*Real output for `samples/phone_photo.jpg`, a phone screen photographed with a laptop webcam. The given digits come from the photo; the green digits were filled in by the solver.*

## Pipeline

```mermaid
flowchart LR
    A[Photo / webcam frame] --> B[Grayscale · Gaussian blur<br/>adaptive threshold · close]
    B --> C[Largest 4-corner contour]
    C --> D[Perspective warp<br/>450 x 450]
    D --> E[81 cells → trim borders<br/>→ 28 x 28 digit crop]
    E --> F[CNN digit classifier<br/>trained on MNIST]
    F --> G{Rule check<br/>conflicting givens?}
    G -- ok --> H[Backtracking + MRV solver]
    G -- conflict --> X[Reject: report misread cells]
    H --> I[Overlay solution]
```

## Results (measured, not estimated)

| What | Result | Notes |
|---|---|---|
| Digit CNN on the MNIST test set | **99.20%** accuracy | 10,000 held-out handwritten digits; `results/digit_model_metrics.json` |
| Sample photo, cell by cell | **81/81** cells correct (30/30 givens) | **n = 1 image.** A regression check, not an accuracy estimate |
| Solver on the sample | Solved; 52 recursive calls, 0 backtracks | MRV picks forced cells first, so this puzzle needs no backtracking |

## Run it

```bash
pip install -r requirements.txt
python scripts/train_digit_model.py          # ~5 min on a GPU, ~18 min on a laptop CPU; or use the committed models/digit_cnn.keras
python scripts/solve_image.py samples/phone_photo.jpg --truth samples/phone_photo_truth.json
pytest -q                                    # solver + vision tests; the recognition test needs TensorFlow
```

The original exploratory notebook is in `notebooks/Sudoku_Solver_From_Camera.ipynb`. It includes the step-by-step visualisations and an opt-in webcam mode.

## Tests

- `tests/test_solver.py`: the known puzzle, already-solved and empty boards, conflicting givens rejected, a valid-looking but unsolvable board, input validation, candidates.
- `tests/test_vision.py`: grid detection on the sample photo, corner ordering, empty vs. filled cells matching the ground truth, and an error on a blank image.
- `tests/test_recognition.py`: end-to-end on the sample. Skipped when TensorFlow is not installed.

CI (`.github/workflows/tests.yml`) runs the solver and vision tests on every push, using light dependencies with no TensorFlow.

## Limitations

- **Domain shift:** the digit model is trained on *handwritten* MNIST digits but reads *printed* digits. It works on this clean phone-screen font, but other fonts, newspaper print or handwritten puzzles have not been tested.
- **One test image.** End-to-end accuracy across lighting, blur, glare, angle and partially visible grids has **not** been measured. A labelled set of about 50 photos would be the next step.
- Grid detection assumes the puzzle is the largest 4-corner contour in the frame. A larger rectangle, such as a book page, can win.
- Low-confidence predictions (below 0.70) are treated as empty cells. That can make a puzzle under-constrained, so it solves to a *different* valid grid.
- The solver rejects boards whose recognised givens break the rules, rather than "solving" a misread puzzle.

## Future improvements

- Train on printed-digit fonts (synthetic renders) as well as MNIST.
- Build a labelled photo set to measure end-to-end accuracy.
- Add a homography check to reject non-square detections.

## Credits and licensing

- **Code:** MIT. See `LICENSE`.
- **MNIST** (LeCun, Cortes & Burges) is downloaded at training time and not redistributed.
- **Sample puzzle:** a widely reproduced example Sudoku (public domain).
- This repository was refactored from the original course notebook with AI assistance (Claude), as disclosed in `CHANGELOG.md`.
