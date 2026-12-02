"""Pure-Python Sudoku validation and solving (no OpenCV / TensorFlow needed).

Boards are 9x9 lists of ints (0 = empty). The solver is depth-first
backtracking with the MRV (minimum remaining values) heuristic: it always
fills the empty cell with the fewest legal candidates next.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

Board = List[List[int]]


@dataclass
class SolveStats:
    recursive_calls: int = 0
    backtracks: int = 0


def as_board(grid: Sequence[Sequence[int]]) -> Board:
    """Copy a 9x9 nested sequence (list, tuple, numpy array) into a list board, validating shape and values."""
    board = [[int(v) for v in row] for row in grid]
    if len(board) != 9 or any(len(r) != 9 for r in board):
        raise ValueError("board must be 9x9")
    if any(v < 0 or v > 9 for r in board for v in r):
        raise ValueError("cell values must be 0-9")
    return board


def find_conflicts(board: Sequence[Sequence[int]]) -> List[str]:
    """Return human-readable rule violations among the given (non-zero) digits."""
    b = as_board(board)
    units = [("row", i, [b[i][c] for c in range(9)]) for i in range(9)]
    units += [("column", i, [b[r][i] for r in range(9)]) for i in range(9)]
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            units.append(("box", (br, bc), [b[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3)]))
    problems = []
    for kind, idx, vals in units:
        given = [v for v in vals if v]
        if len(given) != len(set(given)):
            problems.append(f"duplicate digit in {kind} {idx}")
    return problems


def candidates(board: Board, row: int, col: int) -> List[int]:
    """Legal digits for an empty cell."""
    if board[row][col]:
        return []
    used = set(board[row]) | {board[r][col] for r in range(9)}
    br, bc = row - row % 3, col - col % 3
    used |= {board[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3)}
    return [n for n in range(1, 10) if n not in used]


def _mrv_cell(board: Board) -> Tuple[Optional[Tuple[int, int]], List[int]]:
    best, best_cands = None, []
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                cands = candidates(board, r, c)
                if best is None or len(cands) < len(best_cands):
                    best, best_cands = (r, c), cands
                    if not cands:
                        return best, best_cands
    return best, best_cands


def solve(grid: Sequence[Sequence[int]], stats: Optional[SolveStats] = None) -> Optional[Board]:
    """Return a solved copy of `grid`, or None if it is invalid or unsolvable.

    The input is never modified. A board whose givens already break the rules
    is rejected up front; otherwise a recognition error could yield a
    "solution" that does not match the real puzzle.
    """
    board = as_board(grid)
    if find_conflicts(board):
        return None
    stats = stats if stats is not None else SolveStats()

    def _rec() -> bool:
        stats.recursive_calls += 1
        cell, cands = _mrv_cell(board)
        if cell is None:
            return True
        r, c = cell
        for n in cands:
            board[r][c] = n
            if _rec():
                return True
            board[r][c] = 0
            stats.backtracks += 1
        return False

    return board if _rec() else None


def is_complete_solution(board: Sequence[Sequence[int]]) -> bool:
    """True if every row, column and box contains 1-9 exactly once."""
    b = as_board(board)
    full = set(range(1, 10))
    rows = all(set(r) == full for r in b)
    cols = all({b[r][c] for r in range(9)} == full for c in range(9))
    boxes = all({b[r][c] for r in range(br, br + 3) for c in range(bc, bc + 3)} == full
                for br in range(0, 9, 3) for bc in range(0, 9, 3))
    return rows and cols and boxes
