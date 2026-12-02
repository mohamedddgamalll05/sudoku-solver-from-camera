import copy
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from sudoku_cv import solver  # noqa: E402

PUZZLE = [
    [5, 3, 0, 0, 7, 0, 0, 0, 0], [6, 0, 0, 1, 9, 5, 0, 0, 0], [0, 9, 8, 0, 0, 0, 0, 6, 0],
    [8, 0, 0, 0, 6, 0, 0, 0, 3], [4, 0, 0, 8, 0, 3, 0, 0, 1], [7, 0, 0, 0, 2, 0, 0, 0, 6],
    [0, 6, 0, 0, 0, 0, 2, 8, 0], [0, 0, 0, 4, 1, 9, 0, 0, 5], [0, 0, 0, 0, 8, 0, 0, 7, 9],
]
SOLUTION = [
    [5, 3, 4, 6, 7, 8, 9, 1, 2], [6, 7, 2, 1, 9, 5, 3, 4, 8], [1, 9, 8, 3, 4, 2, 5, 6, 7],
    [8, 5, 9, 7, 6, 1, 4, 2, 3], [4, 2, 6, 8, 5, 3, 7, 9, 1], [7, 1, 3, 9, 2, 4, 8, 5, 6],
    [9, 6, 1, 5, 3, 7, 2, 8, 4], [2, 8, 7, 4, 1, 9, 6, 3, 5], [3, 4, 5, 2, 8, 6, 1, 7, 9],
]


def test_solves_known_puzzle_without_mutating_input():
    original = copy.deepcopy(PUZZLE)
    stats = solver.SolveStats()
    assert solver.solve(PUZZLE, stats) == SOLUTION
    assert PUZZLE == original
    assert stats.recursive_calls >= 51  # 51 empty cells


def test_solution_keeps_all_givens():
    out = solver.solve(PUZZLE)
    assert all(out[r][c] == PUZZLE[r][c] for r in range(9) for c in range(9) if PUZZLE[r][c])
    assert solver.is_complete_solution(out)


def test_already_solved_board_is_returned_unchanged():
    assert solver.solve(SOLUTION) == SOLUTION


def test_empty_board_gets_a_valid_solution():
    assert solver.is_complete_solution(solver.solve([[0] * 9 for _ in range(9)]))


def test_conflicting_givens_are_rejected():
    bad = copy.deepcopy(PUZZLE)
    bad[0][2] = 5  # second 5 in row 0, e.g. a misread digit
    assert solver.find_conflicts(bad)
    assert solver.solve(bad) is None


def test_valid_looking_but_unsolvable_board_returns_none():
    # No direct conflicts, but cell (0, 8) has no legal digit:
    # row 0 holds 1-8 and column 8 holds a 9.
    board = [[0] * 9 for _ in range(9)]
    board[0][:8] = [1, 2, 3, 4, 5, 6, 7, 8]
    board[1][8] = 9
    assert solver.find_conflicts(board) == []
    assert solver.solve(board) is None


@pytest.mark.parametrize("bad", [[[0] * 9] * 8, [[0] * 8] * 9, [[10] + [0] * 8] + [[0] * 9] * 8])
def test_shape_and_value_validation(bad):
    with pytest.raises(ValueError):
        solver.as_board(bad)


def test_candidates():
    board = solver.as_board(PUZZLE)
    assert solver.candidates(board, 0, 2) == [1, 2, 4]
    assert solver.candidates(board, 0, 0) == []
