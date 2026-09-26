"""Task-specific LLM-conditioned recurrent solvers.

The compatibility modules retain the original parameter names so existing
checkpoints can be loaded without remapping weights.
"""
from .utils import setup_imports
setup_imports()

from sudoku.model import SudokuConfig, SudokuSolver
from maze.model import MazeConfig, MazeSolver

__all__ = ['SudokuConfig', 'SudokuSolver', 'MazeConfig', 'MazeSolver']
