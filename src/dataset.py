"""Source-task data loading, collation and offline Sudoku generation."""
from .utils import setup_imports
setup_imports()

from sudoku.data import SudokuDataset, SudokuCollator
from maze.data import MazeDataset, MazeCollator
from generate_sudoku import canonical_eval_key

__all__ = ['SudokuDataset', 'SudokuCollator', 'MazeDataset', 'MazeCollator', 'canonical_eval_key']
