"""Task-specific LLM-conditioned recurrent solvers.

The compatibility modules retain the original parameter names so existing
checkpoints can be loaded without remapping weights.
"""
from .utils import setup_imports
setup_imports()

from mvp33.qtrm_model_exact_v7 import (
    QTRMExactV7Config as SudokuConfig,
    QwenConditionedGridTRMExactV7 as SudokuSolver,
)
from mvp36.qtrm_maze_model_cfc_v5 import (
    MazeQTRMCFCV5Config as MazeConfig,
    QwenConditionedMazeTRMCFCV5 as MazeSolver,
)

__all__ = ['SudokuConfig', 'SudokuSolver', 'MazeConfig', 'MazeSolver']
