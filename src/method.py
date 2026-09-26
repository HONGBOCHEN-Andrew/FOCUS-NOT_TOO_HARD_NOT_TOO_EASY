"""FOCUS energies, candidate selection and full-state replay.

Selection uses detached rollout states. The task trainers recompute the LLM
representation and track gradients through local replay. Keeping the original
implementations avoids introducing a second, approximate version of the method.
"""
from .utils import setup_imports
setup_imports()

from sudoku.training_utils import (
    sudoku_energy_per_sample as sudoku_energy,
    contraction_defect as sudoku_defect,
)
from sudoku.train import (
    probe_clean_trajectory as collect_sudoku_states,
    select_frontier_candidate as select_sudoku_state,
    build_clean_start_frontier as prepare_sudoku_replay,
    contraction_regularizer as sudoku_defect_penalty,
)
from maze.energy import (
    cfc_energy_per_sample as maze_energy,
    contraction_defect as maze_defect,
)
from maze.train import (
    _trajectory_cfc_start as prepare_maze_replay,
)
from reset_replay_memory import prepare_replay_state

__all__ = ['sudoku_energy', 'sudoku_defect', 'collect_sudoku_states',
           'select_sudoku_state', 'prepare_sudoku_replay', 'sudoku_defect_penalty',
           'maze_energy', 'maze_defect', 'prepare_maze_replay', 'prepare_replay_state']
