"""FOCUS energies, candidate selection and full-state replay.

Selection uses detached rollout states. The task trainers recompute the LLM
representation and track gradients through local replay. Keeping the original
implementations avoids introducing a second, approximate version of the method.
"""
from .utils import setup_imports
setup_imports()

from mvp33.train_qtrm_sudoku_cfc_exact_v5 import (
    sudoku_energy_per_sample as sudoku_energy,
    contraction_defect as sudoku_defect,
)
from mvp33.train_qtrm_sudoku_full_cfc_v3 import (
    probe_clean_trajectory_v3 as collect_sudoku_states,
    select_frontier_candidate_v7 as select_sudoku_state,
    build_clean_start_frontier_v7 as prepare_sudoku_replay,
    contraction_regularizer as sudoku_defect_penalty,
)
from mvp36.maze_cfc_v5 import (
    cfc_energy_per_sample as maze_energy,
    contraction_defect as maze_defect,
)
from mvp36.train_qtrm_maze_full_cfc_v3 import (
    _trajectory_cfc_start as prepare_maze_replay,
)
from reset_replay_memory import prepare_replay_state

__all__ = ['sudoku_energy', 'sudoku_defect', 'collect_sudoku_states',
           'select_sudoku_state', 'prepare_sudoku_replay', 'sudoku_defect_penalty',
           'maze_energy', 'maze_defect', 'prepare_maze_replay', 'prepare_replay_state']
