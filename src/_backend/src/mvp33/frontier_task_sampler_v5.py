from __future__ import annotations

import bisect
import math
import random
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .sudoku_data_v4 import MultiSourceSudokuCorpus, QTRMSudokuCollatorV4


class FrontierTaskBatcherV5:
    """Coverage-regularized task-frontier sampler over independent Sudoku tasks.

    V4 assigned 45% of draws to 707 primary task groups and 55% to 15,000
    independently generated groups.  Each primary group was consequently sampled
    roughly 17x as often as a synthetic group, while ``group_seen`` was recorded but
    never used in the sampling distribution.  V5 curates *task contexts* before it
    curates answer states:

      source -> independent task group -> one augmentation row.

    Source mass is tempered by the number of independent groups and their observed
    clean-rollout error.  Within a source, the sampler mixes uniform coverage,
    under-seen groups, groups near the exact-solve frontier, and a small hard tail.
    The uniform component prevents curriculum collapse.
    """

    def __init__(
        self,
        corpus: MultiSourceSudokuCorpus,
        collator: QTRMSudokuCollatorV4,
        batch_size: int,
        seed: int = 42,
        primary_source: str = "primary",
        source_group_temperature: float = 0.75,
        source_difficulty_temperature: float = 0.50,
        primary_source_floor: float = 0.20,
        source_probability_ramp_steps: int = 3000,
        source_probability_start_primary: float = 0.35,
        coverage_strength: float = 0.35,
        frontier_strength: float = 0.35,
        hard_strength: float = 0.20,
        uniform_strength: float = 0.10,
        frontier_target: float = 0.40,
        frontier_temperature: float = 0.15,
        difficulty_ema: float = 0.95,
        probability_refresh_steps: int = 50,
    ):
        self.corpus = corpus
        self.collator = collator
        self.batch_size = int(batch_size)
        self.rng = random.Random(int(seed))
        self.np_rng = np.random.default_rng(int(seed) + 104729)
        self.primary_source = str(primary_source)
        self.source_group_temperature = max(float(source_group_temperature), 0.0)
        self.source_difficulty_temperature = max(float(source_difficulty_temperature), 0.0)
        self.primary_source_floor = min(max(float(primary_source_floor), 0.0), 0.95)
        self.source_probability_ramp_steps = max(int(source_probability_ramp_steps), 1)
        self.source_probability_start_primary = min(max(float(source_probability_start_primary), 0.0), 0.95)
        strengths = np.asarray([
            max(float(uniform_strength), 0.0),
            max(float(coverage_strength), 0.0),
            max(float(frontier_strength), 0.0),
            max(float(hard_strength), 0.0),
        ], dtype=np.float64)
        if strengths.sum() <= 0:
            strengths[0] = 1.0
        strengths /= strengths.sum()
        self.uniform_strength, self.coverage_strength, self.frontier_strength, self.hard_strength = strengths.tolist()
        self.frontier_target = min(max(float(frontier_target), 0.0), 1.0)
        self.frontier_temperature = max(float(frontier_temperature), 1e-3)
        self.difficulty_ema = min(max(float(difficulty_ema), 0.0), 0.99999)
        self.refresh_steps = max(int(probability_refresh_steps), 1)
        self.last_refresh_step = -10**9

        self.groups: Dict[str, List[str]] = {}
        self.group_rows: Dict[str, Tuple[str, List[int]]] = {}
        self.group_error: Dict[str, float] = {}
        self.group_prior: Dict[str, float] = {}
        self.group_seen: Dict[str, int] = {}
        self.group_updates: Dict[str, int] = {}
        self._cumulative: Dict[str, List[float]] = {}
        self._last_group_probs: Dict[str, np.ndarray] = {}

        for source, ds in self.corpus.by_source.items():
            gids = list(ds.group_ids)
            self.groups[source] = gids
            for gid in gids:
                rows = list(ds.group_to_indices[gid])
                self.group_rows[gid] = (source, rows)
                priors = [float(ds.rows[i].get("_difficulty_prior", 1.0)) for i in rows]
                self.group_prior[gid] = float(sum(priors) / max(len(priors), 1))
                self.group_error[gid] = 0.50
                self.group_seen[gid] = 0
                self.group_updates[gid] = 0
        self.refresh(0)

    def _source_error(self, source: str) -> float:
        gids = self.groups.get(source, [])
        observed = [self.group_error[g] for g in gids if self.group_updates[g] > 0]
        if not observed:
            return 0.50
        return float(np.mean(observed))

    def _target_source_probability(self) -> Dict[str, float]:
        names = [s for s, gids in self.groups.items() if gids]
        if not names:
            raise RuntimeError("No task groups available")
        if len(names) == 1:
            return {names[0]: 1.0}
        masses = []
        for source in names:
            n = float(len(self.groups[source]))
            err = max(self._source_error(source), 1e-3)
            mass = n ** self.source_group_temperature
            mass *= err ** self.source_difficulty_temperature
            masses.append(mass)
        raw = np.asarray(masses, dtype=np.float64)
        raw = raw / raw.sum()
        probs = {s: float(v) for s, v in zip(names, raw)}
        if self.primary_source in probs:
            p0 = max(probs[self.primary_source], self.primary_source_floor)
            others = [s for s in names if s != self.primary_source]
            old_other = sum(probs[s] for s in others)
            probs[self.primary_source] = p0
            rem = 1.0 - p0
            if old_other <= 0:
                for s in others:
                    probs[s] = rem / max(len(others), 1)
            else:
                for s in others:
                    probs[s] = rem * probs[s] / old_other
        z = sum(probs.values())
        return {k: v / max(z, 1e-12) for k, v in probs.items()}

    def _source_probability(self, step: int) -> Dict[str, float]:
        target = self._target_source_probability()
        if self.primary_source not in target or len(target) <= 1:
            return target
        frac = min(1.0, max(0.0, float(step) / float(self.source_probability_ramp_steps)))
        p_target = target[self.primary_source]
        p_primary = self.source_probability_start_primary + frac * (p_target - self.source_probability_start_primary)
        p_primary = min(max(p_primary, self.primary_source_floor), 0.95)
        others = [s for s in target if s != self.primary_source]
        target_other = sum(target[s] for s in others)
        probs = {self.primary_source: p_primary}
        for s in others:
            probs[s] = (1.0 - p_primary) * target[s] / max(target_other, 1e-12)
        return probs

    @staticmethod
    def _normalise(x: np.ndarray) -> np.ndarray:
        s = float(x.sum())
        return np.full_like(x, 1.0 / len(x)) if s <= 0 else x / s

    def _source_group_probabilities(self, source: str) -> np.ndarray:
        gids = self.groups[source]
        n = len(gids)
        if n == 0:
            return np.zeros((0,), dtype=np.float64)
        seen = np.asarray([self.group_seen[g] for g in gids], dtype=np.float64)
        updates = np.asarray([self.group_updates[g] for g in gids], dtype=np.float64)
        err = np.asarray([self.group_error[g] for g in gids], dtype=np.float64).clip(0.0, 1.0)
        prior = np.asarray([self.group_prior[g] for g in gids], dtype=np.float64)
        prior = np.clip((prior - 1.0) / 2.0, 0.0, 1.0)

        uniform = np.ones((n,), dtype=np.float64)
        coverage = 1.0 / np.sqrt(1.0 + seen)
        frontier = np.exp(-0.5 * ((err - self.frontier_target) / self.frontier_temperature) ** 2)
        frontier = np.where(updates > 0, frontier, 1.0)
        hard = err + 0.15 * prior
        probs = (
            self.uniform_strength * self._normalise(uniform)
            + self.coverage_strength * self._normalise(coverage)
            + self.frontier_strength * self._normalise(frontier)
            + self.hard_strength * self._normalise(hard)
        )
        return probs / probs.sum()

    def refresh(self, step: int) -> None:
        for source in self.groups:
            probs = self._source_group_probabilities(source)
            self._last_group_probs[source] = probs
            self._cumulative[source] = np.cumsum(probs).tolist() if len(probs) else []
        self.last_refresh_step = int(step)

    def _sample_source(self, step: int) -> str:
        probs = self._source_probability(step)
        r, acc = self.rng.random(), 0.0
        last = next(iter(probs))
        for source, p in probs.items():
            last = source
            acc += p
            if r <= acc:
                return source
        return last

    def _sample_group(self, source: str) -> str:
        gids = self.groups[source]
        if not gids:
            raise RuntimeError(f"No groups for source={source}")
        idx = bisect.bisect_left(self._cumulative[source], self.rng.random())
        return gids[min(idx, len(gids) - 1)]

    def next_batch(self, step: int) -> Dict[str, Any]:
        if int(step) - self.last_refresh_step >= self.refresh_steps:
            self.refresh(step)
        examples: List[Dict[str, Any]] = []
        used_groups = set()
        for _ in range(self.batch_size):
            source = self._sample_source(step)
            gid = self._sample_group(source)
            for _retry in range(12):
                if gid not in used_groups or len(self.groups[source]) <= self.batch_size:
                    break
                gid = self._sample_group(source)
            used_groups.add(gid)
            src, rows = self.group_rows[gid]
            row_idx = rows[self.rng.randrange(len(rows))]
            examples.append(self.corpus.get(src, row_idx))
            self.group_seen[gid] += 1
        return self.collator(examples)

    def update(self, group_ids: Sequence[str], scores: Sequence[float]) -> None:
        decay = self.difficulty_ema
        for gid, score in zip(group_ids, scores):
            gid = str(gid)
            if gid not in self.group_error:
                continue
            s = min(max(float(score), 0.0), 1.0)
            self.group_error[gid] = decay * self.group_error[gid] + (1.0 - decay) * s
            self.group_updates[gid] += 1

    def state_dict(self) -> Dict[str, Any]:
        return {
            "group_error": dict(self.group_error),
            "group_prior": dict(self.group_prior),
            "group_seen": dict(self.group_seen),
            "group_updates": dict(self.group_updates),
            "last_refresh_step": int(self.last_refresh_step),
            "python_rng_state": self.rng.getstate(),
            "numpy_rng_state": self.np_rng.bit_generator.state,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        errors = state.get("group_error")
        if errors is None:
            errors = {
                k: min(max(float(v), 0.0), 1.0)
                for k, v in dict(state.get("group_difficulty", {})).items()
            }
        for gid, value in dict(errors or {}).items():
            if gid in self.group_error:
                self.group_error[gid] = min(max(float(value), 0.0), 1.0)
        for key, target in (("group_seen", self.group_seen), ("group_updates", self.group_updates)):
            for gid, value in dict(state.get(key, {})).items():
                if gid in target:
                    target[gid] = int(value)
        if "python_rng_state" in state:
            self.rng.setstate(state["python_rng_state"])
        if "numpy_rng_state" in state:
            self.np_rng.bit_generator.state = state["numpy_rng_state"]
        self.last_refresh_step = int(state.get("last_refresh_step", -10**9))
        self.refresh(max(self.last_refresh_step, 0))

    def diagnostics(self, step: int) -> Dict[str, float]:
        source_probs = self._source_probability(step)
        errors = np.asarray(list(self.group_error.values()), dtype=np.float64)
        seen = np.asarray(list(self.group_seen.values()), dtype=np.float64)
        updates = np.asarray(list(self.group_updates.values()), dtype=np.float64)
        out: Dict[str, float] = {
            "task_groups_total": float(len(errors)),
            "task_error_mean": float(errors.mean()) if len(errors) else 0.0,
            "task_error_p90": float(np.quantile(errors, 0.90)) if len(errors) else 0.0,
            "task_seen_mean": float(seen.mean()) if len(seen) else 0.0,
            "task_seen_p90": float(np.quantile(seen, 0.90)) if len(seen) else 0.0,
            "task_observed_fraction": float((updates > 0).mean()) if len(updates) else 0.0,
            "task_frontier_target": float(self.frontier_target),
        }
        for source, p in source_probs.items():
            gids = self.groups[source]
            out[f"task_source_prob_{source}"] = float(p)
            out[f"task_source_groups_{source}"] = float(len(gids))
            out[f"task_source_error_{source}"] = float(self._source_error(source))
            if gids:
                out[f"task_source_seen_mean_{source}"] = float(np.mean([self.group_seen[g] for g in gids]))
        return out
