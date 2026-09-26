from __future__ import annotations

import bisect
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .sudoku_data_v4 import MultiSourceSudokuCorpus


class CleanFrontierTaskBatcherV7:
    """Task-balanced sampler for clean-start CFC.

    The sampler first selects a *data source*, then an independent task group, and
    finally one row/augmentation from that group.  Source mass is explicit rather
    than being induced by the number of task groups.  Within each source it mixes:

    * uniform coverage,
    * inverse-visit coverage,
    * a clean-start task frontier around a target error,
    * a small hard-task tail.

    Difficulty is updated only from on-policy clean-start rollouts.  This prevents
    target-near or corrupted states from making a task look artificially easy.
    """

    def __init__(
        self,
        corpus: MultiSourceSudokuCorpus,
        collator,
        batch_size: int,
        seed: int = 42,
        primary_source: str = "primary",
        primary_prob_start: float = 0.20,
        primary_prob_end: float = 0.40,
        source_ramp_steps: int = 40000,
        uniform_strength: float = 0.30,
        coverage_strength: float = 0.35,
        frontier_strength: float = 0.30,
        hard_strength: float = 0.05,
        frontier_quantile: float = 0.50,
        frontier_temperature: float = 0.12,
        frontier_min_temperature: float = 0.06,
        hard_power: float = 1.5,
        difficulty_ema: float = 0.97,
        probability_refresh_steps: int = 50,
    ):
        self.corpus = corpus
        self.collator = collator
        self.batch_size = int(batch_size)
        self.primary_source = str(primary_source)
        self.primary_prob_start = float(primary_prob_start)
        self.primary_prob_end = float(primary_prob_end)
        self.source_ramp_steps = max(int(source_ramp_steps), 1)
        self.uniform_strength = max(float(uniform_strength), 0.0)
        self.coverage_strength = max(float(coverage_strength), 0.0)
        self.frontier_strength = max(float(frontier_strength), 0.0)
        self.hard_strength = max(float(hard_strength), 0.0)
        self.frontier_quantile = min(max(float(frontier_quantile), 0.05), 0.95)
        self.frontier_temperature = max(float(frontier_temperature), 1e-4)
        self.frontier_min_temperature = max(float(frontier_min_temperature), 1e-4)
        self.hard_power = max(float(hard_power), 0.1)
        self.difficulty_ema = min(max(float(difficulty_ema), 0.0), 0.99999)
        self.refresh_steps = max(int(probability_refresh_steps), 1)
        self.last_refresh_step = -10**9
        self.rng = random.Random(int(seed))
        self.np_rng = np.random.default_rng(int(seed) + 731)

        self.groups: Dict[str, List[str]] = {}
        self.group_rows: Dict[str, Tuple[str, List[int]]] = {}
        self.group_error: Dict[str, float] = {}
        self.group_defect: Dict[str, float] = {}
        self.group_seen: Dict[str, int] = {}
        self.group_updates: Dict[str, int] = {}
        self.group_prior: Dict[str, float] = {}
        self._cumulative: Dict[str, List[float]] = {}
        self._last_group_probs: Dict[str, np.ndarray] = {}
        self._frontier_target: Dict[str, float] = {}
        self._frontier_scale: Dict[str, float] = {}

        for source, ds in self.corpus.by_source.items():
            gids = list(ds.group_ids)
            self.groups[source] = gids
            for gid in gids:
                rows = list(ds.group_to_indices[gid])
                self.group_rows[gid] = (source, rows)
                priors = [float(ds.rows[i].get("_difficulty_prior", 1.0)) for i in rows]
                self.group_prior[gid] = float(sum(priors) / max(len(priors), 1))
                self.group_error[gid] = 0.75
                self.group_defect[gid] = 0.0
                self.group_seen[gid] = 0
                self.group_updates[gid] = 0
        if not any(self.groups.values()):
            raise ValueError("No task groups available")
        self.refresh(0)

    @staticmethod
    def _normalise(x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x
        x = np.asarray(x, dtype=np.float64)
        x = np.where(np.isfinite(x), np.maximum(x, 0.0), 0.0)
        total = float(x.sum())
        if total <= 0.0:
            return np.full_like(x, 1.0 / float(len(x)))
        return x / total

    def source_probabilities(self, step: int) -> Dict[str, float]:
        names = [s for s, gids in self.groups.items() if gids]
        if len(names) == 1:
            return {names[0]: 1.0}
        frac = min(1.0, max(0.0, float(step) / float(self.source_ramp_steps)))
        p_primary = self.primary_prob_start + frac * (self.primary_prob_end - self.primary_prob_start)
        p_primary = min(max(p_primary, 0.0), 1.0)
        if self.primary_source not in names:
            return {s: 1.0 / len(names) for s in names}
        others = [s for s in names if s != self.primary_source]
        probs = {self.primary_source: p_primary}
        for s in others:
            probs[s] = (1.0 - p_primary) / max(len(others), 1)
        z = sum(probs.values())
        return {k: v / max(z, 1e-12) for k, v in probs.items()}

    def _compute_frontier(self, source: str) -> Tuple[float, float]:
        gids = self.groups[source]
        observed = np.asarray(
            [self.group_error[g] for g in gids if self.group_updates[g] > 0],
            dtype=np.float64,
        )
        if observed.size < 8:
            return 0.65, max(self.frontier_temperature, self.frontier_min_temperature)
        target = float(np.quantile(observed, self.frontier_quantile))
        mad = float(np.median(np.abs(observed - np.median(observed))))
        scale = max(self.frontier_min_temperature, self.frontier_temperature, 1.4826 * mad)
        return float(np.clip(target, 0.0, 1.0)), float(scale)

    def _source_group_probabilities(self, source: str) -> np.ndarray:
        gids = self.groups[source]
        n = len(gids)
        if n == 0:
            return np.zeros((0,), dtype=np.float64)
        seen = np.asarray([self.group_seen[g] for g in gids], dtype=np.float64)
        updates = np.asarray([self.group_updates[g] for g in gids], dtype=np.float64)
        error = np.asarray([self.group_error[g] for g in gids], dtype=np.float64).clip(0.0, 1.0)
        defect = np.asarray([self.group_defect[g] for g in gids], dtype=np.float64)
        prior = np.asarray([self.group_prior[g] for g in gids], dtype=np.float64)
        prior = np.clip((prior - 1.0) / 3.0, 0.0, 1.0)

        uniform = np.ones((n,), dtype=np.float64)
        coverage = 1.0 / np.sqrt(1.0 + seen)
        target, scale = self._compute_frontier(source)
        self._frontier_target[source] = target
        self._frontier_scale[source] = scale
        frontier = np.exp(-0.5 * ((error - target) / scale) ** 2)
        # New groups should receive neutral frontier mass until observed.
        frontier = np.where(updates > 0, frontier, 1.0)
        defect_bonus = 1.0 / (1.0 + np.exp(-np.clip(defect, -8.0, 8.0)))
        hard = np.clip(error + 0.15 * defect_bonus + 0.10 * prior, 0.0, 1.5) ** self.hard_power

        total_strength = self.uniform_strength + self.coverage_strength + self.frontier_strength + self.hard_strength
        if total_strength <= 0.0:
            return self._normalise(uniform)
        probs = (
            self.uniform_strength * self._normalise(uniform)
            + self.coverage_strength * self._normalise(coverage)
            + self.frontier_strength * self._normalise(frontier)
            + self.hard_strength * self._normalise(hard)
        ) / total_strength
        return self._normalise(probs)

    def refresh(self, step: int) -> None:
        for source in self.groups:
            probs = self._source_group_probabilities(source)
            self._last_group_probs[source] = probs
            self._cumulative[source] = np.cumsum(probs).tolist() if len(probs) else []
        self.last_refresh_step = int(step)

    def _sample_source(self, step: int) -> str:
        probs = self.source_probabilities(step)
        r = self.rng.random()
        acc = 0.0
        last = next(iter(probs))
        for source, p in probs.items():
            last = source
            acc += float(p)
            if r <= acc:
                return source
        return last

    def _sample_group(self, source: str) -> str:
        gids = self.groups[source]
        if not gids:
            raise RuntimeError(f"No task groups for source={source}")
        cumulative = self._cumulative[source]
        idx = bisect.bisect_left(cumulative, self.rng.random())
        return gids[min(idx, len(gids) - 1)]

    def next_batch(self, step: int) -> Dict[str, Any]:
        if int(step) - self.last_refresh_step >= self.refresh_steps:
            self.refresh(step)
        examples: List[Dict[str, Any]] = []
        used_groups = set()
        for _ in range(self.batch_size):
            source = self._sample_source(step)
            gid = self._sample_group(source)
            for _retry in range(16):
                if gid not in used_groups or len(self.groups[source]) <= self.batch_size:
                    break
                gid = self._sample_group(source)
            used_groups.add(gid)
            src, rows = self.group_rows[gid]
            row_idx = rows[self.rng.randrange(len(rows))]
            examples.append(self.corpus.get(src, row_idx))
            self.group_seen[gid] += 1
        return self.collator(examples)

    def update(
        self,
        group_ids: Sequence[str],
        scores: Sequence[float],
        defects: Optional[Sequence[float]] = None,
    ) -> None:
        decay = self.difficulty_ema
        if defects is None:
            defects = [0.0] * len(group_ids)
        for gid, score, defect in zip(group_ids, scores, defects):
            gid = str(gid)
            if gid not in self.group_error:
                continue
            s = min(max(float(score), 0.0), 1.0)
            d = min(max(float(defect), -8.0), 8.0)
            if self.group_updates[gid] == 0:
                self.group_error[gid] = s
                self.group_defect[gid] = d
            else:
                self.group_error[gid] = decay * self.group_error[gid] + (1.0 - decay) * s
                self.group_defect[gid] = decay * self.group_defect[gid] + (1.0 - decay) * d
            self.group_updates[gid] += 1

    def state_dict(self) -> Dict[str, Any]:
        return {
            "group_error": dict(self.group_error),
            "group_defect": dict(self.group_defect),
            "group_seen": dict(self.group_seen),
            "group_updates": dict(self.group_updates),
            "last_refresh_step": int(self.last_refresh_step),
            "python_rng_state": self.rng.getstate(),
            "numpy_rng_state": self.np_rng.bit_generator.state,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        for key, target, caster in (
            ("group_error", self.group_error, float),
            ("group_defect", self.group_defect, float),
            ("group_seen", self.group_seen, int),
            ("group_updates", self.group_updates, int),
        ):
            for gid, value in dict(state.get(key, {})).items():
                if gid in target:
                    target[gid] = caster(value)
        if "python_rng_state" in state:
            self.rng.setstate(state["python_rng_state"])
        if "numpy_rng_state" in state:
            self.np_rng.bit_generator.state = state["numpy_rng_state"]
        self.last_refresh_step = int(state.get("last_refresh_step", -10**9))
        self.refresh(max(self.last_refresh_step, 0))

    def diagnostics(self, step: int) -> Dict[str, float]:
        errors = np.asarray(list(self.group_error.values()), dtype=np.float64)
        defects = np.asarray(list(self.group_defect.values()), dtype=np.float64)
        seen = np.asarray(list(self.group_seen.values()), dtype=np.float64)
        updates = np.asarray(list(self.group_updates.values()), dtype=np.float64)
        out: Dict[str, float] = {
            "task_groups_total": float(len(errors)),
            "task_error_mean": float(errors.mean()) if len(errors) else 0.0,
            "task_error_p90": float(np.quantile(errors, 0.90)) if len(errors) else 0.0,
            "task_defect_mean": float(defects.mean()) if len(defects) else 0.0,
            "task_seen_mean": float(seen.mean()) if len(seen) else 0.0,
            "task_seen_p90": float(np.quantile(seen, 0.90)) if len(seen) else 0.0,
            "task_observed_fraction": float((updates > 0).mean()) if len(updates) else 0.0,

        }
        probs = self.source_probabilities(step)
        for source, p in probs.items():
            gids = self.groups[source]
            out[f"task_source_prob_{source}"] = float(p)
            out[f"task_source_groups_{source}"] = float(len(gids))
            if gids:
                out[f"task_source_error_{source}"] = float(np.mean([self.group_error[g] for g in gids]))
                out[f"task_source_seen_mean_{source}"] = float(np.mean([self.group_seen[g] for g in gids]))
                out[f"task_source_frontier_{source}"] = float(self._frontier_target.get(source, 0.65))
                out[f"task_source_frontier_scale_{source}"] = float(self._frontier_scale.get(source, self.frontier_temperature))
        return out
