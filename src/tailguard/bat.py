"""Pareto binary bat optimizer for joint feature-mask and log-parameter search."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np

from .objectives import dominates, normalized_utilities, upper_tail_risk


@dataclass
class Candidate:
    mask: np.ndarray
    theta: np.ndarray
    risk: float

    @property
    def sparsity(self) -> float:
        return float(self.mask.mean())

    @property
    def objectives(self) -> tuple[float, float]:
        return (self.risk, self.sparsity)


@dataclass
class ParetoArchive:
    points: list[Candidate] = field(default_factory=list)

    def add(self, candidate: Candidate) -> bool:
        obj = candidate.objectives
        if any(all(abs(a - b) <= 1e-12 for a, b in zip(obj, old.objectives))
               or dominates(old.objectives, obj) for old in self.points):
            return False
        self.points = [old for old in self.points if not dominates(obj, old.objectives)]
        self.points.append(candidate)
        return True

    def utility_scores(self) -> np.ndarray:
        if not self.points:
            raise ValueError("Empty Pareto archive")
        return normalized_utilities(np.asarray([p.objectives for p in self.points]))

    def compromise(self) -> Candidate:
        scores = self.utility_scores()
        # Stable tie resolution; lower tail risk preferred.
        index = min(range(len(self.points)),
                    key=lambda i: (scores[i], self.points[i].risk,
                                   self.points[i].sparsity, i))
        return self.points[index]


@dataclass
class BatConfig:
    population: int = 12
    iterations: int = 16
    alpha: float = .75
    risk_estimator: str = "exact"
    objective: str = "tail"  # or "mean" (controlled ablation)
    restart: bool = False

    def __post_init__(self):
        if self.population < 2 or self.iterations < 1:
            raise ValueError("Population >=2 and iterations >=1 are required")
        if self.objective not in {"tail", "mean"}:
            raise ValueError("objective must be tail or mean")


class BinaryBatOptimizer:
    """Mixed binary-continuous BA with external nondominated archive.

    evaluator(mask, theta) returns the six held-out inner fold losses. The
    evaluator MUST train preprocessing on each inner training partition only.
    """

    def __init__(self, n_features: int, evaluator: Callable[[np.ndarray, np.ndarray], list[float]],
                 seed: int, config: BatConfig | None = None):
        self.d = n_features
        self.evaluator = evaluator
        self.config = config or BatConfig()
        self.rng = np.random.default_rng(seed)
        self.cache: dict[tuple[object, ...], float] = {}
        self.archive = ParetoArchive()
        self.trace: list[dict] = []
        if n_features < 1:
            raise ValueError("At least one feature required")

    def _repair(self, mask: np.ndarray) -> np.ndarray:
        m = np.asarray(mask, dtype=bool).copy()
        if not m.any():
            m[int(self.rng.integers(0, self.d))] = True
        return m

    def _evaluate(self, mask: np.ndarray, theta: np.ndarray) -> Candidate:
        mask = self._repair(mask)
        theta = np.clip(np.asarray(theta, dtype=float), 0, 1)
        key = (mask.tobytes(), *np.round(theta, 9).tolist())
        if key not in self.cache:
            losses = np.asarray(self.evaluator(mask, theta), dtype=float)
            risk = (float(losses.mean()) if self.config.objective == "mean"
                    else upper_tail_risk(losses, self.config.alpha, self.config.risk_estimator))
            self.cache[key] = risk
        return Candidate(mask, theta.copy(), self.cache[key])

    def _prefer(self, new: Candidate, previous: Candidate) -> bool:
        if dominates(new.objectives, previous.objectives):
            return True
        objectives = np.asarray([p.objectives for p in self.archive.points] +
                                [new.objectives, previous.objectives])
        score = normalized_utilities(objectives)
        return bool(score[-2] + 1e-12 < score[-1])

    def fit(self) -> Candidate:
        cfg, rng = self.config, self.rng
        current = []
        for _ in range(cfg.population):
            mask = self._repair(rng.uniform(size=self.d) < .5)
            point = self._evaluate(mask, rng.uniform(size=2))
            current.append(point)
            self.archive.add(point)
        vmask = np.zeros((cfg.population, self.d), dtype=float)
        vtheta = np.zeros((cfg.population, 2), dtype=float)
        stagnation = 0
        best_risk_seen = min(p.risk for p in self.archive.points)

        for iteration in range(1, cfg.iterations + 1):
            frac = (iteration - 1) / max(1, cfg.iterations - 1)
            inertia = .9 - .5 * frac
            pulse_rate = .1 + .8 * frac
            flip_probability = .14 - .12 * frac
            theta_sigma = .20 - .18 * frac  # shrinking local perturbation
            for i in range(cfg.population):
                leader = self.archive.compromise()
                freq = rng.uniform(0, 2)
                vmask[i] = inertia * vmask[i] + freq * (leader.mask.astype(int) - current[i].mask.astype(int))
                probabilities = (2 / np.pi) * np.abs(np.arctan(np.pi * vmask[i] / 2))
                switched = rng.uniform(size=self.d) < probabilities
                mask = np.logical_xor(current[i].mask, switched)
                vtheta[i] = inertia * vtheta[i] + freq * (leader.theta - current[i].theta)
                theta = np.clip(current[i].theta + vtheta[i], 0, 1)
                proposed = self._evaluate(mask, theta)
                self.archive.add(proposed)
                if self._prefer(proposed, current[i]):
                    current[i] = proposed

                if rng.uniform() < pulse_rate:
                    leader = self.archive.compromise()
                    local_mask = np.logical_xor(leader.mask, rng.uniform(size=self.d) < flip_probability)
                    local_theta = np.clip(leader.theta + rng.normal(0, theta_sigma, size=2), 0, 1)
                    local = self._evaluate(local_mask, local_theta)
                    self.archive.add(local)
                    if self._prefer(local, current[i]):
                        current[i] = local

            best_risk = min(p.risk for p in self.archive.points)
            if best_risk < best_risk_seen - 1e-10:
                best_risk_seen, stagnation = best_risk, 0
            else:
                stagnation += 1

            if cfg.restart and stagnation >= 4:
                scores = normalized_utilities(np.asarray([p.objectives for p in current] +
                                                        [q.objectives for q in self.archive.points]))[:len(current)]
                bad = np.argsort(scores)[-max(1, cfg.population // 4):]
                for i in bad:
                    new = self._evaluate(rng.uniform(size=self.d) < .5, rng.uniform(size=2))
                    current[int(i)] = new
                    self.archive.add(new)
                    vmask[int(i)] = 0
                    vtheta[int(i)] = 0
                stagnation = 0

            choice = self.archive.compromise()
            self.trace.append({
                "iteration": iteration, "selected_risk": choice.risk,
                "minimum_risk": best_risk, "selected_features": int(choice.mask.sum()),
                "archive_size": len(self.archive.points), "evaluations": len(self.cache),
            })
        return self.archive.compromise()
