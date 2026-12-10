"""Fixed-feature implementation of SLA-UCB (Algorithm 1)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite, log, sqrt
from threading import Lock
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Descriptor:
    """Nonnegative reward weights and thresholds in the observed outcome units."""

    weights: Mapping[str, float]
    floors: Mapping[str, float] = field(default_factory=dict)
    ceilings: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Selection:
    """One routing decision and the bounds used to make it."""

    action: str | None
    status: Literal["certified", "abstain", "safe_baseline", "min_violation"]
    certified: tuple[str, ...]
    bounds: Mapping[str, Mapping[str, tuple[float, float]]]


def _finite_number(value: float, name: str) -> float:
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _nonnegative_number(value: float, name: str) -> float:
    number = _finite_number(value, name)
    if number < 0:
        raise ValueError(f"{name} must be nonnegative")
    return number


def _finite_vector(values: ArrayLike, name: str, size: int | None = None) -> NDArray[np.float64]:
    vector = np.asarray(values)
    if vector.ndim != 1 or (size is not None and vector.size != size):
        shape = "a one-dimensional vector" if size is None else f"a vector of length {size}"
        raise ValueError(f"{name} must be {shape}")
    if np.iscomplexobj(vector):
        raise ValueError(f"{name} must contain only real numbers")
    vector = vector.astype(np.float64, copy=False)
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite numbers")
    return vector


def fixed_features(query: ArrayLike, model: ArrayLike, *, scale: float) -> NDArray[np.float64]:
    """Build [1, q, m, q ⊗ m] / scale from fixed, preprocessed descriptors."""
    query = _finite_vector(query, "query")
    model = _finite_vector(model, "model")
    scale = _finite_number(scale, "scale")
    if scale <= 0:
        raise ValueError("scale must be positive")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        features = np.concatenate(([1.0], query, model, np.outer(query, model).ravel())) / scale
    if np.linalg.norm(features) > 1.0 + 1e-12:
        raise ValueError("feature norm exceeds one. Choose a fixed scale for the full feature domain.")
    return features


@dataclass(frozen=True)
class LinearBanditConfidence:
    """Parameters for the time-varying confidence multiplier in Eq. (22)."""

    delta: float
    noise_scale: float
    parameter_bound: float

    def __post_init__(self) -> None:
        delta = _finite_number(self.delta, "delta")
        if not 0 < delta < 1:
            raise ValueError("delta must be strictly between zero and one")
        object.__setattr__(self, "delta", delta)
        object.__setattr__(self, "noise_scale", _nonnegative_number(self.noise_scale, "noise_scale"))
        object.__setattr__(self, "parameter_bound", _nonnegative_number(self.parameter_bound, "parameter_bound"))

    def _multiplier(self, cholesky: NDArray[np.float64], ridge: float, n_objectives: int) -> float:
        log_volume_growth = float(np.log(cholesky.diagonal()).sum()) - len(cholesky) * log(ridge) / 2
        log_ratio = log(n_objectives) - log(self.delta) + max(log_volume_growth, 0.0)
        return self.noise_scale * sqrt(2 * log_ratio) + sqrt(ridge) * self.parameter_bound


class SLAUCB:
    """Shared ridge design with one conditional-mean estimator per objective.

    Pass one complete outcome vector for each selected action or warm-start
    observation. Selection evaluates a descriptor against the current state.
    """

    def __init__(
        self,
        n_features: int,
        objectives: Sequence[str],
        *,
        minimize: Collection[str] = (),
        ridge: float = 1.0,
        beta: float | Mapping[str, float] | LinearBanditConfidence = 0.75,
    ) -> None:
        if isinstance(n_features, bool) or not isinstance(n_features, (int, np.integer)) or n_features <= 0:
            raise ValueError("n_features must be a positive integer")
        if isinstance(objectives, str) or isinstance(minimize, str):
            raise ValueError("objectives and minimize must be collections of names")
        names = tuple(objectives)
        if not names or any(not isinstance(name, str) or not name for name in names):
            raise ValueError("objectives must contain nonempty names")
        self._index = {name: index for index, name in enumerate(names)}
        if len(self._index) != len(names):
            raise ValueError("objective names must be unique")
        self._minimize = frozenset(minimize)
        if self._minimize - self._index.keys():
            raise ValueError("minimize contains an unknown objective")
        self._ridge = _finite_number(ridge, "ridge")
        if self._ridge <= 0:
            raise ValueError("ridge must be positive")

        self._n_features = n_features
        self._names = names
        self._raw_bad = np.array([name in self._minimize for name in names])
        self._beta: float | NDArray[np.float64] | LinearBanditConfidence = self._make_beta(beta)
        self._state = (self._ridge * np.eye(n_features), np.zeros((n_features, len(names))))
        self._update_lock = Lock()

    def _make_beta(self, beta: float | Mapping[str, float] | LinearBanditConfidence):
        if isinstance(beta, LinearBanditConfidence):
            return beta
        if isinstance(beta, Mapping):
            if beta.keys() != self._index.keys():
                raise ValueError("beta must specify every configured objective exactly once")
            return np.array([_nonnegative_number(beta[name], f"beta[{name}]") for name in self._names])
        return _nonnegative_number(beta, "beta")

    def update(self, features: ArrayLike, outcomes: Mapping[str, float]) -> None:
        """Update every estimator with the observed outcome of one action."""
        phi = _finite_vector(features, "features", self._n_features)
        if outcomes.keys() != self._index.keys():
            raise ValueError("outcomes must specify every configured objective exactly once")
        vector = np.array([_finite_number(outcomes[name], f"outcomes[{name}]") for name in self._names])

        with self._update_lock, np.errstate(over="raise", invalid="raise"):
            design, response = self._state
            self._state = (design + np.outer(phi, phi), response + np.outer(phi, vector))

    def select(
        self,
        candidates: Mapping[str, ArrayLike],
        descriptor: Descriptor,
        *,
        known_safe_action: str | None = None,
        fallback: Literal["abstain", "min_violation"] = "abstain",
    ) -> Selection:
        """Maximize optimistic reward among models certified for this request."""
        if fallback not in ("abstain", "min_violation"):
            raise ValueError("fallback must be 'abstain' or 'min_violation'")
        if known_safe_action is not None and known_safe_action not in candidates:
            raise ValueError("known_safe_action must be an eligible candidate")
        weights, floors, ceilings = self._descriptor_values(descriptor)
        if not candidates:
            return Selection(None, "abstain", (), {})

        actions = tuple(candidates)
        if any(not isinstance(action, str) or not action for action in actions):
            raise ValueError("candidate IDs must be nonempty strings")
        features = np.stack([
            _finite_vector(candidates[action], f"features[{action}]", self._n_features) for action in actions
        ])

        lower, upper = self._intervals(features)
        with np.errstate(over="raise", invalid="raise"):
            # For a raw quantity c to be minimized, UCB(-c) = -LCB(c).
            scores = np.where(self._raw_bad, -lower, upper) @ weights
        if not np.all(np.isfinite(scores)):
            raise FloatingPointError("optimistic reward is not finite")

        certified_indices = [
            index for index in range(len(actions))
            if all(lower[index, j] >= threshold for j, threshold in floors.items())
            and all(upper[index, j] <= threshold for j, threshold in ceilings.items())
        ]
        certified = tuple(actions[index] for index in certified_indices)
        bounds = {
            action: {name: (float(lower[i, j]), float(upper[i, j])) for j, name in enumerate(self._names)}
            for i, action in enumerate(actions)
        }

        if certified_indices:
            best = max(certified_indices, key=lambda index: scores[index])
            return Selection(actions[best], "certified", certified, bounds)
        if known_safe_action is not None:
            return Selection(known_safe_action, "safe_baseline", (), bounds)
        if fallback == "min_violation":
            with np.errstate(over="raise", invalid="raise"):
                gaps = np.zeros(len(actions))
                for j, threshold in floors.items():
                    gaps += np.maximum(0.0, threshold - lower[:, j])
                for j, threshold in ceilings.items():
                    gaps += np.maximum(0.0, upper[:, j] - threshold)
            best = min(range(len(actions)), key=lambda index: (gaps[index], -scores[index]))
            return Selection(actions[best], "min_violation", (), bounds)
        return Selection(None, "abstain", (), bounds)

    def _descriptor_values(
        self, descriptor: Descriptor,
    ) -> tuple[NDArray[np.float64], dict[int, float], dict[int, float]]:
        if descriptor.weights.keys() - self._index.keys():
            raise ValueError("weights contain an unknown objective")
        weights = np.array([
            _nonnegative_number(descriptor.weights.get(name, 0.0), f"weights[{name}]") for name in self._names
        ])
        if descriptor.floors.keys() - (self._index.keys() - self._minimize):
            raise ValueError("floors must name configured objectives that are maximized")
        if descriptor.ceilings.keys() - self._minimize:
            raise ValueError("ceilings must name configured objectives that are minimized")
        floors = {self._index[name]: _finite_number(value, f"floors[{name}]") for name, value in descriptor.floors.items()}
        ceilings = {self._index[name]: _finite_number(value, f"ceilings[{name}]") for name, value in descriptor.ceilings.items()}
        return weights, floors, ceilings

    def _intervals(self, features: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        design, response = self._state
        try:
            cholesky = np.linalg.cholesky(design)
        except np.linalg.LinAlgError as error:
            raise np.linalg.LinAlgError("Increase ridge or rescale features to condition the ridge design.") from error
        # With V = L Lᵀ, both μ and the uncertainty norm use the same solve.
        whitened = np.linalg.solve(cholesky, np.column_stack((response, features.T)))
        responses = whitened[:, :len(self._names)]
        candidates = whitened[:, len(self._names):]
        beta = self._beta
        if isinstance(beta, LinearBanditConfidence):
            beta = beta._multiplier(cholesky, self._ridge, len(self._names))
        with np.errstate(over="raise", invalid="raise"):
            means = candidates.T @ responses
            radii = np.linalg.norm(candidates, axis=0)[:, None] * beta
            lower, upper = means - radii, means + radii
        if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
            raise FloatingPointError("outcome bounds are not finite")
        return lower, upper
