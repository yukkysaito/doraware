"""Driving policies for the ``e2e`` trajectory planner: observation -> future positions.

A policy is created by a factory ``(params) -> Policy`` registered in ``POLICIES``
(built-in) or under the ``doraware.e2e_policies`` entry-point group (a separately
installed package, e.g. a learned planner with its own framework); ``params`` is
``planning.trajectory_planner.e2e`` (``model``: the trained model's file, and the
policy's own keys). Trainable policies also provide ``train(samples, params)``
returning a policy and ``save(path)`` (``doraware dataset train``).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Protocol, Set, Tuple

import numpy as np

from doraware.core.config import REPO_ROOT
from doraware.core.registry import Registry
from doraware.planning.trajectory_planning.plugins.e2e.observation import Observation


class Policy(Protocol):
    #: [s] spacing of the predicted positions (the first is ``step`` after the observation)
    step: float
    #: what it observes besides the ego state, the route and the goal: a subset of
    #: {"lidar", "camera", "objects", "traffic_lights"}; the planner subscribes to these
    needs: Set[str]

    def predict(self, obs: Observation) -> np.ndarray:
        """(n, 2) future positions of base_link in the ego frame of ``obs`` at
        ``step``, 2 ``step``, ... (n * step should cover ``timing.trajectory_horizon``;
        the trajectory holds the last position beyond them)."""


#: training data: (observation, future positions (n, 2) in its ego frame at ``step`` apart)
Samples = Iterable[Tuple[Observation, np.ndarray]]

POLICIES: Registry[Policy] = Registry("e2e policy", "doraware.e2e_policies")


def model_path(params: Dict[str, Any]) -> Path:
    """``params["model"]``; a relative path is relative to the repository (as config paths are)."""
    if not params.get("model"):
        raise ValueError("e2e: set planning.trajectory_planner.e2e.model (train one: doraware dataset train)")
    p = Path(params["model"]).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


@POLICIES.register("knn")
def _knn(params: Dict[str, Any]) -> Policy:
    from doraware.planning.trajectory_planning.plugins.e2e.knn import KnnPolicy
    return KnnPolicy.load(model_path(params))


def make_policy(params: Dict[str, Any]) -> Policy:
    return POLICIES.create(params["policy"], params)


def policy_class(name: str):
    """The class of a built-in trainable policy (``train`` / ``save``)."""
    if name == "knn":
        from doraware.planning.trajectory_planning.plugins.e2e.knn import KnnPolicy
        return KnnPolicy
    raise KeyError(f"no trainable built-in e2e policy {name!r} (built-in: knn)")
