"""A timed operator script (plain Python).

``teleop.script`` in the config is a list of steps; each step starts at ``t``
[s, sim] and holds until the next one. A step sets any of ``steering``,
``accelerator``, ``brake`` (see ``OperatorInput``), ``gear`` and
``turn_indicator`` (enum names) and ``hazard_lights``; fields it does not set
keep their previous value::

    script:
      - {t: 0.0, gear: DRIVE}
      - {t: 1.0, accelerator: 0.5}
      - {t: 6.0, accelerator: 0.0, steering: 0.4, turn_indicator: LEFT}
      - {t: 9.0, steering: 0.0, brake: 0.6, turn_indicator: OFF}
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List

from doraware.interfaces import Gear, OperatorInput, TurnIndicator, to_sec

_FIELDS = {"steering", "accelerator", "brake", "gear", "turn_indicator", "hazard_lights"}


class OperatorScript:
    def __init__(self, steps: List[Dict[str, Any]]):
        if not steps:
            raise ValueError("operator script: no steps")
        self.steps = []
        state = OperatorInput(active=True, device="script")
        last_t = -1.0
        for i, step in enumerate(steps):
            step = dict(step)
            t = float(step.pop("t"))
            if t <= last_t:
                raise ValueError(f"operator script step {i}: t={t} is not after the previous step")
            unknown = set(step) - _FIELDS
            if unknown:
                raise ValueError(f"operator script step {i}: unknown fields {sorted(unknown)}")
            if "gear" in step:
                step["gear"] = Gear[str(step["gear"])]
            if "turn_indicator" in step:
                v = step["turn_indicator"]      # YAML 1.1 reads an unquoted OFF as false
                step["turn_indicator"] = TurnIndicator["OFF" if v is False else str(v)]
            for k in ("steering", "accelerator", "brake"):
                if k in step:
                    step[k] = float(step[k])
            state = dataclasses.replace(state, **step)
            self.steps.append((t, state))
            last_t = t

    def at(self, t_ns: int) -> OperatorInput:
        """The operator input at sim time ``t_ns`` (inactive before the first step)."""
        t = to_sec(t_ns)
        current = OperatorInput(active=False, device="script")
        for start, state in self.steps:
            if start > t + 1e-9:
                break
            current = state
        return dataclasses.replace(current)
