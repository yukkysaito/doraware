# Contributing

Thanks for your interest in doraware. Bug reports, scenario contributions, new planner
adapters and controller improvements are welcome.

## Development setup

```bash
git clone --recursive <repository> && cd doraware
GODOT_BIN=/path/to/Godot_v4.7.2-stable_linux.x86_64 ./scripts/setup.sh
source .venv/bin/activate
```

`setup.sh` creates `.venv` with the pinned dependencies (including the `dev` extra), links the
Godot binary to `tools/godot`, imports the Godot project and warms up the planner's caches.

If your shell exports a `PYTHONPATH` from another environment (for example ROS), unset it for this
project (`env -u PYTHONPATH ...`). The scripts in `scripts/` already do this.

## Checks before opening a pull request

```bash
ruff check .                                   # lint
python -m pytest tests -m "not e2e"            # unit + Godot integration (~1 min)
python -m pytest tests/e2e -m e2e              # closed-loop system tests (~4 min)
./scripts/test_regression.sh                   # closed-loop regression vs. tests/regression/baseline.json
```

For changes to the planner adapter, trajectory generation, control or simulation, also run the
full suite (`./scripts/test_all.sh`) and include its `summary.md` pass counts in the pull request.

CI runs lint and unit tests only. Godot and closed-loop tests must be run locally.

## Ground rules

* **Never hide a failure.** Do not loosen acceptance criteria, regression tolerances or collision
  checks to make a run pass. Do not write planned or ideal states back into the simulator.
  If a scenario fails, report it and its cause.
* **Physics is the source of truth.** Metrics and verdicts are computed from the simulated vehicle
  state.
* **Keep determinism.** Simulation time is owned by the sim bridge (lockstep). Do not use wall-clock
  time in control or physics paths, and do not use unseeded randomness.
* **Configuration over constants.** New parameters go into `configs/default.yaml` and are
  documented in the relevant `docs/` page.
* Update `docs/` and `CHANGELOG.md` together with behaviour changes. If reference numbers move,
  update `docs/evaluation.md`. If the regression baseline changes, explain why
  (see [docs/testing.md](docs/testing.md)).

## Code layout and conventions

* Algorithms live in plain Python modules under `src/doraware/<area>/` and are unit-testable without
  Dora or Godot. `src/doraware/nodes/` holds only thin Dora adapters.
* Messages are dataclasses in `src/doraware/interfaces/messages.py`. The Arrow codec is derived from
  the type annotations, so add fields there instead of hand-writing serialization.
* Units are SI, angles are radians, timestamps are integer nanoseconds of simulation time, and
  poses are in the map frame at the rear axle unless a name says otherwise.
* Python ≥ 3.11, 120-column lines, `ruff` as configured in `pyproject.toml`.

### Adding a planner

Implement an adapter that turns your planner's output into `GeometricPath` (see
`src/doraware/planning/state_lattice_adapter.py`). Register it in
`src/doraware/planning/registry.py`, then select it with `planner.type` in the config.
Everything downstream (trajectory generation, MPC, evaluation) is planner-agnostic.

## Commits and pull requests

* Keep commits small and focused, and write the message in the imperative mood ("Add …", "Fix …").
* Describe what changed, why, and how you verified it (which tests or suites ran, with their results).
