# Progress

_Started 2026-11-01 ~23:58 JST (loop start 2026-11-01T14:58Z)._

## Done
- Environment: uv venv (.venv, Python 3.12), dora-rs / dora-rs-cli 1.1.0, numpy 2.5, osqp 1.1.3, pyarrow 26, mcap 1.6.
- Godot 4.7.2-stable (official binary, local copy linked at tools/godot).
- Planner submodule cloned (commit 0444fe3). Baseline: `pytest tests` 301 passed; `run_tests.py --regression` PASSED.
- Interfaces (`src/doraware/interfaces`): messages + typed Arrow codec; config loader; tick scheduler; sampling.
- Scenario conversion (`evaluation/scenarios.py`): grid → obstacle boxes (verified exact), classification.
- Evaluation: metrics (actual states, shapely clearance), judge (terminal conditions/pass-fail), report.
- Nodes: scenario_manager, planner, sim_bridge, evaluator, recorder; dataflow template; runner.

## In progress (parallel agents)
- Simulation agent: Godot project + GodotSimulator + frame tests.
- Control agent: LTV-MPC + gear manager + follower + docs/mpc.md.
- Planning agent: planner adapter + trajectory generator.

## Open issues
- Trajectory generator / controller Dora nodes pending agent APIs.

## Last successful test
- Planner baseline (pytest 301 passed, regression passed).

## Next priority
- Integrate agent outputs; first B2 closed-loop run.
