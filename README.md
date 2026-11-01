# doraware — Dora + Godot + MPC closed-loop autonomous driving framework

A planner-agnostic autonomous-driving stack on [Dora](https://github.com/dora-rs/dora)
with a Godot (Jolt physics) vehicle simulator and a custom LTV-MPC, integrated
with the [State Lattice valet parking planner](https://github.com/yukkysaito/state_lattice_based_valet_parking)
as the first use case. Every planner test pattern is executed in closed loop:
the physics vehicle, driven by the MPC, must reach the goal (or the system must
reject the request and stay still).

```text
scenario_manager → planner → trajectory_generator → controller (MPC) → sim_bridge ⇄ Godot (physics)
                                                 ↑                         │ vehicle_state
                                                 └─────────────────────────┘
evaluator (metrics, pass/fail) · recorder (MCAP)   — observers, off the control path
```

## Results (final run, see [docs/final_report.md](docs/final_report.md))

| Evaluation | Result |
|---|---|
| 107 fixed planner scenarios, closed loop | 107 / 107 pass |
| 100 random scenarios (seed 42), closed loop | 100 / 100 pass |
| 100 random scenarios (seed 142), closed loop | 100 / 100 pass |
| complete pytest suite (unit, Godot integration, 17 e2e system tests: rates, time step, horizon, delays, faults, restart, determinism, GUI = headless, replay) | 188 / 188 pass |
| goal error (186 goal-reaching runs) | median 7 mm / 0.19°, max 8.2 cm¹ / 1.76°; 0 collisions |

¹ L-pos0.20 sets a 0.20 m planner tolerance; tracking error vs. the planned end ≤ 5 cm in every run.

## Requirements

* Linux x86_64, Python 3.12 via [uv](https://docs.astral.sh/uv/), git
* Godot **4.7.2-stable** (official binary) — `setup.sh` links `$GODOT_BIN` or downloads it
* Pinned Python dependencies in `pyproject.toml` (dora-rs 1.1.0, osqp 1.1.3, numpy, pyarrow, mcap, …)

## Quick start

```bash
./scripts/setup.sh                       # or: GODOT_BIN=/path/to/Godot_v4.7.2-stable_linux.x86_64 ./scripts/setup.sh
./scripts/run_sim.sh --scenario B2       # GUI, real-time
./scripts/run_sim.sh --scenario B2 --headless
./scripts/test_all.sh                    # unit/integration + all 107 fixed + 100 random scenarios
./scripts/test_regression.sh             # regression set vs. results/regression_baseline.json
```

Useful options: `--set timing.controller_hz=20`, `--set actuator.steering_dead_time=0.1`,
`--set "simulator.screenshot_times=[5.0, 20.0]"` (GUI screenshots), `--no-record`, `--workers N`,
`--suite fixed|random|all --random 100 --seed 7`. In the GUI: keys 1/2/3 switch top / chase / free camera.

Run outputs go to `results/runs/<timestamp>/<scenario>/` (`result.json`, `recording.mcap`,
`dora.log`, `godot.log`, the exact `config.yaml` and `dataflow.yml`).

## Recording and replay

Every run writes `recording.mcap` (JSON messages, JSON-Schema channels; topic = Dora input id, schema =
message type — open it in Foxglove). Two replay modes are deliberately separate:

```bash
python -m doraware.evaluation.replay states   results/runs/<run>/<scenario>   # playback: offline metrics + plot, no physics
python -m doraware.evaluation.replay commands results/runs/<run>/<scenario>   # re-simulation: recorded commands -> fresh Godot physics
```

The re-simulation reproduces the recorded states bit-identically (deterministic lockstep simulator).

## Configuration

`configs/default.yaml` — timing (physics/controller/planner/state/visualization rates,
trajectory time step & horizon), vehicle dynamics, actuator delays, trajectory
generation limits, MPC weights/horizon, evaluation thresholds, fault injection.
Override from the command line: `--set timing.controller_hz=20 actuator.steering_dead_time=0.1`.

## Layout

| Path | Content |
|---|---|
| `src/doraware/interfaces` | common messages (Header, VehicleState, Trajectory, ControlCommand, …) + typed Arrow codec |
| `src/doraware/planning` | planner adapter (State Lattice → `GeometricPath`) |
| `src/doraware/trajectory` | path → time-based trajectory (speed/jerk/steer-rate limits, gear-change stops, revalidation) |
| `src/doraware/control` | LTV-MPC (OSQP), gear manager, trajectory follower |
| `src/doraware/simulation` | Godot process/protocol, frame conversion, step coordinator |
| `src/doraware/evaluation` | scenario conversion, metrics, judge, runner, reports, regression |
| `src/doraware/nodes` | thin Dora node adapters |
| `simulator/godot` | Godot project (vehicle physics, actuators, collisions, visualization) |
| `dataflows/closed_loop.yml` | Dora dataflow template |
| `docs/` | architecture, MPC math, test plan, development plan, final report |

## Documentation

* [docs/architecture.md](docs/architecture.md) — components, messages, frames, time, lockstep, protocol
* [docs/mpc.md](docs/mpc.md) — MPC model, linearisation, discretisation, cost, constraints
* [docs/test_plan.md](docs/test_plan.md) — test levels, scenario classes, acceptance criteria
* [docs/final_report.md](docs/final_report.md) — evaluation results
