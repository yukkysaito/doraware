# doraware

A planner-agnostic autonomous-driving stack built on [Dora](https://github.com/dora-rs/dora),
with a deterministic [Godot](https://godotengine.org/) (Jolt physics) vehicle simulator and a
custom linear time-varying MPC. The first integrated planner is the
[State Lattice valet-parking planner](https://github.com/yukkysaito/state_lattice_based_valet_parking).
Every planner test pattern runs in closed loop: the MPC drives the simulated vehicle to the goal,
or the system rejects the request and the vehicle does not move.

```text
scenario_manager → planner → trajectory_generator → controller (MPC) → sim_bridge ⇄ Godot (physics)
                                                 ↑                         │ vehicle_state
                                                 └─────────────────────────┘
evaluator (metrics, pass/fail) · recorder (MCAP)   — observers, off the control path
```

* **Planner-agnostic interfaces.** Planners output a geometric path; a trajectory generator turns it
  into a time-based trajectory (speed, jerk and steering-rate limits, stops at gear changes).
* **LTV-MPC** (OSQP) with acceleration and front-wheel steering outputs, gear manager, delay compensation
  and safe fallback modes.
* **Deterministic lockstep simulation.** A run gives the same result every time, with or without the GUI.
* **Built-in evaluation.** Metrics and pass/fail are computed from the simulated vehicle state.
  Every run is recorded to MCAP and can be replayed.

Current results: all 107 fixed and 100 random planner scenarios pass in closed loop. The median
goal error is 7 mm / 0.19° and there are no collisions. See [docs/evaluation.md](docs/evaluation.md).

## Requirements

* Linux x86_64, git, Python 3.12 via [uv](https://docs.astral.sh/uv/)
* Godot **4.7.2-stable** (official binary)

## Quick start

```bash
git clone --recursive <this repository> && cd doraware
GODOT_BIN=/path/to/Godot_v4.7.2-stable_linux.x86_64 ./scripts/setup.sh   # or: ./scripts/setup.sh --download-godot
./scripts/run_sim.sh --scenario B2               # GUI, real time (keys 1/2/3: top / chase / free camera)
./scripts/run_sim.sh --scenario B2 --headless    # as fast as possible
```

Runs are written to `results/runs/<timestamp>/<scenario>/`. Each run directory contains `result.json`,
`recording.mcap`, `dora.log` and `godot.log`, plus the exact `config.yaml` and `dataflow.yml` that were used.

## Configuration

All parameters are in [`configs/default.yaml`](configs/default.yaml): rates, trajectory time step and
horizon, vehicle dynamics, actuator delays, trajectory limits, MPC weights, evaluation thresholds and
fault injection. You can override any key from the command line:

```bash
./scripts/run_sim.sh --scenario B2 --headless --set timing.controller_hz=20 actuator.steering_dead_time=0.1
```

## Evaluation and replay

```bash
source .venv/bin/activate
python -m doraware.evaluation.runner --suite all --random 100 --workers 8   # all scenarios
./scripts/test_regression.sh                                                # regression vs. baseline
python -m doraware.evaluation.replay states   results/runs/<run>/<scenario> # offline metrics + plot
python -m doraware.evaluation.replay commands results/runs/<run>/<scenario> # re-simulate recorded commands
```

Recordings use JSON messages with JSON-Schema channels, so you can open them in Foxglove.

## Repository layout

| Path | Content |
|---|---|
| `src/doraware/interfaces` | message types (VehicleState, Trajectory, ControlCommand, …) and the typed Arrow codec |
| `src/doraware/planning` | planner adapters (State Lattice → `GeometricPath`) and planning policy |
| `src/doraware/trajectory` | path → time-based trajectory generation and revalidation |
| `src/doraware/control` | LTV-MPC, QP, vehicle model, gear manager, trajectory follower |
| `src/doraware/simulation` | Godot process and protocol, frame conversion, step coordinator |
| `src/doraware/evaluation` | scenario conversion, metrics, judge, runner, reports, regression, replay |
| `src/doraware/nodes` | thin Dora node adapters around the modules above |
| `simulator/godot` | Godot project (vehicle physics, actuators, collisions, visualization) |
| `dataflows/` | Dora dataflow template |
| `configs/` | default configuration |
| `scripts/` | setup, run and test entry points |
| `tests/` | unit, Godot integration, end-to-end tests and the regression baseline |
| `third_party/` | State Lattice planner (git submodule) |

## Documentation

* [Architecture](docs/architecture.md): components, messages, frames, time, lockstep, simulator protocol
* [MPC](docs/mpc.md): model, linearisation, discretisation, cost, constraints
* [Testing](docs/testing.md): test levels, scenario classes, acceptance criteria
* [Evaluation](docs/evaluation.md): reference results and known limitations
* [Contributing](CONTRIBUTING.md)

## License

[Apache License 2.0](LICENSE). The State Lattice planner submodule is distributed under its own license
(Apache 2.0).
