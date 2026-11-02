# doraware

**doraware is an open, modular autonomous-driving platform built on [Dora](https://github.com/dora-rs/dora).**

Its components (planning, control, and later localization and perception) are independent Dora
nodes. They talk only through typed message interfaces, and their algorithms are plugins you can swap.
A deterministic physics simulator and an evaluator are part of the platform, so every change can be
verified in closed loop on a simulated vehicle, reproducibly.

```text
                         ┌──────────────── doraware ────────────────┐
  sensors / simulator ─► │ localization* ─► perception* ─► planning │
                         │                                   │      │
                         │                    trajectory ◄───┘      │
                         │                        │                 │
  vehicle / simulator ◄─ │ control (MPC) ◄────────┘                 │
                         └──────────────────────────────────────────┘
  evaluation (metrics, pass/fail) · recording (MCAP) · replay — observers, off the control path
                                                                   * planned
```

## Why doraware

* **Dora-native.** Components are Dora nodes connected by a dataflow YAML: zero-copy Arrow messages,
  per-node processes, and Python, Rust or C++ nodes in the same system.
* **Interfaces first.** The typed messages in `doraware.interfaces` are the only contract between
  components. You can replace any component without touching the others.
* **Pluggable algorithms.** For example, planners are plugins selected by configuration. A planner can
  be classical (search, sampling) or learning-based.
* **Verification built in.** Lockstep simulation with Godot (Jolt physics) is bit-identical with or without
  the GUI. Metrics and verdicts are computed from the simulated vehicle, never from the plan. Every run is
  recorded and can be replayed.

## Status

| Area | Available now | Planned |
|---|---|---|
| Planning | State Lattice planner plugin (parking), path → time-based trajectory generation, turn indicator / hazard light decision | Diffusion Planner and other trajectory-output planners, lane driving |
| Control | LTV-MPC (OSQP): acceleration and front-wheel steering, gear manager, delay compensation, safe fallback | |
| Localization / Perception | — (the simulator provides ground truth) | localization, perception, sensor simulation |
| Simulation | Godot 4.7 planar vehicle: tire model, actuator delays and limits, gears, turn indicators and hazard lights, collisions, deterministic lockstep | richer scenes, sensors |
| Evaluation | closed-loop scenario suites, regression baseline, MCAP recording, replay | |

With the parking planner, all 107 fixed and 100 random scenarios pass in closed loop. The median goal
error is 7 mm / 0.19° and there are no collisions. See [docs/evaluation.md](docs/evaluation.md).

## Quick start

Requirements: Linux x86_64, git, Python 3.12 via [uv](https://docs.astral.sh/uv/), and
Godot **4.7.2-stable** (the official binary).

```bash
git clone --recursive <this repository> && cd doraware
GODOT_BIN=/path/to/Godot_v4.7.2-stable_linux.x86_64 ./scripts/setup.sh   # or: ./scripts/setup.sh --download-godot
source .venv/bin/activate

doraware run --scenario B2 --gui --set timing.realtime_factor=1.0   # watch one parking scenario (keys 1/2/3: cameras)
doraware run --scenario B2                                         # headless, as fast as possible
doraware run --suite all --random 100 --workers 8                  # every scenario
doraware regression                                                # compare with tests/regression/baseline.json
doraware replay states results/runs/<run>/<scenario>               # offline metrics + plot from a recording
```

Each run writes `result.json`, `recording.mcap` (which you can open in Foxglove), the logs, and the exact
`config.yaml` / `dataflow.yml` to `results/runs/<timestamp>/<scenario>/`. Every parameter is in
[`configs/default.yaml`](configs/default.yaml), and you can override it with `--set key.path=value`.

## Repository layout

```text
src/doraware/
  interfaces/      typed messages per domain + Arrow codec       ← the contract between components
  core/            config, clock, geometry, Dora node runtime
  planning/        planner node, plugin registry, plugins/, trajectory_generation/, signals/
  control/         controller node, trajectory follower, mpc/
  simulation/      sim bridge node, lockstep coordinator, godot/ backend
  evaluation/      evaluator node, metrics, judge, scenarios/, suite/ (runner, regression)
  recording/       MCAP recorder node, replay
  cli.py           the `doraware` command
dataflows/         Dora dataflows (which components run and how they connect)
configs/           parameters
simulator/godot/   Godot project (vehicle physics, actuators, visualization)
tests/             unit/<package>/, integration (Godot), e2e (closed loop), regression baseline
third_party/       State Lattice planner (git submodule)
```

A component's Dora entry point is always `src/doraware/<component>/node.py`. Everything else in the
package is plain Python that can be tested without Dora.

## Documentation

* [Architecture](docs/architecture.md): design principles, components, extension points (new planner,
  new component, new simulator backend), messages, time, lockstep, simulator protocol
* [MPC](docs/mpc.md): model, linearisation, cost, constraints, gear handling
* [Testing](docs/testing.md): test levels, scenario classes, acceptance criteria
* [Evaluation](docs/evaluation.md): reference results and known limitations
* [Contributing](CONTRIBUTING.md)

## License

[Apache License 2.0](LICENSE). The State Lattice planner submodule has its own license (Apache 2.0).
