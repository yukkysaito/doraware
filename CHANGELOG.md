# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
* Turn indicators and hazard lights. New messages `VehicleSignalCommand` / `VehicleSignalStatus` and
  `TurnIndicator` (`interfaces/vehicle.py`). The new `signal_decider` node (`planning/signals/`) decides
  them from the trajectory, with the `vehicle_signals.policy` options `maneuver_hazard` (default: hazard
  lights for the whole parking manoeuvre) and `turn_indicators`. Both policies switch the hazard lights on
  when there is no plan to follow. The Godot vehicle latches the command, flashes the lamps
  (`actuator.flasher_frequency`), reports the lamp state and shows the lamps in the GUI. The signals are
  part of the lockstep, the recording, command re-simulation and the evaluation metrics (`signal_*`).

### Changed
* Restructured the package around platform components: `interfaces/` (split per domain), `core/`,
  `planning/` (with `plugins/` and `trajectory_generation/`), `control/` (with `mpc/`), `simulation/`
  (with `godot/`), `evaluation/` (with `scenarios/` and `suite/`) and `recording/`. Every component's
  Dora entry point is now `<component>/node.py`, and the `nodes/` package is gone.
* Added a `doraware` command (`run`, `regression`, `replay`) that replaces the `python -m` entry points.
* The planner is selected through `planning/registry.py` (`planner.type`).
* Unit tests mirror the package layout (`tests/unit/<component>/`).

## [0.1.0]

First public release.

* Dora 1.1 dataflow: scenario manager, planner, trajectory generator, controller, sim bridge,
  evaluator and MCAP recorder.
* State Lattice valet-parking planner integration (submodule), with an accuracy fallback.
* Time-based trajectory generation: speed, jerk and steering-rate limits, gear-change stops,
  stop-point snapping and exact footprint revalidation.
* LTV-MPC (OSQP) with acceleration and front-wheel steering outputs, gear manager, delay
  compensation and fallback/hold modes.
* Godot 4.7 (Jolt) planar vehicle simulator: tire model, Ackermann steering, actuator dead time,
  lag and rate limits, collisions, and deterministic lockstep with identical GUI and headless physics.
* Closed-loop evaluation of every planner scenario, a regression baseline, and state-playback and
  command re-simulation replay.
