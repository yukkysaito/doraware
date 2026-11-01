# Development plan

| Phase | Content | Status |
|---|---|---|
| 1 Investigation & architecture | Dora 1.1 API (Node, timers, queue sizes, SHM behaviour), Godot 4.7 + Jolt, planner repo (scenarios, expectations, run_tests), OSQP; message interfaces; lockstep design | done (docs/architecture.md) |
| 2 Minimal vertical slice | Dora dataflow, planner node, time-based trajectory, MPC, Godot physics step, state feedback, goal judgement, metrics — B2 | done (B2 pass 2026-11-02 00:34) |
| 3 Controller & dynamics | actuator delays/lag/rate/jerk limits, forward/reverse, gear changes, accurate stopping, steering control margin | done; delay variants in e2e tests |
| 4 Full scenario execution | all 107 fixed + 100 random scenarios in closed loop; planner upstream tests | done |
| 5 Automated improvement | failure classification (evaluation/report.py), fixes, regression | done |
| 6 Final verification | fixed/random/multi-seed, headless, GUI, determinism, timing, faults, regression; final report | done (docs/final_report.md) |

Work split (Claude Code subagents): Simulation agent (Godot + bridge protocol), Control agent (MPC),
Planning agent (adapter + trajectory generator), Review agent (independent review); the orchestrator owns
interfaces, Dora nodes, evaluation, integration and commits.
