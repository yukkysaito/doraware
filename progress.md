# Progress

_Started 2026-11-01 23:58 JST. All timestamps from the host clock / git history._

## Completed
- Environment: Python 3.12 venv (uv), dora-rs 1.1.0, osqp 1.1.3, Godot 4.7.2-stable official (tools/godot).
- Interfaces (typed Arrow), Dora nodes (scenario manager, planner, trajectory generator, MPC controller,
  sim bridge, evaluator, recorder), lockstep coordination, Godot physics simulator (Jolt), MPC, trajectory
  generator, evaluation (metrics/judge/report/regression), replay (state playback, command re-simulation),
  planner restart handshake, scripts, docs (architecture, mpc, test plan, development plan, final report).
- Closed-loop results: full_v5 207/207 (107 fixed + 100 random seed 42); seed 7 100/100; seed 142 100/100.
- e2e system tests 16/16 (timing, rates incl. non-integer, delays, faults incl. planner crash/restart,
  determinism, GUI == headless, replay). Unit 148 + Godot integration 23.
- Upstream planner: pytest 301 passed; --regression PASSED; --all --random 100: tests 60/60, spec 151/154
  (D4/D5/N-094 too slow on this host).
- Closed-loop regression baseline + scripts/test_regression.sh PASSED.

## Final confirmation (final commit, see results/final.commit)
- Closed loop 207/207 (107 fixed + 100 random seed 42), metrics identical to full_v5.
- pytest (all tests incl. e2e) 188/188, no skips (results/final_pytest.log).

## In progress
- none (completion criteria verified; see docs/final_report.md)

## Open issues (documented in docs/final_report.md §6)
- Physical jerk spikes at standstill transitions (brake model without stop smoothing).
- Actual clearance can be up to 2.9 cm below the planned clearance (N-091: 2 mm below the 0.1 m margin).
- Python planner too slow for D4/D5/F-circles-E3 (wall-clock timeout instead of budget exhaustion).

## Last successful test
- Final run at the final commit: 207/207 closed loop, 188/188 pytest (2026-11-02).

## Next priority
- Optional improvements listed in next_steps.md.
