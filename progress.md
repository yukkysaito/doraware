# Progress

_Started 2026-11-01 23:58 JST._

## Done
- Environment: uv venv (Python 3.12), dora-rs 1.1.0, osqp 1.1.3, Godot 4.7.2-stable (tools/godot → local official binary).
- Planner submodule (0444fe3) baseline: pytest 301 passed; run_tests --regression PASSED.
- Interfaces + typed Arrow codec; config; rational tick scheduler; time-based sampling.
- Godot simulator (Jolt RigidBody, implicit tires, Ackermann, actuators w/ dead time/lag/limits/noise, gears/brakes,
  collisions, lockstep TCP, GUI viz/cameras) — 41 integration/unit tests (bit-identical determinism, GUI==headless).
- Planner adapter + trajectory generator (QP speed profile with accel/jerk/lat-acc/steer-rate limits, steering
  ramps, cusp dwell, revalidation) — 55 tests.
- LTV-MPC (OSQP, z=[x,y,yaw,v,δ,a], u=[δ̇,j]), gear manager, follower, delay compensation, fallback — 42 tests.
- Dora nodes, dataflow, runner, evaluator (metrics/judge), recorder (MCAP), scripts.
- FIRST CLOSED LOOP B2 PASS (2026-11-02 00:34): pos 6 mm, yaw 0.79°, min clearance 0.144 m.
- Batch of 12: 10 pass; fixed G4 (scenario starts in collision → judged as pre-existing) and H3
  (Dora 1.1 stops dataflows after ~120 s without traffic → 5 s heartbeat timer).

## In progress
- Full fixed-suite run (results/runs/fixed_v1).

## Known issues / observations
- Measured jerk at stop instants is large (physical stop transient); commanded jerk respects 3 m/s³.
- Dora 1.1 idle-stop (~120 s) must be kept in mind for long computations.

## Last successful test
- B2 closed loop pass; unit tests 140 passed.

## Next priority
- Analyze fixed-suite failures; random 100; e2e tests (timing, faults, determinism); GUI screenshot.
