# Final evaluation report

Closed-loop autonomous parking on Dora 1.1 + custom LTV-MPC + Godot 4.7.2 (Jolt) physics, using the
State Lattice valet-parking planner (submodule commit `0444fe3`). All numbers below come from executed runs;
raw per-run data (`result.json`, logs, configs) is under `results/runs/`, the aggregated summaries are
committed under `results/`.

## 1. Headline results

| Evaluation | Result | Evidence |
|---|---|---|
| All fixed planner scenarios, closed loop (107) | **107 / 107 pass** | `results/final_summary.{json,md}` (final commit) |
| 100 random scenarios, seed 42, closed loop | **100 / 100 pass** (94 goal reached, 6 accepted rejections) | same |
| 100 random scenarios, seed 142 (no overlap with 42), closed loop | **100 / 100 pass** (89 goal reached, 11 accepted rejections) | `results/random_seed142_summary.{json,md}` |
| 100 random scenarios, seed 7, closed loop | **100 / 100 pass** (90 goal reached, 10 accepted rejections)² | `results/random_seed7_summary.{json,md}` |
| Complete pytest suite at the final commit | **188 / 188 pass** (148 unit, 23 Godot integration, 17 end-to-end system tests) | `results/final_pytest.log` |
| Closed-loop regression vs. baseline | **PASSED** | `scripts/test_regression.sh` |
| Upstream planner unit tests | **301 pass** | `results/planner_baseline/pytest.txt` |
| Upstream planner `run_tests.py --regression` | **PASSED** | `results/planner_baseline/regression.txt` |
| Upstream planner `run_tests.py --all --random 100` | behaviour tests **60 / 60**; product spec 151 / 154 (see §5) | `results/planner_upstream_all.log` |

² Upstream generates random scene *i* from `seed + i`: seeds 7 and 42 share 65 scenes, which gave identical
results in both independent suite runs (cross-run reproducibility); seed 142 adds 100 non-overlapping scenes.

The final run (`results/runs/final`, commit in `results/final.commit`) reproduced `full_v5` metric-for-metric. Configuration:
`configs/default.yaml` (planner 10 Hz, trajectory 0.05 s × 5 s, controller 50 Hz, physics 100 Hz, lockstep).

## 2. Scenario classes (final run)

| Class | Runs | Pass | Outcomes |
|---|---|---|---|
| feasible (expected success) | 52 | 52 | 52 goal reached |
| infeasible (expected failure: C3, G1–G3) | 4 | 4 | 4 rejected, vehicle still |
| invalid input (G4, G5, G6, G7) | 4 | 4 | rejected with the expected status (start/goal in collision, invalid vehicle) |
| parameter / sweep (I, J, K, L, F-*, C4, D4, D5) | 47 | 47 | 40 goal reached, 7 rejected safely |
| randomized (seed 42) | 100 | 100 | 94 goal reached, 6 rejected (`no_path` within budget, allowed by the spec) |

## 3. Closed-loop quality (186 runs that reached the goal, measured on the simulated car)

| Metric | median | p95 | max | criterion |
|---|---|---|---|---|
| final position error vs. goal [m] | 0.007 | 0.028 | 0.082¹ | ≤ 0.10 |
| final yaw error vs. goal [deg] | 0.19 | 0.41 | 1.76 | ≤ 2.0 |
| final speed [m/s] | 0 | 0 | 0 | ≤ 0.02 |
| terminal tracking error vs. plan end [m] | 0.007 | 0.026 | 0.050 | ≤ 0.10 |
| terminal tracking yaw error [deg] | 0.19 | 0.39 | 0.76 | ≤ 2.0 |
| max lateral tracking error (rear axle) [m] | 0.008 | 0.011 | 0.015 | — |
| min actual clearance [m] | 0.155 | — | min 0.021² | > 0 |
| collisions (physics contacts + footprint overlap) | 0 | | 0³ | 0 |
| gear changes while moving | 0 | | 0 | 0 |
| controller frequency [Hz, sim] | 50 | | | ≥ 20 |
| MPC solver success rate | 1.00 | | | — |
| OSQP solve time p95 [ms] | 0.47 | | 0.69 | — |
| controller step p95 [ms, wall] | 1.9 | | 2.1 | ≤ 50 (20 Hz real-time) |
| commanded jerk [m/s³] | 3.0 | | 3.0 | ≤ 3.0 |
| commanded steering rate [rad/s] | 0.60 | | 0.60 | ≤ 0.6 |

¹ L-pos0.20: the scenario itself sets a 0.20 m planner goal tolerance (judged against it, see test_plan.md);
tracking error vs. the plan end stays ≤ 0.05 m in every run.
² K-margin0.00: planner configured with zero safety margin (planned clearance 0.034 m).
³ G4 starts in collision by design; the vehicle never moves (pre-existing overlap, reported, not caused).

**Safety margin vs. tracking error.** The planner guarantees a geometric margin of 0.1 m along the plan
(`min_clearance_planned`); the physical car's minimum clearance (`min_clearance_actual`) is on average
1.4 mm lower and at most 2.9 cm lower (p95 2.2 cm). The loss correlates weakly with the rear-axle lateral
error (r = 0.04): it is dominated by small heading errors amplified at the footprint corners (≈ 4 m lever arm).
One random scene (N-091) ended with 0.098 m actual clearance versus the planner's 0.10 m margin (planned
0.12 m): no collision, but a 2 mm margin violation, reported as such.

## 4. System tests (PROJECT_GOAL §9.3)

| # | Requirement | Test | Result |
|---|---|---|---|
| 1 | planner 10 Hz, controller 50 Hz, physics 100 Hz | `test_b2_default_rates` | pass (B2: 5 mm, 0.8°) |
| 2 | trajectory time step changes | `test_trajectory_time_step[0.02, 0.1]` | pass |
| 3 | trajectory horizon changes | `test_trajectory_horizon[2, 10]` | pass |
| 4 | trajectory updates do not destabilise control | 10 Hz windows from one profile; unit test: commands identical to 1e-13; e2e cmd jerk ≤ 3 | pass |
| 5 | reverse tracking | 165/186 goal-reaching runs drive in reverse; B2 reverse into the slot | pass |
| 6 | stop at gear change | `gear_changes_while_moving == 0` in all runs (380 gear changes) | pass |
| 7 | solver failure → safe stop | `test_solver_failure_safe_stop` | pass |
| 8 | planner timeout → safe stop | `test_planner_silence_safe_stop` | pass |
| 9 | reproducible with the same scenario and seed | `test_determinism`: bit-identical state sequences | pass |
| 10 | GUI and headless give the same physics | `test_gui_matches_headless`: bit-identical | pass |
| + | independent / non-integer rates (20/5, 100/20, 30/10 Hz) | `test_independent_rates` | pass |
| + | actuator delays (0.1 s dead time, 0.2/0.3 s lags) | `test_actuator_delays` | pass |
| + | controller silent → simulator emergency braking | `test_controller_silence_emergency_brake` | pass |
| + | planner process crash → Dora restart → request re-sent → goal | `test_planner_crash_restart_recovers` | pass |
| + | replay: state playback = online metrics; command re-simulation bit-identical | `test_replay_state_playback_and_command_resimulation` | pass |

## 5. Failures found during development and their causes

| Run | Pass | Failure → cause class → fix |
|---|---|---|
| batch1 | 10/12 | G4 counted as collision → evaluation (scenario starts in collision) → pre-existing overlap rule; H3 aborted → infrastructure (Dora stops idle dataflows after ~120 s) → heartbeat |
| fixed_v1 | 103/107 | B1/H5 → MPC tracking error (no steering authority on full-lock arcs) → steering control margin; B4 → planning failure (20 s wall limit under load) → 120 s limit; K-margin0.00 → path-to-trajectory conversion (over-conservative revalidation) → 5 mm dense revalidation |
| full_v2 | 201/207 | 6 random scenes → goal-accuracy budget (plan ends at the planner's 0.10 m / 2° tolerance) → stop-point generation + planner tolerance allocation |
| full_v3 | 206/207 | N-014 → MPC tracking (heading weight at slow in-slot shuffles) → heading/terminal weights (evaluated on 14 scenes) |
| full_v4 | 207/207¹ | N-088 → infrastructure (Dora startup hang) → startup watchdog; review of rejections: N-030 rejected by timeout (stricter tolerance) → accuracy fallback; judge aligned with upstream spec |
| full_v5 | 207/207 | — |
| final (final commit, incl. planner restart handshake + replay) | 207/207 | identical metrics to full_v5 |

All experiments with hypotheses and outcomes: `experiments.csv`. An independent review agent audited the code
(12 findings, all addressed: see git history "Address independent review").

## 6. Known limitations / open issues

* **Planner speed (upstream).** On this host (with unrelated background load) the Python planner needs up to
  ~60 s for hard scenes; D4, D5 and F-circles-E3 are rejected by the wall-clock limit rather than the
  expansion budget (upstream's own run reports D4/D5/N-094 as product-spec "rejection too slow" here).
  These scenes have no planner expectation; the vehicle stays still. A C++ port is assumed upstream.
* **Physical jerk at standstill transitions.** Commanded jerk respects 3 m/s³, but the measured acceleration
  of the simulated car jumps when it comes to rest or the brake hold engages (finite-difference jerk median
  19 m/s³, max 25 m/s³). The brake model has no stop-smoothing (real cars modulate brake pressure at the stop).
* **Margins.** Actual clearance can be up to 2.9 cm below the planned clearance (N-091: 2 mm below the
  planner's 0.1 m margin). A tracking-aware margin (e.g. planner margin + 0.03 m, or revalidation with a
  tracking margin) would be needed to *guarantee* the planner's margin on the physical car.
* **Goal tolerance allocation.** The planner is asked for 0.05 m / 1°; when that exhausts its budget it
  falls back to its defaults (0.10 m / 2°), in which case the 2° system criterion can only be met if
  tracking is near-perfect (it was in N-030: 0.27°).
* **Determinism scope.** Physics and control are bit-identical across runs and GUI/headless. A run's
  recording may contain a few extra ticks after the verdict (asynchronous shutdown); verdicts are identical.
* **Dora 1.1 quirks** worked around: SHM payload lifetime, ~120 s idle stop, occasional startup hang with
  many concurrent dataflows (watchdog with reported retry; none needed in full_v5).
* Kinematic MPC (no slip model) is adequate at parking speeds (≤ 1.5 m/s) only.

## 7. Reproduction

```bash
./scripts/setup.sh
./scripts/run_sim.sh --scenario B2 --headless           # one scenario
./scripts/run_sim.sh --scenario B2                      # GUI
./scripts/test_all.sh                                   # everything (≈ 1 h with 8 workers)
./scripts/test_regression.sh
env -u PYTHONPATH python -m pytest tests/e2e -m e2e     # system tests (≈ 4 min)
python -m doraware.evaluation.runner --suite random --random 100 --seed 7 --workers 8
```
