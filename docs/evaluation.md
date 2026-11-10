# Evaluation

How the closed-loop system is evaluated, the latest reference results, and the known
limitations. Numbers come from executed runs with the default configuration
(`configs/default.yaml`: planner 10 Hz, trajectory 0.05 s × 5 s, controller 50 Hz,
physics 100 Hz, lockstep) and planner submodule commit `0444fe3`.
Reproduce them with the commands in [§5](#5-reproduction).

## 1. What is measured

Every planner test pattern is converted into a Godot scene and driven in closed loop
(planner → trajectory generator → MPC → Godot physics). The verdict is computed from the
**simulated vehicle state**, never from the plan. Scenario classes and acceptance
criteria are defined in [testing.md](testing.md).

## 2. Reference results (v0.1.0)

| Evaluation | Result |
|---|---|
| 107 fixed planner scenarios | 107 / 107 pass |
| 100 random scenarios, seed 42 | 100 / 100 pass (94 goal reached, 6 accepted rejections) |
| 100 random scenarios, seed 142 | 100 / 100 pass (89 goal reached, 11 accepted rejections) |
| pytest (148 unit, 23 Godot integration, 17 end-to-end) | 188 / 188 pass |
| closed-loop regression vs. baseline | passed |

Latest check (2026-11-05, final code `d1edb62`; the final tree `dc2db1a` adds unit tests and docs only:
on it ruff and 385 unit + integration tests pass, and the kamata underpass was measured again, raised by
up to 4.27 m, its steepest terrain triangle (and that of the 11 roads crossing it) 3.5 %, and within
-0.07 to +0.22 m of the crossing roads beside it; after a review of the whole change at its final state
and of its last fixes, with nothing left; 8 parallel workers): ruff; 382 unit + integration tests
(prepared-world checks on the three re-prepared worlds: no `CHECK` notes); 30 end-to-end tests;
regression passed; 301 planner tests; **207 / 207** parking scenarios (no command timeouts, longest
lockstep wait 0.11 s) and **8 / 8** road scenarios. A fresh clone of `d1edb62` set up with
`scripts/setup.sh` prepares kamata and heiwajima from an empty cache (310 MB; manifests identical to the
long-lived cache), passes the prepared-world test, and its screenshots were measured with the alignment
check of docs/worlds.md (top view and overview carriageways best at 0 px; chase-view carriageway edges a
mean 1.1 / 0.0 px from image edges in kamata / heiwajima). Scripted drives from all five spawn points
(97-132 m) and keyboard drives with real key events (window focused directly; kamata 60 m, heiwajima 47
m) are collision-free, without command timeouts or script errors.

Check on `2082243` (2026-11-05 (`93b5b31` adds docs only), after a final review of the
whole round whose findings were fixed: tests for the self-checks and labels, notes, docs; 8 parallel
workers): ruff; 373 unit + integration tests (prepared-world checks on the three worlds: no `CHECK`
notes); 30 end-to-end tests; regression passed; 301 planner tests; **207 / 207** parking scenarios (no
command timeouts, longest lockstep wait 0.06 s) and **8 / 8** road scenarios. A fresh clone of `93b5b31`
set up with `scripts/setup.sh` prepares kamata and heiwajima from an empty cache (310 MB; manifests
identical to the long-lived cache), passes the prepared-world test, and its screenshots were measured
with the alignment check of docs/worlds.md (top view and overview carriageways best at 0 px; chase-view
carriageway edges a mean 1.1 / 0.0 px from image edges in kamata / heiwajima). Scripted drives from all
five spawn points (97-132 m) are collision-free. Keyboard drives with real key events: kamata 46 m;
heiwajima first 1.6 m twice (the key events did not reach the window: xdotool could not activate it;
those two runs' output was overwritten by the third, only the console output shows them), then 11 m with
the window focused directly; all collision-free, without command timeouts or script errors.

Check on `e60af92` (2026-11-05: the code of `779eac2` with one test made able to fail;
an independent check confirmed the test and the record of the check below; 8 parallel workers): ruff;
369 unit + integration tests; 30 end-to-end tests; regression passed; 301 planner tests; **207 / 207**
parking scenarios (no command timeouts, longest lockstep wait 0.10 s) and **8 / 8** road scenarios.
The fresh-clone setup, screenshots and drives below were made on `779eac2`, whose code is the same.

Check on `779eac2` (2026-11-05, after a review of the whole round and of its fixes with nothing blocking
left; 8 parallel workers): ruff; 369 unit + integration tests (prepared-world checks on the three worlds:
no `CHECK` notes); 30 end-to-end tests; regression passed; 301 planner tests; **207 / 207** parking
scenarios (no command timeouts, longest lockstep wait 0.07 s) and **8 / 8** road scenarios. A fresh clone
of `779eac2` set up with `scripts/setup.sh` prepares kamata and heiwajima from an empty cache (310 MB;
manifests identical to the long-lived cache), passes the prepared-world test, and its screenshots were
measured with the alignment check of docs/worlds.md (top view and overview carriageways best at 0 px;
chase-view carriageway edges a mean 1.1 / 0.0 px from image edges in kamata / heiwajima). Scripted drives
from all five spawn points (97-132 m) and keyboard drives with real key events (kamata 60 m, heiwajima 48
m) are collision-free, without command timeouts or script errors.

Check on `e92c81c` (2026-11-05, after the fifth review round's findings were fixed and re-reviewed with
nothing blocking left; 8 parallel workers): ruff; 360 unit + integration tests (prepared-world checks on
the three worlds: no `CHECK` notes); 30 end-to-end tests; regression passed; 301 planner tests; **8 / 8**
road scenarios. Parking: the first run passed **206 / 207**: N-074 aborted because the middleware never
connected its nodes (632 zenoh transport errors "Received a close message (reason INVALID)" towards one
local port for the whole run), so its planning request was lost, the trajectory generator ignored a
planning result without a request, and the vehicle waited at step 0 until the time limit; the evaluator
failed it, as it should (an infrastructure failure, not a planning or control one; parking runs load no
world). No stray process was left. It did not reproduce: 5 single reruns of N-074 reach the goal
identically (19 mm, as in the two earlier full runs), and a second full run passes **207 / 207** (no
command timeouts, longest lockstep wait 0.07 s). A fresh clone of `e92c81c` set up with
`scripts/setup.sh` prepares kamata and heiwajima from an empty cache (310 MB; manifests identical to the
long-lived cache), passes the prepared-world test, and its screenshots were measured with the alignment
check of docs/worlds.md (top view and overview carriageways best at 0 px; chase-view carriageway edges a
mean 1.1 / 0.0 px from image edges in kamata / heiwajima). Scripted drives from all five spawn points
(97-132 m) and keyboard drives with real key events (kamata 60 m, heiwajima 48 m) are collision-free,
without command timeouts or script errors.

Check on `a754571` (2026-11-05: decks take exactly the height of a road they overlap at its level; 8
parallel workers; an independent review then found that two test tolerances were still looser than before
the round and that some new tests could not fail: fixed in 4aca534 and later, checked in the check above
this one): ruff; 357 unit + integration tests (prepared-world checks on the three worlds: no `CHECK`
notes); 30 end-to-end tests; regression passed; 301 planner tests; **207 / 207** parking scenarios (no
command timeouts, longest lockstep wait 0.12 s) and **8 / 8** road scenarios. A fresh clone of `a754571`
set up with `scripts/setup.sh` prepares kamata and heiwajima from an empty cache (310 MB; manifests
identical to the long-lived cache), passes the prepared-world test, and its screenshots were measured
with the alignment check of docs/worlds.md (top view and overview carriageways best at 0 px; chase-view
carriageway edges a mean 1.1 / 0.0 px from image edges in kamata / heiwajima). Scripted drives from all
five spawn points (97-132 m) and keyboard drives with real key events (kamata 58 m, heiwajima 48 m) are
collision-free, without command timeouts or script errors.

Check on `6bfd9df` (2026-11-05: abutment joints within 0.1 m of the joined road's height 1.5 m inside it,
test tolerances restored, the GUI estimate credit naming the terrain under roads; 8 parallel workers):
ruff; 357 unit + integration tests (prepared-world checks on the three worlds: no `CHECK` notes); 30
end-to-end tests; regression passed; 301 planner tests; **207 / 207** parking scenarios (no command
timeouts, longest lockstep wait 0.07 s) and **8 / 8** road scenarios. A fresh clone of `6bfd9df` set up
with `scripts/setup.sh` prepares kamata and heiwajima from an empty cache (310 MB; manifests identical to
the long-lived cache), passes the prepared-world test, and its screenshots were measured with the
alignment check of docs/worlds.md (top view and overview carriageways best at 0 px; chase-view
carriageway edges a mean 1.1 / 0.0 px from image edges in kamata / heiwajima). Scripted drives from all
five spawn points (97-132 m) and keyboard drives with real key events (kamata 59 m, heiwajima 48 m) are
collision-free, without command timeouts or script errors.

Check on `903b7bc` (2026-11-05, after the fourth review round's findings were fixed and re-reviewed with
nothing left; 8 parallel workers): ruff; 355 unit + integration tests (prepared-world checks on the three
worlds: no `CHECK` notes); 30 end-to-end tests; regression passed; 301 planner tests; **207 / 207**
parking scenarios (no command timeouts, longest lockstep wait 0.08 s) and **8 / 8** road scenarios. A
fresh clone of `903b7bc` set up with `scripts/setup.sh` prepares kamata and heiwajima from an empty cache
(310 MB; manifests identical to the long-lived cache), passes the prepared-world test, and its
screenshots were measured with the alignment check of docs/worlds.md (top view and overview carriageways
best at 0 px; chase-view carriageway edges a mean 1.1 / 0.0 px from image edges in kamata / heiwajima).
Scripted drives from all five spawn points (97-132 m) and keyboard drives with real key events (kamata 59
m, heiwajima 48 m) are collision-free, without command timeouts or script errors.

Check on `2940b83` (2026-11-05: the drivable-slopes change after a third, final review round whose
findings were all fixed; 8 parallel workers): ruff; 352 unit + integration tests (prepared-world checks
on the three re-prepared worlds: no `CHECK` notes); 30 end-to-end tests; regression passed; 301 planner
tests; **8 / 8** road scenarios. Parking: the first run passed **206 / 207**: N-028 reached its goal (7
mm) but was stopped by one control command timeout, every upstream output of the run arriving 30 s late
at once (`max_lockstep_wait` 30.0 s; no node logged a blocked `send_output`; no other load of ours at the
time; parking runs load no world). It did not reproduce: 7 single reruns of N-028 pass identically (7 mm,
longest wait 0.02 s), and a second full run passes **207 / 207** (no command timeouts, longest lockstep
wait 0.07 s). Recorded as another occurrence of the parallel-load stall in §4, not as a regression. A
fresh clone of `2940b83` set up with `scripts/setup.sh` prepares kamata and heiwajima from an empty cache
(310 MB; manifests identical to the long-lived cache), passes the prepared-world test and renders;
scripted drives from all five spawn points (97-132 m) and keyboard drives (`doraware drive kamata` /
`heiwajima` with real key events: 60 m / 48 m) are collision-free; screenshots were measured with the
alignment check of docs/worlds.md (top view and overview carriageways best at 0 px).

Check on `0706d1a` (2026-11-04: drivable slopes in the city worlds (terrain conditioned under roads,
grade-limited bridge decks), after two independent review rounds whose findings were all fixed; 8
parallel workers): ruff; 348 unit + integration tests (including the prepared-world checks on the three
re-prepared worlds: no `CHECK` notes); 30 end-to-end tests; regression passed; 301 planner tests; **207 /
207** parking scenarios and **8 / 8** road scenarios pass. Scripted drives from all five spawn points
cover 97-132 m without collision; screenshots (top, overview, chase) were measured with the alignment
check of docs/worlds.md (figures there). A fresh clone of `692184d` set up with `scripts/setup.sh`
prepares kamata and heiwajima from an empty cache (310 MB; manifests identical to the long-lived cache),
passes the prepared-world test and renders in the GUI. `doraware drive kamata` and `doraware drive
heiwajima` were driven with real key events (X11, `xdotool`: D, Up, Down, Space): 59 m and 48 m,
collision-free, no command timeouts. A first try that steered hard right at 13.7 m/s hit a building and
was judged a failed free drive, as it should be.

Check on `a586ba0` (2026-11-04, after seven review rounds and an independent
documentation cross-check; 8 parallel workers; clean tree): ruff; 332 unit + integration tests
(including the prepared-world checks on the three real worlds); 30 end-to-end tests; regression
passed; 301 planner tests; **207 / 207** parking scenarios and **8 / 8** road scenarios pass.

Check on `5dbb5bc` (2026-11-04: 3D city worlds (terrain from the PLATEAU DEM, buildings
at their surveyed heights, bridges, measured and estimated elevated roads, deck barriers), the vehicle
following a world's ground (height, grade force), after seven review rounds; 8 parallel workers; clean
tree): ruff; 331 unit + integration tests (including the prepared-world checks on the three real
worlds: no `CHECK` notes, no barrier inside a road at grade); 30 end-to-end tests; regression passed
(the vehicle model is unchanged without a world ground); 301 planner tests; **207 / 207** parking
scenarios and **8 / 8** road scenarios pass. A fresh clone of `5dbb5bc` set up with
`scripts/setup.sh` prepares kamata and heiwajima from an empty cache (310 MB of cache; manifests
identical to the long-lived cache) and passes the prepared-world test; scripted GUI drives in all three
worlds pass as free drives (screenshots from the chase, overview and top cameras checked).

Earlier check (2026-11-04, final code `b5e467f`: worlds (PLATEAU city models: kamata, heiwajima,
nishishinjuku), manual driving (teleop, `OperatorInput`), evaluator / bridge robustness, after four
review rounds; 8 parallel workers; all on the same commit with a clean tree): ruff; 293 unit +
integration tests (including the prepared-world consistency test on 3 real worlds); 30 end-to-end
tests (including a scripted manual drive in a hand-written world); regression passed; 301 planner
tests; **207 / 207** parking scenarios (186 goal reached, median 7 mm / 0.19°, no collisions, no
command timeouts) and the 8 road scenarios pass. A fresh clone of `b5e467f` set up with
`scripts/setup.sh` prepares kamata and heiwajima from an empty cache, passes the prepared-world
test and drives both in the GUI. The city worlds themselves are not part of the suites (their data
is downloaded by the user, see [worlds.md](worlds.md)); manual drives were checked in the GUI with
injected key presses. After that the teleop driver changed (shifts wait out the actuator's dead time,
lag and jerk limit; checked in the simulator with slow actuators). On `5ce1f61` (same code as
`4950452`) the full ladder passed again: 207 / 207 parking, 8 road, regression, 301 planner,
301 unit + integration (including the 3 prepared worlds), 30 end-to-end. The final code is `5124e3b`
(free-drive criterion text, teleop node rejects a non-positive actuator jerk limit at start-up): on it
ruff, 266 unit, 35 integration (including the 3 prepared worlds), 30 end-to-end tests, the
regression, 301 planner tests, **207 / 207** parking scenarios and the 8 road scenarios pass.

Previous check (2026-11-03, code before the worlds: plugin layout, perception and lane interfaces, map loaders
(Lanelet2, OpenDRIVE), road scenarios; 8 parallel workers): pytest 204 unit, 30 integration and 27
end-to-end pass (including the six road scenarios and a failing planner plugin); regression passed;
**207 / 207** parking scenarios pass (186 goal reached, median 7 mm / 0.19°, no collisions, no
command timeouts, longest lockstep wait 0.10 s). An earlier run before the lockstep liveness
change failed N-038 once because of a > 10 s middleware stall (see §4).

By class (fixed scenarios + seed 42):

| Class | Runs | Pass | Outcome |
|---|---|---|---|
| feasible | 52 | 52 | goal reached |
| infeasible (C3, G1–G3) | 4 | 4 | rejected, vehicle still |
| invalid input (G4–G7) | 4 | 4 | rejected with the expected status |
| parameter / sweep (I, J, K, L, F-*, C4, D4, D5) | 47 | 47 | 40 goal reached, 7 rejected safely |
| randomized | 100 | 100 | 94 goal reached, 6 rejected (`no_path`, allowed by the planner spec) |

## 3. Closed-loop quality (186 goal-reaching runs)

| Metric | median | p95 | max | criterion |
|---|---|---|---|---|
| final position error vs. goal [m] | 0.007 | 0.028 | 0.082¹ | ≤ 0.10 |
| final yaw error vs. goal [deg] | 0.19 | 0.41 | 1.76 | ≤ 2.0 |
| terminal tracking error vs. plan end [m] | 0.007 | 0.026 | 0.050 | ≤ 0.10 |
| max lateral tracking error (rear axle) [m] | 0.008 | 0.011 | 0.015 | — |
| min actual clearance [m] | 0.155 | — | min 0.021² | > 0 |
| collisions / gear changes while moving | 0 | | 0 | 0 |
| OSQP solve time [ms] | | 0.47 | 0.69 | — |
| controller step, wall [ms] | | 1.9 | 2.1 | ≤ 50 |
| commanded jerk [m/s³] / steering rate [rad/s] | | | 3.0 / 0.60 | ≤ 3.0 / 0.6 |

¹ L-pos0.20 configures a 0.20 m planner goal tolerance. ² K-margin0.00 plans with zero safety margin.

## 4. Known limitations

* **Planner speed.** The Python planner needs up to ~60 s on hard scenes; D4, D5 and
  F-circles-E3 can be rejected by the wall-clock limit rather than the expansion budget
  (the vehicle stays still).
* **Physical jerk at standstill.** Commanded jerk respects the limit, but the simulated
  car's acceleration jumps when it comes to rest or the brake hold engages
  (finite-difference jerk up to ~25 m/s³). The brake model has no stop smoothing.
* **Safety margin on the physical car.** Actual clearance can be up to ~3 cm below the
  planned clearance (random scene N-091 ended 2 mm inside the planner's 0.1 m margin, without
  contact). A tracking-aware margin would be required to guarantee the planner's margin.
* **Goal tolerance allocation.** The planner is asked for 0.05 m / 1°; if that exhausts its
  budget it re-plans with its defaults (0.10 m / 2°), leaving little room for tracking error.
* **Determinism scope.** Physics, control and vehicle signals are bit-identical across runs, GUI/headless
  and simulator start-up timing;
  a recording may contain a few ticks after the verdict (asynchronous shutdown).
* **Dora 1.1 quirks** worked around in the nodes and the runner: SHM payload lifetime, ~120 s idle
  stop (heartbeat timer), occasional startup hang with many concurrent dataflows (watchdog
  with reported retries).
* **Message stalls under parallel load.** With 8 concurrent closed loops, one control command
  once arrived more than 10 s (wall) late (N-038 in the 2026-11-03 run). On 2026-11-05 one run (N-028) waited
  more than the 30 s liveness timeout and failed; it did not reproduce (see the check on `2940b83`). Its
  logs show a lost message, not a slow node: the controller sends `control_command` and then
  `control_debug` in the same step (`control/node.py`); the sim bridge received `control_debug` for
  21.94 s but `control_command` only up to 21.92 s, no send blocked for more than 0.5 s, and the
  command never arrived. The middleware did not deliver one message; the liveness check detected it
  and failed the run, as it should (no state was written by doraware to cover it). In lockstep, sim time is
  paused while a node waits, so such a delay cannot change results, but the former 10 s liveness
  timeout declared the controller dead and failed the run. The liveness timeout is now 30 s
  (`timing.lockstep_wall_timeout`), and every wait longer than `timing.lockstep_stall_warning`
  (2 s) is reported as a warning and as the metric `max_lockstep_wait`. A producer that really
  stops is still detected and fails the run (e2e fault-injection tests).
  Root cause, as far as it can be determined: the stall is inside Dora's `send_output` path. The
  log shows only Dora's own send-path diagnostics ("entering zenoh put of an SHM buffer",
  "entering report_output_sent"), which Dora added to locate a known `send_output` wedge
  ([dora#2742](https://github.com/dora-rs/dora/issues/2742),
  [dora#2885](https://github.com/dora-rs/dora/issues/2885)); every direct zenoh send also reports
  to the daemon's single event loop ([dora#3984](https://github.com/dora-rs/dora/issues/3984)), which
  many concurrent dataflows load. It did not reproduce in 6 single reruns of N-038, 100 random
  scenarios with 12 workers, a second 207-scenario run, or 48 runs of N-038 with 16 in parallel
  (all identical, longest lockstep wait 0.08 s, no slow send). If it recurs, nodes now log any
  `send_output` that blocks for more than 0.5 s, which names the stalled node and output.
* **Middleware transport failures under parallel load** (2026-11-05, N-074): the nodes of one run
  could not open their zenoh transport to a local port for the whole run; one message was lost and
  the run failed (evaluator: aborted). Not reproduced in 5 single reruns and a second full run. If it
  recurs, it belongs to Dora / zenoh (port reuse between concurrent dataflows is a suspicion, not
  verified).
* **Lost messages again** (2026-11-10, town suite with 4 workers, TR-006 and TR-028): in one step
  the sim bridge sent `vehicle_state` but neither `ground_truth_objects` nor `traffic_lights` (in
  TR-006 nor `sim_status`) reached any subscriber, the recorder included; no send blocked for
  0.5 s. The planner waited for `traffic_lights` until the 30 s liveness timeout and both runs
  failed (`command_timeouts` 1). Both passed in the next full run. As above, it belongs to the
  middleware; the liveness check reported it.
* The kinematic MPC model (no tire slip) is meant for parking speeds (≤ 1.5 m/s).

## 5. Reproduction

```bash
./scripts/setup.sh
./scripts/test_all.sh                                    # unit/integration + 107 fixed + 100 random
./scripts/test_regression.sh                             # regression set vs. tests/regression/baseline.json
python -m pytest tests/e2e -m e2e                        # system tests (≈ 4 min)
doraware run --suite random --random 100 --seed 142 --workers 8
```

Each suite writes `summary.json` / `summary.md` to its output directory under `results/runs/`.
When a change moves these numbers, update this page in the same pull request.
