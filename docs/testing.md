# Testing

## Levels

| Level | Location | What | Runs |
|---|---|---|---|
| Unit | `tests/unit/<package>/` (mirrors `src/doraware/`; shared fixtures in `tests/helpers/`) | interfaces/codec, clock & coordinator, plugin registries (built-in and entry points), scenario conversion (grid ⇄ boxes exact), frame transforms, planner adapter, trajectory generator limits, signal decision (both policies), MPC/controller on a Python plant, judge/metrics (tracking errors independent of the topics' arrival order), worlds (projection, also against PROJ reference coordinates, triangulation, GLB, atlas, PLATEAU reader and conversion on a hand-written CityGML with terrain, a bridge and an expressway, terrain height field and draping, road heights and deck barriers, the terrain cut under resting decks and its skirts, spawn checks, every built-in world's attribution in the README; the generated town: a closed and continuous lane graph on the drive side (left and right), curved corners (arcs, paved, marked), a roundabout (island, ring, movements, conflicts), right-turn pockets in the arterials' median, turns from the right lanes, conflicts for every crossing pair, signal plans with all red and pedestrian clearance, lanes on the carriageway and walkways on the sidewalks, markings, buildings and furniture off the road, the downtown towers' forms (tiers within the footprint, stacked without gaps, twisting slabs), the urban facades' whole window bays per wall (as the shader decodes them), entrances and house doors on the street walls, houses' block walls open at the gate before the door, bollards beside the crosswalks and banners on the arterials' lights, road signs on the sidewalks facing their traffic and guide signs naming the junction's exits, post boxes, a shrine in the park off its paths, wheel paths on the lanes under the markings, residential back rows along paved alleys with garden trees, parked bicycles clear of the doors, plant pots and A-frame signs beside (not in) the doorways, podium terraces and roof gardens, solar panels on the south slope, rain pipes and dentils on the walls, the Blender car models, facade trims and street props built once per script version, the downloaded vehicle models (CC-BY: adapted once, credited, preferred) and people (MIT: clips, sex and age, source textures removed), determinism, preparing and driving it), traffic (signal states, determinism, a minute of busy traffic without overlapping vehicles, pedestrian contacts or red light runs, vehicles stopping behind and passing a stopped ego vehicle, pedestrians kept off a blocked crosswalk and stepping round a vehicle standing on one, waiting on a sidewalk for a car body over its edge (not for a road cyclist), cyclists (share, speed, class, box), road cyclists (at the kerb edge, below their speed, passed by the cars), taxis standing at the kerb mid-block with their hazards on, delivery vehicles unloading at the kerb, a car stopping with room behind a taxi at the kerb and overtaking it in the oncoming lane, bus passengers getting off before those waiting get on (aboard: no ground truth, under the ground), a pedestrian going into a building and coming out again, people walking through the parking lot only with lot_walk (and not into an ego in an aisle), a vehicle at its stop line waiting for an ego finishing a turn across its path (and, on a new green, for a stopped ego still clearing the junction), traffic through a roundabout without overlaps, a busy roundabout (70 vehicles, 4 minutes) that does not lock up, a movement past another road's stop line waiting at its own line for a car standing or about to stand there, a narrow dead end's turning loop taken one vehicle at a time (the next held before the narrow street), a far turner from a pocket waiting clear of the whole oncoming carriageway, spawning, outputs and ground truth ids; pedestrians on a city model's sidewalks: the ground's height, a loop inside the outline (further from the carriageway, none round a traffic island), walked at its height), lane_follow at traffic lights (stops at red, goes on green, the yellow decision, no yielding to crossing traffic that stops at its red light, yielding to a vehicle clearing the junction on red (over its line or standing in the junction), predicting a turning vehicle along its lane (and straight on where its lane splits), staying at its stop point once it crept up to it, not yielding to a vehicle following it, keeping a junction clear), the front's swing in turns, cut-ins, moving back after passing, objects past the route's end, queuing behind a vehicle at a light instead of passing it, no lane change in front of a faster vehicle behind, the town's lane graph as a LaneMap and its scenario routes (also as source `routes` for another world), the cars parked in its lot (stationary, in the bays, seeded), a city model's estimated lane graph (both ways, lanes by width, a way on from every lane without a jump, priority road and stop signs, inside the carriageway at the road's height, deterministic, traffic without overlaps on a hand-drawn carriageway), stop signs and priority roads at an unsignalised junction, its outskirts (buildings only outside the bounds, collision footprints within a LiDAR's reach, hills, seeded), teleop (pedal mapping, scripted operator), the dataset export (samples, ego-frame labels, future path, files, radar, depth, segmentation; DAgger relabelling by lane_follow), the HELIOS++ LiDAR export (world layers as OBJ in the map frame, the furniture's footprints as closed prisms, poles at their heights with lamps and signal heads, trees' crowns as seeded leaves in their ellipsoid, object boxes at a revolution's middle, the surveys, returns into the sensor frame of their firing with ring, label and object; with HELIOS++ installed (`DORAWARE_HELIOS_PYTHON`): a wall and a car where they are), camera noise (seeded, its size; shot noise growing with the level and the gain at night), the camera's glass (nothing configured: the same frame; dirt fixed and seeded, changing only under the smudges; rain drops arriving, running down and drying deterministically, each showing the scene inverted; flare: the streak and ghost of a compact saturated light, none from a large clipped patch), the depth, segmentation and instance images' decoding, the optical flow (driving at a wall, turning under the sky, a moving object, the ego; instances to objects; motion blur over the shutter), the event camera (n thresholds, n events; a brightening square; through the codec), the camera's lens (the model inverted, the wider render it needs, a line where the model puts it, no black border, depths not blended), the IMU (specific force at rest, accelerating and pitched; a constant seeded bias, its noise), the GNSS (the antenna's position back through the projection, its noise; the projection's inverse), the e2e planner (its observation as exported, radar detections in the ego frame, the trajectory through a policy's positions, the knn baseline's corridor features, the safety guard (stops short of an object ahead, not for one behind or beyond the goal, the same path), free-distance rate, imitation and stop at its own goal), the recorder's lost message count (sequence gaps per topic, a restarted sender not a loss), the app (menu <-> run loop, preparing from the menu, exit code, `doraware` without a command) | `pytest tests/unit` |
| Integration | `tests/integration` (`-m godot`) | Godot vehicle through `GodotSimulator` (no Dora): directions/signs, rear-axle radius, actuator responses, gear logic, signal latching / flasher / hazard priority / no effect on motion, scripted actors (same pose as the Python model at every step, contacts, determinism), traffic bodies (moved to the given poses, contacts by name, determinism), LiDAR scans (ground ring radius, a box's face distance, labels of obstacles and traffic, only when asked, determinism, seeded noise, fog and rain: far returns thinned, near false returns, wet ground, clear unchanged), radar scans (a box's range straight ahead, no ground, the range rate of a closing traffic vehicle and of a box the ego drives at, seeded noise and dropout), the camera (refused headless; in the GUI a frame of the asked step, its size and pose, a box ahead visible; its depth image: a box face at its distance, the ground, the sky out of range; its segmentation: the box, the sky, the lot; its instances: the ego, nothing else), collisions, world walls, the ground (following a ramp, holding on a grade, rolling down in neutral, passing under a high deck edge, stopping at a low one), determinism, GUI = headless (all cameras rendered), GDScript units (keyboard operator, camera mouse controls and the chase camera kept in front of walls and tall actors, the app's menu (choices, prepare requests and status, Esc over a run: operator paused, camera input off, quit on close), runtime glTF loading with mipmaps, paved sidewalks, signal lamps lit by the signal states, traffic bodies and their models, night and rain looks), prepared real worlds (meshes, walls, road surfaces and spawn points in one frame, buildings on the ground, no barrier blocking a road at grade, landmark at the origin; level generated worlds: walls and spawn points only; skipped for worlds not prepared), no Godot script errors | `pytest tests/integration` |
| End-to-end closed loop | `tests/e2e` (`-m e2e`) + runner | full Dora dataflow + Godot: B2, timing variants, fault injection, determinism (also with a late simulator start), vehicle signals, replay, road scenarios, town drives among traffic (goal, no collision, no stop line crossed on red), parking in the town's lot (P3) | `pytest tests/e2e -m e2e`, `doraware run` |
| Scenario suites | runner | all 107 fixed scenarios + 100 seeded random scenarios | `scripts/test_all.sh` |
| Regression | runner + baseline | regression set vs. `tests/regression/baseline.json` | `scripts/test_regression.sh` |
| Planner (upstream) | submodule | `pytest tests`, `run_tests.py --regression`, `--all --random 100` | as documented upstream |

All Python test commands should run from the repository's virtual environment
(`source .venv/bin/activate`). Results of e2e tests are kept under `results/runs/e2e/` for inspection.

## Scenario classification (from the original `Expectation`)

| Class | Rule | Closed-loop pass condition |
|---|---|---|
| feasible | `success=True` | plan found, original expectation holds (gear changes, directions, planning time), vehicle settles at the goal |
| infeasible | `success=False` (G1–G3, C3) | planner rejects (status matches if the original names one), vehicle stays still (< 1 cm) for 3 s, no contact |
| invalid_input | `expect_exception` (G6) or `expected_status ∈ {start,goal}_in_collision` (G4, G5, G7) | rejection with the expected status, vehicle stays still |
| parameter | no expectation (I/J/K/L sweeps, F-* model comparisons, C4/D4/D5) | if planned: goal reached safely; if rejected: vehicle stays still |
| randomized | `N-000…N-099`, seed 42 | if planned: goal reached; if rejected: only when the product spec allows a rejection |
| free_drive | `city` scenarios (a human or scripted operator drives a world) | no plan, no goal: the run ends when the operator closes the simulator (or at `max_sim_time`; collisions do not end it); passes if collision-free and inside the world and the command path worked (no command timeouts, commands within the vehicle limits, controller rate and compute budget, no gear change while moving) |

Any run ends as `aborted` (failed) when the simulator is closed by its user (except a free drive)
or when the sim bridge ends without a verdict (e.g. the simulator could not start).

Properties of the planner (symmetry M-*, collision-model F-*, parameter
sweeps) are additionally covered by the upstream unit tests (301 tests).

## Acceptance criteria (closed loop, measured on the simulator state)

* collision count 0 (physics contacts **and** exact footprint-vs-map overlap), no out-of-bounds, the world's ground never lost (`ground_misses` 0);
* goal position error ≤ 0.10 m, yaw error ≤ 2.0°, final |v| ≤ 0.02 m/s after a 1 s standstill;
  scenarios that configure a looser planner goal tolerance (L-pos0.20, L-yaw3/5) are judged against that
  tolerance for the goal, but the terminal error w.r.t. the planned path end must still be ≤ 0.10 m / 2°
  (the controller cannot be more accurate than the plan it is given);
* controller frequency ≥ 20 Hz (sim time), solver statistics reported;
* commanded steering/acceleration/jerk within the configured limits (saturation), reported.

Geometric safety margin of the plan (planner guarantee, 0.1 m) and the actual minimum clearance of the
simulated vehicle are reported separately (`min_clearance_planned`, `min_clearance_actual`).

## System tests (`tests/e2e/test_closed_loop.py`)

1. planner 10 Hz / controller 50 Hz / physics 100 Hz (default config) — B2 e2e.
2. trajectory time step 0.02 / 0.05 / 0.1 s — e2e.
3. trajectory horizon 2 / 5 / 10 s — e2e.
4. trajectory update stability: windows republished at 10 Hz, command continuity (max jerk, steering rate) — e2e metrics + unit test.
5. reverse tracking — B2 (reverse into slot), unit tests.
6. stop at gear change — e2e check `gear_changes_while_moving == 0`, unit tests.
7. solver failure → safe stop — `fault_injection.solver_failure_after`.
8. planner timeout (silent trajectory generator) → safe stop — `fault_injection.planner_silence_after`.
9. reproducibility — two identical runs give identical state logs, also when the simulator starts 5 s
   late (`fault_injection.simulator_start_delay`, the plan is then ready before the first state).
10. GUI vs headless — identical physics results (integration test with display; e2e when available).
11. vehicle signals — default policy: hazard lights for the whole parking manoeuvre and off once parked;
    `turn_indicators` policy: both turns of B2 indicated, no hazard; rejection (G1) and silent planning →
    hazard lights; signal states are deterministic and reproduced by command re-simulation.
12. trajectory planner dataflow — `dataflows/trajectory_planner.yml` with the `path_pipeline`
    plugin gives the same closed loop as the default dataflow, bit for bit.
13. road scenarios — `configs/road.yaml` (lane_follow): R1–R9 reach the goal (R5 on a Lanelet2,
    R6 on an OpenDRIVE map file); in R3 the vehicle stands before the crossing pedestrian; in R7 it
    follows a lead vehicle, stops behind it and continues; in R8 it passes a stopped car through the
    neighbour lane and returns; in R9 it waits back for a car coming the other way, then passes a
    parked car through the oncoming lane and returns.
14. manual driving — `dataflows/manual_scripted.yml` in a prepared hand-written world: a scripted
    operator shifts to DRIVE, accelerates, turns and indicates through the teleop node; the drive ends
    against a building wall (free drive fails with a `building` contact) and is reproduced bit for bit.

## Updating the regression baseline

`tests/regression/baseline.json` stores pass/fail and the goal/tracking errors of the
regression scenario set (`REGRESSION_IDS` in `src/doraware/evaluation/suite/regression.py`).
A run fails if a passing scenario now fails or if an error grows beyond the tolerance.
The tracking errors are taken after the run, each state against the latest trajectory stamped at
or before it, so they do not depend on the order in which the evaluator receives the two topics
(a loaded machine reorders them; the lockstep run itself is deterministic).
After an intentional, reviewed behaviour change:

```bash
doraware regression --update-baseline
```

and commit the new baseline together with the change, stating why the numbers moved.
Never loosen the acceptance criteria or the tolerances to make a run pass.
