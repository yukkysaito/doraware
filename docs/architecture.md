# Architecture

doraware is a modular autonomous-driving platform built on Dora. This document
covers the platform's design principles, how components and plugins are
organised, the message contracts, frames, units and time, the deterministic
stepping scheme and the simulator protocol. MPC details are in [`mpc.md`](mpc.md),
the test strategy is in [`testing.md`](testing.md), and how to add packages is in
[`extending.md`](extending.md).

## 1. Design principles

1. **Interfaces are the only contract.** Components exchange typed messages
   (`doraware.interfaces`) and never import each other. Any component can be
   replaced, in any language Dora supports, as long as it speaks the same messages.
2. **Components are Dora nodes; algorithms are plain code.** Each component is a
   package whose `node.py` is the only file that imports Dora (decode → call →
   encode). The algorithms beside it are unit-testable without middleware.
3. **Algorithms are plugins.** A component that can host several algorithms
   (for example the planner) selects one from a registry by configuration, so
   new algorithms don't touch the rest of the stack.
4. **A system is a dataflow.** Which components run, and how they connect, is a
   Dora dataflow YAML (`dataflows/`). Configuration (`configs/`) only sets
   parameters.
5. **Closed-loop verification is built in.** A deterministic, lockstep physics
   simulator and an evaluator that judges the *simulated* vehicle let every
   change be checked end to end, reproducibly.

## 2. Components

```text
 scenario_manager ──scene──────────────────────────────────────────────┐
        │  └──planning_request──► planner ──planning_result──┐         │
        │                                                     ▼         ▼
        │                         trajectory_generator ◄── vehicle_state ── sim_bridge ◄──► simulator backend
        │                                │ trajectory            ▲   │          ▲           (Godot: physics,
        │                                ▼                       │   │          │            actuators, lamps,
        │                            controller ──control_command────────────────┘            collisions, GUI)
        │                                │ control_debug         │   └─sim_status
        └──scenario_info──► evaluator ◄──┴───────────────────────┘
                               │ scenario_done ──► sim_bridge (shutdown)
                  recorder (MCAP) ◄── every output (added by the runner)

 trajectory + vehicle_state ──► signal_decider ──vehicle_signal_command──► sim_bridge ──vehicle_signal_status──► evaluator
```

| Node (dataflow id) | Package | Responsibility |
|---|---|---|
| `planner` | `doraware.planning.path_planning` | Runs the configured path planner plugin on a `PlanningRequest` and returns a `PlanningResult` with a planner-agnostic `GeometricPath`. |
| `trajectory_generator` | `doraware.planning.trajectory_generation` | Converts a `GeometricPath` into a time-parameterised profile (speed, jerk and steering-rate limits, stops at cusps), publishes fixed-step `Trajectory` windows at `planner_hz`, and revalidates collisions. |
| `signal_decider` | `doraware.planning.signals` | Decides the turn indicator and hazard lights from the executable `Trajectory` (planner-agnostic) at `planner_hz` and publishes `VehicleSignalCommand`. |
| `controller` | `doraware.control` | Runs the configured controller plugin (LTV-MPC) at `controller_hz`: tracks the `Trajectory`, manages gears and falls back safely. Outputs `ControlCommand` (acceleration, front-wheel angle, gear). |
| `sim_bridge` | `doraware.simulation` | Simulation coordinator: owns sim time, steps the configured simulator backend in lockstep, and publishes `VehicleState` / `VehicleSignalStatus` / `SimulationStatus`. |
| Godot | `simulator/godot` (backend `doraware.simulation.plugins.godot`) | Rigid-body vehicle physics (Jolt), tire forces, actuator dynamics, gear logic, signal lamps, collisions and the GUI. |
| `scenario_manager` | `doraware.evaluation.scenarios` | Builds the scenario from the configured scenario source (parking: the planner's test patterns; road; city: a free drive in a world): a `SimulationScene`, a `PlanningRequest` and the expected behaviour. |
| `evaluator` | `doraware.evaluation` | Online metrics, terminal conditions, pass/fail and result JSON. It is never in the control path. |
| `recorder` | `doraware.recording` | Writes every topic to MCAP (JSON encoding, JSON-Schema channels). The runner subscribes it to every node output. It is off the control path. |
| `teleop` (manual driving, `dataflows/manual.yml`) | `doraware.teleop` | Replaces planning, control and the signal decider: turns `OperatorInput` (the GUI keyboard on `sim_bridge/operator_input`, or `scripted_operator`) into `ControlCommand` / `ControlDebug` (mode `manual`) at `controller_hz` and `VehicleSignalCommand` at `planner_hz`, in lockstep with the operator input. |

A scene can be set in a **world** (a city model, `SimulationScene.world`;
[worlds.md](worlds.md)): prepared offline by `doraware world prepare` into the
cache, it is displayed by the GUI, its building footprints and deck barriers are
static walls in the physics, and the vehicle follows its ground (terrain, bridges,
decks) with planar dynamics on the grade. A world with a lane graph (the generated
town) also has **traffic**: NPC vehicles and pedestrians (`simulation/traffic`), stepped
by the sim bridge between physics chunks (seeing the ego vehicle), moved as kinematic
bodies by the simulator and published with the ground truth objects (§7, "Traffic").

The **app** (`doraware` without a command, `doraware.app`) is a loop outside Dora
around these runs: the simulator's window in menu mode (no dataflow) lets the user
pick a world to drive or a scenario to watch and prepare worlds; each choice is an
ordinary run (`run_scenario`, recorded and judged as on the command line) whose
window shows the same menu on Esc. A choice there ends the run (the window closes
normally) and the app starts the next one; a run that ends on its own returns to
the menu; closing a window ends the app (§7, "App menu").

Localization and perception are not implemented yet; of sensing, the simulator has a LiDAR
(`simulation.sensors.lidar`: ray casts into the physics world, published as `PointCloud` on
`sim_bridge/lidar_points` at `planner_hz`, headless too) and a front camera
(`simulation.sensors.camera`: rendered by the GUI, so it needs `--gui`; `CameraImage` on
`sim_bridge/camera_image` at `planner_hz`; with `depth` also its depth image on `sim_bridge/depth_image`:
the distance along the optical axis per pixel, same stamp and pose; with `segmentation` its semantic classes on
`sim_bridge/segmentation_image` and the objects' instances on `sim_bridge/instance_image`, with `flow` the backward optical flow on
`sim_bridge/flow_image` (`simulation/sensor_flow.py`: from the depth, the instances, the objects' motion and the
camera's previous pose; rigid objects, a level camera; `motion_blur` [s] blurs the frame along it over the shutter) (`gui/seg_view.gd`: a world of class-coloured twins of the scene; a city model's
terrain classed by the road paint of its texture (PLATEAU carriageways are painted on it); pedestrians in
their rest pose, tree crowns without their leaf cards); with a `distortion` the GUI renders a
wider pinhole frame and the sim bridge remaps both through the lens, `simulation/sensor_lens.py`) and a front radar (`simulation.sensors.radar`: ray
casts with the range rate from the hit body's velocity, noise and dropout; `RadarScan` on
`sim_bridge/radar_scan` at `planner_hz`, headless too), an event camera (`simulation.sensors.dvs`: from the camera's
frames, `DvsEvents` on `sim_bridge/dvs_events`; `simulation/sensor_dvs.py`; the first frames after the start fire
many events while the renderer's light settles), an IMU (`simulation.sensors.imu`: the vehicle state's
acceleration and turn rate with gravity, a per-run bias and noise; `ImuData` on `sim_bridge/imu` with every
published state) and a GNSS receiver (`simulation.sensors.gnss`: the antenna's position with noise through the
world's projection; `GnssFix` on `sim_bridge/gnss_fix` at `planner_hz`; `simulation/sensor_inertial.py`). The simulator
currently provides ground truth in the contracts those components will use:
`VehicleState`, and `PerceivedObjects` on `sim_bridge/ground_truth_objects`
(at `planner_hz`). The planner receives the map directly. A perception node's
`PerceivedObjects` wired into the sim bridge's optional `objects` input is
drawn in the GUI (boxes coloured by class, with ids). These components will be added as new packages with their own
messages and nodes, and the dataflow will route their outputs where ground truth
is used today ([extending.md](extending.md)).

## 3. Package layout and extension points

```text
src/doraware/
  interfaces/            message types per domain (common, vehicle, map, perception, planning, control, simulation, system) + Arrow codec
  core/                  config, clock, lockstep barrier, plugin registry, geometry, occupancy,
                         trajectory sampling, Dora node runtime (core/node.py)
  planning/
    path_planning/           path planner node + registry.py, plugins/state_lattice (adapter, request policy)
    trajectory_generation/   path -> Trajectory node and algorithms
    trajectory_planning/     trajectory planner node + registry, plugins/path_pipeline, plugins/lane_follow,
                             plugins/e2e (driving policies: observation, policy registry, knn baseline; docs/e2e.md)
    signals/                 turn indicator / hazard light decision node
  control/               controller node + registry.py, gear manager, delay compensation
    plugins/mpc/             LTV-MPC trajectory follower: model, reference, QP, modes
  simulation/            sim bridge node, lockstep coordinator, ground truth, sensor noise, backend contract + registry.py
    traffic/                 NPC vehicles and pedestrians on a world's lane graph (stepped by the sim bridge)
    plugins/godot/           Godot backend: process, protocol, frame conversion
  teleop/                manual driving: teleop node (OperatorInput -> commands), scripted/ operator node
  worlds/                world sources (city models -> simulator worlds) + registry.py, manifest,
                         projection (geo.py), meshing, texture atlases, glTF writer, spawn point checks,
                         photo textures and prop models (textures.py: CC0 downloads into the cache, data/textures.yaml;
                         car models, facade trims and street props built by tools/blender/make_*.py),
                         `doraware world`; plugins/plateau (PLATEAU CityGML, terrain, road heights, decks),
                         plugins/town (a generated city: lane graph, signals, markings, furniture, buildings)
  evaluation/            evaluator node, metrics, judge
    scenarios/               scenario manager node, ScenarioBundle, registry.py, sources: parking, road, city, town,
                             town_parking
    suite/                   runner (`doraware run`), reports, closed-loop regression
  maps/                  map loaders (file formats -> LaneMap) + registry.py, plugins: lanelet2_osm, opendrive, yaml_lanes,
                         traffic_lanes (a generated world's traffic.json)
  recording/             MCAP recorder node, replay (a tool: it uses the simulation and evaluation packages),
                         dataset export (recordings -> samples for learning) and training of e2e policies,
                         helios.py (a run's LiDAR scans by HELIOS++, run as an external process)
  app/                   the app (`doraware`): menu catalog, menu <-> run loop, world preparation from the menu
  cli.py                 `doraware [app] | run | regression | replay | world | drive | dataset`
```

Conventions:

* A Dora node's entry point is the `node.py` of its package (a component such as
  `control/`, or a sub-component such as `planning/trajectory_generation/`),
  referenced from the dataflow as `-m doraware.<package>.node`. Only `node.py` and
  `core/node.py` import Dora. The `NodeRuntime` name is the node id in the dataflow.
* `dataflows/closed_loop.yml` is the base dataflow; variants build on it
  (`extends` / `remove` / `rewire` / `connect`, composed and wiring-checked by the
  runner; inputs of removed nodes that are not rewired are dropped):
  `trajectory_planner.yml`, `manual.yml` and `manual_scripted.yml`. `zenoh.json5` is the transport's
  settings for every run (publishers block instead of dropping, §10).
* A component that hosts several algorithms has a `registry.py` and a
  `plugins/<name>/` directory. The plugin is chosen by a config key, its own
  parameters live under its name in the component's config section, and external
  packages can add plugins through Python entry points (`core/registry.py`).
* Configuration sections follow the packages: `planning`, `control`, `simulation`,
  `evaluation`, `recording`, `teleop`, plus the system-wide `timing` and `vehicle`.

| Extension | Registry / place | Selected by |
|---|---|---|
| path planner | `planning/path_planning/registry.py` | `planning.path_planner.type` |
| map loader (built in: Lanelet2, OpenDRIVE, yaml, traffic = a generated world's lane graph) | `maps/registry.py` | `load_lane_map(path, type)` in a scenario source |
| trajectory-output planner | `planning/trajectory_planning/registry.py` | `planning.trajectory_planner.type` + `--dataflow dataflows/trajectory_planner.yml` |
| controller | `control/registry.py` | `control.controller.type` |
| simulator backend | `simulation/registry.py` | `simulation.backend` |
| scenario source | `evaluation/scenarios/registry.py` | `evaluation.scenario_source` |
| world source (city models; built in: PLATEAU, the generated town) | `worlds/registry.py` | `source:` of a world definition (`data/worlds/*.yaml`) |
| operator input device (keyboard, joystick, script) | any node publishing `OperatorInput` | dataflow (`teleop/operator_input`) |
| new component (perception, localization, ...) | `src/doraware/<component>/`, `interfaces/<domain>.py` | dataflow |

Step-by-step instructions and code skeletons are in [extending.md](extending.md).

## 4. Messages

The messages are defined in `src/doraware/interfaces/`, with one module per
domain, and are transported as typed Arrow structs (`interfaces/codec.py`).
The schema is derived from the dataclass annotations, and the metadata carries
`schema` and `schema_version`.

| Message | Key fields |
|---|---|
| `Header` | `stamp` [ns], `frame_id`, `sequence_id`, `clock` (`SIM`/`WALL`) |
| `VehicleState` | pose (base_link in map; `position.z` the height of the rear axle point on the ground and the orientation's pitch the grade (REP 103: a positive pitch is nose down, so uphill is negative), both 0 without a world ground), twist/accel (base_link frame; on a grade the simulator reports the horizontal motion in the yaw-only frame, an error of 1 - cos(pitch), 0.2 % at 6 %), `steering_angle` (front-wheel equivalent), `gear` |
| `Trajectory` | `start_time` [ns], `time_step` [s], `valid_until` [ns], per point: x, y, yaw, signed `longitudinal_velocity`, `longitudinal_acceleration`, `curvature`, `front_wheel_angle`, `gear` |
| `ControlCommand` | `target_acceleration` [m/s², signed along base_link x], `target_steering_angle` [rad, front wheel], `gear_request`, `valid_until`, `emergency_stop` |
| `ControlDebug` | MPC mode, solver status/time/iterations/cost, tracking errors, predicted trajectory (mode `manual` from the teleop node) |
| `OperatorInput` | a human driver's controls, device independent: `steering` [-1, 1] (+left, 1 = full lock), `accelerator` / `brake` [0, 1], `gear` (selector, `NONE` = keep), `turn_indicator`, `hazard_lights`, `active` (an operator is in control), `device` |
| `VehicleSignalCommand` | `turn_indicator` (`TurnIndicator`: `OFF`/`LEFT`/`RIGHT`), `hazard_lights` |
| `VehicleSignalStatus` | active `turn_indicator` / `hazard_lights`, instantaneous `left_lamp_on` / `right_lamp_on` |
| `TrafficLights` | the state (`TrafficLightState`: unknown, green, yellow, red) of the light governing each stop line, keyed by the `LaneMap` lane id ending at it; the simulator publishes ground truth on `sim_bridge/traffic_lights` at `planner_hz` (empty without a world with signals), so traffic light recognition can replace it |
| `CameraImage` (`sensing`) | a camera frame: JPEG bytes, size, horizontal field of view, the camera's map pose at the stamp (frame `camera`), the lens' `distortion` [k1, k2, p1, p2, k3] (Brown-Conrady; focal length `width / 2 / tan(fov / 2)`, principal point at the centre); a depth image (`encoding` `depth16_cm_zlib`: per pixel the distance along the optical axis in cm, little-endian uint16, zlib; 0 = nothing within 655.35 m; `sensing.depth_m` decodes it to metres); a segmentation image (`encoding` `label8_zlib`: per pixel its `SemanticClass` as uint8, zlib; `sensing.labels`); an instance image (`instance16_zlib`: per pixel the object's instance number, uint16: traffic object k + 1, `INSTANCE_ACTOR` + actor id, `INSTANCE_EGO`, 0 otherwise; `sensing.instances`); a flow image (`flow2_f16_zlib`: per pixel the backward optical flow [px], two float16; `sensing.flow_px`) |
| `PointCloud` (`sensing`) | a LiDAR scan: points in the sensor frame (`lidar`: x forward, y left, z up; float32), `ring` (beam), `label` (`PointLabel`: what a simulated ray hit; UNKNOWN from a real sensor or a simulated weather false return), the sensor's map pose at the stamp |
| `RadarScan` (`sensing`) | a radar scan: detections in polar form in the sensor frame (`radar`): `range`, `azimuth` (+ left), `elevation`, `range_rate` (radial, negative = closing; float32), `label` (`PointLabel`), the sensor's map pose at the stamp; no ground returns, RCS, multipath or ghosts |
| `DvsEvents` (`sensing`) | an event camera's events since its previous frame (frame `camera`): per event the pixel `x`, `y` (uint16) and `polarity` (+1 brighter, -1 darker by the contrast threshold; n thresholds give n events), the image size; all at the frame's stamp |
| `ImuData` (`sensing`) | an inertial measurement (frame `imu`: base_link axes): the specific force [m/s²] (acceleration minus gravity: +9.81 up at rest) and the angular velocity [rad/s] |
| `GnssFix` (`sensing`) | a position fix (frame `gnss`: the antenna): latitude / longitude [deg] (GRS80 / JGD2011, the world's projection), altitude [m] on the world's height datum, horizontal / vertical 1-sigma [m] |
| `PerceivedObjects` | per object (parallel arrays): `object_id` (stable while tracked, −1 = untracked), `classification` (`ObjectClass`) + probability, existence probability, box centre / yaw / size, velocity and yaw rate in map |
| `VehicleParameters` | Autoware VehicleInfo geometry + mass, CoG, yaw inertia, friction, actuator limits |
| `OccupancyGrid` | row-major `data[iy*width+ix]`, resolution, origin |
| `LaneMap` | format-agnostic vectorized lanes: per lane id and speed limit; per centreline sample the lane index, centre and left/right boundary points; lane relations (successor, left/right neighbour, the opposite lane beside it across the centre line) |
| `Route` | lane ids to drive, start lane to goal lane |
| `PlanningRequest` | start, goal (`Pose2D`), occupancy grid, vehicle, opaque `planner_config` JSON, and (on roads) `lanes` and `route` |
| `PlanningResult` | `status` (`PlanningStatus`), message, planning time, `GeometricPath` (x, y, yaw, curvature, gear) |
| `SimulationScene` | map bounds, obstacle boxes, initial pose, goal pose (for display; equal to the start = no goal), vehicle, scripted actors (id, `ObjectClass`, box size, timed waypoints; linear interpolation by sim time), `world` (name of a prepared world, "" = none), traffic on the world's lane graph (`traffic_vehicles`, `traffic_pedestrians`, `traffic_seed`; 0 = none; reactive, unlike actors; `traffic_street_parked` cars parked at the kerb of two-lane streets among it; `traffic_lot_walk` the share of the times a pedestrian takes a walkway through a parking lot, 0 = nobody) |
| `SimulationStatus` | state (`STOPPED`: the simulator's user closed it), step count, physics dt, collision count/objects, command timeouts, longest lockstep wait (wall), `ground_misses` (steps on which an axle found no world ground; any fails the run) |
| `Diagnostics` | node, level, message, JSON values |
| `ScenarioDone` | outcome, passed, JSON summary |

Rules:

* Planner-specific data (arc length, primitives, gear-change count, search
  statistics) never enters `Trajectory`; at most it goes into
  `PlanningResult.details` (diagnostics only).
* `Trajectory.gear` makes the direction explicit, also at standstill (signed
  velocity is ambiguous when v = 0).
* `Trajectory` point *i* is valid at `start_time + i * time_step`. Consumers
  query it by sim time (`doraware.core.trajectory.sample`), never by index.
* After the last point a trajectory may only be held if that point is
  stationary.
* Vehicle signals follow the same split as the gear: a request
  (`VehicleSignalCommand`) and what the vehicle actually does
  (`VehicleSignalStatus`). A command is the complete desired state (there is
  no "keep" value), so it is idempotent. The vehicle latches it, so it is
  published at a fixed rate. Turn indicator and hazard lights are independent
  requests. Hazard lights take priority on the lamps, and the requested
  indicator resumes after them. The vehicle does the flashing; publishers
  never toggle lamps. Signals never affect motion.
* `OperatorInput` describes the controls, not the vehicle's response: the
  teleop node maps them with the vehicle's limits (accelerator along the
  engaged gear, brake against it and winning over the accelerator, coasting
  with neither; commands rate limited by `max_jerk` and `max_steer_rate` like
  any command source; a shift is done with no acceleration commanded, because
  the sign's meaning flips with the gear: while the selector differs from the
  engaged gear the vehicle is never propelled (brake / coasting only), at a
  standstill the command ramps to zero, stays zero for the acceleration
  actuator's dead time plus what its output needs beyond the shift time to settle
  (`acceleration_dead_time + max(7 * acceleration_time_constant + largest request /
  jerk_limit - gear_shift_time, 0)`, actuator values of `vehicle.actuator`, the largest
  request being the vehicle's maximum acceleration / deceleration or the driver's
  no-operator / coasting deceleration; a null jerk limit counts as none, a value <= 0 is an error at start-up; so no delayed or lagging request
  of the old gear acts in the new one) and then the gear is requested; moving the
  selector back cancels a requested shift), so input devices never need vehicle
  parameters. Consequence of the jerk limit, by contract: when the selector is moved
  away from the engaged gear while accelerating, the propulsion command does not
  drop to zero at once but ramps out, strictly decreasing, within
  `max_acceleration / max_jerk` (0.5 s for the default vehicle); it never grows
  (unit-tested, and checked in the GUI with real key presses). Like
  commands, it is a complete state per message. A stale (`teleop.driver.input_timeout`)
  or inactive input brakes the vehicle to a standstill.

## 5. Frames, units and time

* SI units, angles in rad, yaw wrapped to [-π, π).
* `map`: x east, y north, z up, yaw CCW about +z.
* `base_link`: **rear axle center** on the ground, x forward, y left, z up. In a
  world with a ground, `z` is the ground height under the rear axle (relative to the
  world's `origin_height`) and base_link is pitched with the grade; elsewhere it is 0.
  All vehicle poses (planner start/goal, path, trajectory, vehicle state) are
  base_link poses. The simulator body origin is placed at the rear axle; the
  center of gravity is at `cog_x` ahead of it. Velocities reported by the
  simulator are those of the rear-axle point (not the CoG):
  `v_ra = v_cog + ω × (r_ra − r_cog)`.
* Steering angle: equivalent bicycle front-wheel angle, + = left (CCW).
  The simulator maps it to Ackermann left/right wheel angles:
  `tan δ_{l,r} = L / (L / tan δ ∓ T/2)`.
* Godot frame (Y up): `X_g = x`, `Y_g = z`, `Z_g = −y`; rotation about +Y_g
  equals map yaw. Vehicle local axes in Godot: +X forward, +Y up, −Z left.
  The conversion lives only in `doraware/simulation/plugins/godot/frame.py`
  (unit-tested); the Godot side never sees map coordinates.
* Time: `int` nanoseconds. `ClockDomain.SIM` starts at 0 for every scenario
  and is advanced only by physics steps (`step * physics_dt`). Wall time is
  used only for latency / compute-time diagnostics and timeouts.

## 6. Deterministic lockstep (simulation coordination)

Rates are independent (`configs/default.yaml: timing`): physics (100 Hz),
controller (50 Hz), trajectory publication (10 Hz), state publication,
visualization. All of them are defined on the **sim clock**. The sim bridge
is the only clock source.

1. `sim_bridge` publishes `VehicleState(t)` at every state tick and at every
   controller/planner tick.
2. `trajectory_generator` publishes `Trajectory` stamped `t` when `t` is a
   planner tick (`t = k / planner_hz`). At `t = 0` it waits for the
   `PlanningResult` first (planning time is not sim time: the plan is
   available at t = 0 deterministically).
3. `controller`, on `VehicleState(t)` with `t` a controller tick, waits until
   it holds the trajectory of the latest planner tick `≤ t` (barrier), then
   publishes `ControlCommand` stamped `t`. `signal_decider` does the same on
   planner ticks and publishes `VehicleSignalCommand` stamped `t`.
4. `sim_bridge` steps Godot only after the command for the current controller
   tick (and, on planner ticks, the signal command, if a signal source is wired
   in the dataflow) has arrived, applies it at `t` and advances physics to the
   next tick.

Because each consumer waits for the producer's message of the same sim time,
the result does not depend on host load or rendering frame rate. Every
barrier has a wall-clock liveness timeout (`lockstep_wall_timeout`, 30 s). While
a node waits, sim time is paused, so a late message cannot change results; waits
longer than `lockstep_stall_warning` (2 s) are only reported (warning diagnostics,
`SimulationStatus.max_lockstep_wait`). When the timeout fires, the producer is
declared dead: the node proceeds with what it has and reports a `Diagnostics` error (fault
injection tests use this: a silent planner → expired trajectory → safe stop;
a silent controller → expired command → simulator emergency braking).

Execution order inside one controller period: command(t) applied → physics
steps t → t + Δ (n = physics_hz / controller_hz steps) → state(t + Δ).

## 7. Simulator backend and the Godot protocol

The sim bridge drives the simulator through the `SimulatorBackend` contract
(`simulation/backend.py`): `reset(scene, seed, traffic)`, `step(n, command, signals, traffic)`
and the GUI-only `send_viz` / `screenshot`, plus `closed_by_user()` and
`close()`, all in interface types and the map frame. `traffic` is the scene's
traffic (below): its models at a reset (`TrafficAgents`) and its poses at the end
of each step (`TrafficFrame`). A step returns a `SimFrame`
(`VehicleState`, `VehicleSignalStatus`, contacts, `ground_misses`, and the
keyboard's `operator` controls when `simulation.keyboard_operator` is set). The Godot backend (`simulation/plugins/godot/`) implements it with
the protocol below; `frame.py` is the only place where the map and Godot
frames meet.

TCP, the bridge listens, Godot connects (`--port` user argument).
Newline-delimited JSON, one request → at most one reply. All coordinates are
in the **Godot frame** (see §5), rear-axle reference.

| Request | Reply |
|---|---|
| `{"type":"reset","physics_hz":100,"seed":0,"vehicle":{…VehicleParameters…},"actuator":{…},"scene":{"bounds":[xmin,xmax,zmin,zmax],"obstacles":[{"x","z","rot_y","length","width","height"}],"goal":{"x","z","rot_y"}},"initial":{"x","z","rot_y"}}` | `state` |
| `{"type":"step","n":2,"command":{"accel","steer","gear","emergency","signals":{"turn_indicator","hazard_lights"}},"traffic":{"v":[…],"p":[…],"signals":{…}}}` | `state` after n physics steps |
| `{"type":"viz","planned":[[x,z],…],"predicted":[[x,z],…],"path":[[x,z],…],"path_gear":[…],"info":{…}}` | none |
| `{"type":"screenshot","path":"…","camera":0}` | none |
| `{"type":"quit"}` | none (Godot exits) |

A `step` may carry `"sense": true` (the sim bridge asks for a scan at its planner ticks when
`simulation.sensors.lidar.enabled`; the `reset` then carries `lidar`: `channels`, `fov_up`,
`fov_down`, `azimuth_step`, `range`, `mount`): its `state` has `lidar`: `{n, xyz, label, ring,
pose}`, base64 little-endian float32 `x, y, z` triples in the sensor frame and uint8 labels and
rings, and the sensor pose `[x, y, z, rot_y]` (Godot frame). The scan is instantaneous at the end
of the step (`scripts/sim/lidar.gd`: one ray per beam and azimuth against the walls, obstacles,
actors, traffic and the world's ground, else the level plane; seeded range noise and dropout, no
motion distortion). With a `radar` in the reset (`fov_azimuth`, `fov_elevation`, `azimuth_step`,
`elevation_rows`, `range`, `mount`, the noise keys), the state has `radar`: `{n, range, azimuth,
elevation, range_rate, label, pose}` (base64 float32 / uint8; `scripts/sim/radar.gd`: a fan of rays
against the same bodies but the ground; the range rate from the hit body's velocity, scripted actors
from their script and the traffic from its chunk's linear motion, minus the sensor's own velocity).
With a `camera` in the reset (`width`, `height`, `fov_deg`, `mount`, `quality`, `auto_exposure`; GUI only, a
headless reset with one fails), the state has `camera`: `{jpeg, width, height, fov, pose}` (with `depth` in the reset's camera also `depth`: gzipped big-endian 16-bit cm codes; with `segmentation`
`segmentation`: gzipped RGB bytes, red the class, green and blue the instance). The
step arms the camera (`gui/sensor_camera.gd`), which is placed at the body's pose after the physics
step and drawn with that frame; the reply waits for that frame's draw
(`RenderingServer.frame_post_draw`; after 200 ticks without one, e.g. a hidden window, it goes without
the frame) and reads it: the frame shows the scene at the end of the step; the sim bridge adds the
camera's lens, shutter, glass (dirt, rain drops, flare: `simulation/sensor_optics.py`) and pixel noise (`noise_std`, `shot_noise`, `low_light_gain`: `simulation/sensor_noise.py`), all seeded, before publishing it.
Overlays (paths, markers, LiDAR points, radar detections) are on visual layer 2, which the camera does not see.

`state`: `{"type":"state","step","time","x","z","rot_y","y","pitch","ground_misses","v_local":[vx,vy,vz],"ang_vel_y","accel_local":[ax,ay,az],"steer","accel_actual","gear","turn_indicator","hazard_lights","left_lamp_on","right_lamp_on","contacts","contact_names":[…],"step_wall_time"}`
(`v_local`, `accel_local`: rear-axle point in vehicle local axes; `y`: height of the
rear axle point, `pitch`: nose-up grade angle, `ground_misses`: steps on which an axle
found no ground within reach; 0, 0, 0 without a world ground). A reset whose world
cannot be built (unreadable ground, no ground under the start, obstacles or actors in a world with a
ground: they do not follow it yet) replies with `error`
and the client raises: the run fails instead of running in a different scene.

Details fixed by the implementation (`simulator/godot`, `doraware.simulation.plugins.godot.client`):

* `gear` (command and state) is the integer `Gear` value (0 = keep current gear).
  `reset.initial` may carry an optional `gear` (default `PARK`).
* `signals` is optional. When present it is latched before the steps; when
  absent the latched signals are kept. A `reset` switches all signals off.
  `turn_indicator` is the integer `TurnIndicator` value (an invalid value is
  treated as `OFF`). The lamp fields report the lamp outputs during the last
  physics step.
* `contacts` is the cumulative number of new contacts (Jolt `body_entered`) with
  obstacle, actor and world bodies; `contact_names` the unique names (`obstacle_<i>`,
  index in the `obstacles` list, `actor_<id>`, or `building` for the walls of a
  world) in order of first contact.
* `reset.scene.world` (optional, a scene with a world): `layers` (`kind`, absolute
  `file` of a GLB in the Godot frame; loaded by the GUI only), `ground` (absolute
  path of the world's ground triangles, float32 in the Godot frame, or ""), `walls`
  (`{points: [[x, z], …], bottom: [y, …], top: [y, …], closed}`: building footprints
  from below their base to their top, and the open deck barriers; static walls in
  the physics), `attribution` (shown by the GUI), `estimated` (the world has
  estimated heights: the GUI says so with the credits), `name`, `title`. `reset.scene.goal` is omitted when the goal equals the
  start (free driving).
* `reset.keyboard_operator` (GUI only): the GUI's keyboard reports the operator's
  controls in every `state` as `operator`: `{steering, accelerator, brake, gear,
  turn_indicator, hazard_lights, active, device}` (`OperatorInput`; the sim
  bridge publishes it on `operator_input`). It never affects the simulation.
* When the GUI window is closed, Godot exits normally; the bridge asks the
  backend (`closed_by_user()`: exit code 0) and then publishes a `SimulationStatus`
  with state `STOPPED`, and the evaluator ends the run. Any other loss of the
  simulator (a crash, a kill) fails the bridge, and the evaluator ends the run as
  `aborted` when its `vehicle_state` input closes.
* **App menu** (GUI only, `gui/menu.gd`; `doraware.app.main`): with `--menu=<catalog.json>
  --choice=<choice.json>` (and `--status=<status.json>`) but no `--port`, Godot shows only the
  menu (no simulation). The catalog lists the worlds (`name`, `title`, `prepared`, `spawns`,
  `generated`: made on this computer without a download, the dataset, its terms and URL,
  `attribution`) and the scenarios (`id`, `source`, `title`,
  `config`). The menu writes one choice and closes: `{"action": "drive", "world", "spawn"}`,
  `{"action": "watch", "scenario", "config"}`; `{"action": "prepare", "world"}` keeps it open,
  and it shows the app's `status.json` (`{"world", "state": running | done | failed, "log"}`)
  until the world is prepared (the catalog is rewritten). A run started by the app gets the
  same files (`simulation.godot.menu` / `choice`): Esc opens the menu over the run (the keyboard
  operator reports `active: false` meanwhile, so the teleop node brakes to a stop), a choice
  there (including `{"action": "menu"}`) quits Godot normally, which ends the run as a closed
  window does (a drive `ended_by_operator`, a scenario `aborted`, "stopped by its user": the run did
  not finish, and its record says why); closing the window writes `{"action": "quit"}`. Choices are
  written atomically (`.part`, renamed); `prepare` carries a `request` id that the status echoes.
  The app exits with 1 if the menu or a preparation failed or a run failed on its own (not one the
  user ended).
* `reset.scene.actors` lists the scripted actors (`id`, `cls`, box size,
  `waypoints: [[t, x, z, rot_y], …]`); `state.actors` reports `[[id, x, z, rot_y], …]`
  (float32 node transforms) for tests.
* **Traffic** (a scene with `traffic_vehicles` / `traffic_pedestrians`; `simulation/traffic`,
  `scripts/sim/traffic.gd`): the sim bridge owns the traffic model and steps it before each
  chunk, seeing the ego vehicle at the chunk's start; the simulator only moves its kinematic
  bodies. `reset.scene.traffic`: `vehicles` (`{id, kind, cls, length, width, height, color}`),
  `pedestrians` (`{id, height, look}`) and their first poses; every `step` carries `traffic`
  with the poses at the end of its `n` steps: `v` rows `[x, z, rot_y, speed, lights, y]` (lights:
  bit 0 brake, bits 1-2 indicator 1 left / 2 right / 3 hazards; `y`: the road under it, 0 but on
  a city model's lane graph with heights), `p` rows `[x, z, rot_y, speed, y]` (`y`:
  the ground under a pedestrian, e.g. a raised sidewalk; below -10 m: aboard a bus or inside a
  building, the body moved there at once and not drawn), and `signals` (`{group: [vehicle,
  pedestrian]}` states, only when they changed; the GUI lights the lamps). Bodies move linearly
  to those poses within the step (before Jolt integrates it, like the actors); a contact with
  the ego vehicle is a collision (`npc_<kind>_<id>`, `pedestrian_<id>`). In a world with a
  ground the traffic stands on it by those heights (obstacles and actors do not yet: refused).
* `reset.scene.environment` (GUI only, `simulation.environment`): `time_of_day` (day, evening,
  night) and `weather` (clear, cloudy, rain, fog) of a city world's look; the GUI and the camera only.
* `reset.scene.world.furniture` (GUI only): street trees `[x, z, kind, scale, rot_y]`, lights
  `[x, z, rot_y]`, signal heads `{group, kind: vehicle | pedestrian, x, y, z, rot_y, pole:
  [x, z]}`, utility poles `[x, z, rot_y]` and their wires `[i, j]` (indices into the poles) of
  the world's `furniture` file; the trunks and poles are walls of the world.
* `state` additionally carries `shifting` (gear engagement in progress) and
  `gear_refusals` (cumulative gear requests refused because the car was moving).
* `viz` (GUI only) updates the overlays: `planned` (trajectory window),
  `predicted` (controller prediction), and, only when it changed, `path` (the
  planned geometric path) with `path_gear` (Gear per point), `objects`
  (perceived objects, when wired) and `lanes` (the lane map; drawn when the scene has no world,
  `[M]` toggles it). `info` holds HUD
  values (scenario, planning status, controller mode and solver, tracking
  errors, command, emergency).
* `screenshot` (GUI only) queues a PNG of a rendered frame from camera 0 top,
  1 chase, 2 free or 3 overview (`simulation.screenshot_times` /
  `screenshot_cameras`); `hud` false (`screenshot_hud`) leaves out the HUD and the overlays;
  `pose` [X, Y, Z, rot_y, rot_x] (Godot frame; `simulation.screenshot_pose` [x, y, z, yaw_deg,
  pitch_deg] in the map frame, for the free camera) puts the free camera there first (and waits 45
  frames: after such a jump the global illumination (SDFGI) is black until it converges).
* The Godot scripts are split into `scripts/sim/` (vehicle, actuators, tires:
  deterministic physics) and `scripts/gui/` (world, car model, overlays, HUD, app menu,
  cameras). The GUI only reads the simulation, so GUI and headless runs are
  bit-identical (integration and e2e tests).
* Godot runs with `--fixed-fps <physics_hz>` (no real-time sync). Headless, the
  physics tick blocks until the next request; in GUI mode a tick without a
  pending step deactivates the physics server so the window keeps rendering.
  Exactly one physics step is executed per requested step in both modes.

## 8. Vehicle physics (Godot)

* `RigidBody3D` chassis (Jolt), mass, yaw inertia and custom center of mass
  from `VehicleParameters`; planar motion (linear Y and angular X/Z locked,
  gravity handled analytically through static axle loads). In a world with a ground
  linear Y is free and set each step: rays under the rear and front axles find the
  ground (`scripts/sim/world_ground.gd`, its own collision layer, looked for from 1 m
  above to 4 m below the axle), the vertical velocity makes the step end at the rear
  axle's ground height, and the grade adds `-m g sin(pitch)` along the body, inside
  the implicit tire/brake solve so the parking lock and the brakes hold against it.
  There is no roll, suspension or airborne motion. The start is the lowest ground
  under the rear axle. Without a ground none of this runs (results are unchanged).
* Four wheels at the axle corners. Each wheel produces a tire force applied
  at its contact point: lateral force from the slip angle (linear cornering
  stiffness, low-speed regularised and limited to never reverse the wheel's
  lateral velocity within one step), longitudinal drive/brake force, and the
  pair is limited by the friction circle `μ F_z`.
* Front wheels steered with Ackermann geometry from the actuator's bicycle
  angle.
* Powertrain/brake: actuator acceleration `a` → force `m a` along the body x
  axis. In `DRIVE` propulsion acts forward, in `REVERSE` backward; a request
  against the gear direction is braking, which opposes the motion and holds
  the car at standstill (never pushes it the other way). `PARK` holds.
  Gear changes are executed only below `gear_shift_max_speed` and take
  `gear_shift_time`.
* Signal lamps: a latched turn indicator / hazard light state and a flasher at
  `vehicle.actuator.flasher_frequency` (50 % duty, counted in physics steps). A change
  of the active function restarts the flasher with the lamps on. Hazard lights
  flash both sides; otherwise only the indicated side flashes.
* Actuators: dead time (FIFO), first-order lag, rate/jerk limits, angle and
  acceleration limits, optional Gaussian noise (seeded).
* Actors (scripted traffic participants) are kinematic boxes (`scripts/sim/actor.gd`)
  moved to their scripted pose at the end of each physics step, before Jolt
  integrates; the motion model is the one of `doraware.simulation.actors`
  (an integration test compares them at every step). Contacts with them count as
  collisions. The ground truth (`ground_truth_objects`) includes them with their
  velocities (ids `1_000_000 + actor id`).
* Traffic (NPC vehicles and pedestrians, `scripts/sim/traffic.gd`) are kinematic boxes
  moved like the actors, to the poses the sim bridge sends with each step
  (`simulation/traffic/model.py`: IDM car following, signals, junction priorities,
  lane changes; pedestrians on walkways and crosswalks). Contacts with them count as
  collisions; the ground truth includes them (ids `2_000_000 + k`, vehicles then
  pedestrians). The model is deterministic: the same seed, network and ego motion give
  the same traffic (unit tests check its safety invariants: no overlapping vehicles,
  no vehicle touching a pedestrian, no red light run).
* A world's building footprints and deck barriers are static walls
  (`scripts/sim/world_walls.gd`, building walls from 1 m below the base to the top,
  at least 3 m; one concave shape built once per reset, deterministic); contacts
  count as collisions. The world's meshes are display only; its ground is
  `ground.bin` ([worlds.md](worlds.md)).
* Obstacles are static boxes built from the planner's occupancy grid (merged
  occupied cells), so the simulated world and the planner's map coincide
  exactly. Contacts are counted from the physics engine; the evaluator
  additionally checks the actual footprint against the grid.

## 9. Configuration

`configs/default.yaml` holds all tunables, in one section per package:

| Section | Content |
|---|---|
| `timing` | rates on the sim clock, trajectory/command validity, lockstep timeouts, real-time pacing |
| `vehicle` | dynamics and limits; `vehicle.actuator`: actuator behaviour (emulated by the simulator, compensated by the controller), flasher |
| `planning` | `planner` (`type` + per-plugin sections), `trajectory_generation`, `signals` |
| `control` | `controller` (`type` + per-plugin sections) |
| `teleop` | manual driving: `driver` (pedal / coasting / no-operator behaviour), `script` (scripted operator) |
| `simulation` | `backend` + per-backend sections, GUI screenshots, `keyboard_operator` |
| `evaluation` | acceptance criteria, terminal conditions, `scenario_source` |
| `recording`, `fault_injection` | MCAP on/off; failures injected by tests |

The top-level `dataflow` key names the dataflow a run uses. A setup is a YAML overlay
on the defaults (`configs/road.yaml`: road scenarios, the `trajectory_planner` dataflow
with the `lane_follow` plugin; `configs/drive.yaml`: manual driving in a world), selected
with `doraware run --config`. World definitions are not configuration: they are data
references in `data/worlds/` (worlds.md).
Nodes read the file named by `$DORAWARE_CONFIG`; runs overlay dotted overrides
(`--set timing.controller_hz=20`), and unknown keys are an error. Scenario-specific
data (vehicle geometry, map, start, goal, planner overrides) comes from the
scenario, not the config.

## 10. Recording and replay

The runner appends the recorder node to the dataflow and subscribes it to every output of every node, so new
components are recorded without configuration. It writes MCAP: topic = output name (`<node>_<output>` when
several nodes share the name, e.g. `controller_diagnostics`), schema name = message class,
encoding JSON with a JSON-Schema derived from the same dataclass as the Arrow schema, log time = header stamp
(sim clock). Lost messages are reported, never hidden: per topic the header sequence ids that never arrived
are logged and written to `recording_gaps.json`, which the runner adds to `result.json` (`recording_gaps`).
The runner sets `DORA_ZENOH_CONFIG_OVERLAY` to `dataflows/zenoh.json5` (unless it is set): zenoh's default
congestion control drops a put whose transmit queue stays full for about a millisecond, which under load lost
large sensor payloads; publishers block instead. Replay (`doraware.recording.replay`) distinguishes **state playback** (recorded VehicleState →
offline metrics/plots, no physics) from **command re-simulation** (recorded ControlCommand → a fresh
simulator backend with the recorded scene, actuator config and seed, together with the recorded VehicleSignalCommand;
vehicle states and signal states are verified bit-identical to the recording).

## 11. Lifecycle, shutdown, restart and reset

* **Start:** all nodes start with the dataflow; the scenario manager publishes scene / request / info and
  stays alive (heartbeat) until `scenario_done`.
* **Graceful shutdown:** the evaluator publishes `scenario_done` → the bridge quits Godot (`quit`, then kill
  on timeout) and exits → downstream inputs close → every node leaves its event loop (`STOP`).
* **Timeouts:** every lockstep barrier has a wall-clock timeout with a diagnostic; trajectories and
  commands carry `valid_until` (sim time) and expire → controller safe stop / simulator emergency braking.
* **Restart:** the planner runs with Dora `restart_policy: on-failure` (`max_restarts: 2`). Dora does not
  redeliver inputs to a restarted node, so the restarted planner announces itself (`diagnostics`,
  `restarted: true`) and the scenario manager re-sends the outstanding request (e2e test with
  `fault_injection.planner_crash_once`).
* **Reset:** the simulator protocol `reset` rebuilds vehicle and scene deterministically (tested with
  repeated resets in one process); each closed-loop run is a fresh dataflow, so node state never leaks
  between scenarios.

## 12. Design decisions from closed-loop evaluation

* **Steering control margin.** The scenario's `max_steer_angle` is the planner's limit and is sent to the
  planner unchanged. The planner draws arcs at exactly that limit, so a tracking controller would have no
  authority left to correct a heading error on such an arc: the steering actuator's lag at a full-lock
  reversal (τ = 50 ms, rate limit) produced an unrecoverable heading deficit of ~0.03 rad and 12 cm lateral
  error in B1, although the Godot car's steady-state curvature equals the kinematic one within 0.3 %.
  The physical actuator limit (and the MPC's steering bound) is therefore `max_steer_angle +
  vehicle.steering_control_margin` (0.05 rad). Result on B1: lateral error 12.3 cm → 1.4 cm.
* **Planner wall-clock limit.** The planner's deterministic budget is its node-expansion limit (product
  spec). Its wall-clock limit (default 20 s) made results depend on host load when many closed loops ran in
  parallel; `planning.path_planner.state_lattice.base_config.max_planning_time` raises it to 120 s (the same knob as the upstream
  `run_tests.py --time-limit`). Scenario overrides still take precedence; the original `max_time`
  expectations are still checked.
* **Dora idle stop.** Dora 1.1 stops a dataflow after ~120 s without traffic; the scenario manager has a 5 s
  timer heartbeat so long plans do not end the run.
* **Shared-memory lifetime.** A Dora sender must stay alive until receivers map large (SHM) messages; the
  scenario manager therefore lives until `scenario_done`.
* **Goal-accuracy budget allocation.** The system requirement (0.10 m / 2.0°, measured on the simulated
  car) cannot be met if the planner may itself end 0.10 m / 2.0° from the goal — in the first full random run
  six scenes failed exactly that way (plan end error = tolerance, controller error vs. the plan end
  0.5–2.8 cm / 0.2–1.9°). The planner's terminal tolerance is therefore configured to 0.05 m / 1.0°
  (`planning.path_planner.state_lattice.base_config`), leaving 0.05 m / 1.0° for tracking. Acceptance thresholds are unchanged;
  scenarios with their own tolerance settings (L-*) keep them and are judged with the documented rule in
  testing.md. The upstream planner test-suite is still run with upstream defaults.
  **Accuracy fallback:** a tighter tolerance can make a scene unsolvable within the planner's budget (N-030:
  NO_PATH after 200k expansions at 1°, solved in 20 s at the default 2°). The planner node therefore re-plans
  once with the planner's default tolerance when the tight attempt ran out of budget (timeout /
  max_expansions) — never after a proof (unreachable, start/goal in collision, invalid input) or an
  exhausted search space. Planning capability is thus never below the upstream defaults; the result records
  `tolerance_fallback` and the summed planning time.
* **Signal policy.** The signal decision uses only the executable `Trajectory`, so it works for any planner,
  including future planners that output trajectories directly. Two policies exist
  (`planning.signals.policy`). `maneuver_hazard` is the default for the current low-speed parking use: hazard
  lights for the whole manoeuvre (also while standing at a cusp or before departure), off once nothing moves
  any more, and no turn indicator. `turn_indicators` is for driving among traffic: it indicates the side the
  vehicle is about to move to (end of the upcoming motion within `lookahead_distance`, with hysteresis), and
  hazard lights are used only when there is no plan to follow. In both policies the hazard lights are on
  while the newest trajectory is empty (planning failed) or has expired (pipeline silent). When a behaviour
  or mission layer exists, the policy should come from the current manoeuvre instead of configuration.
* **Random-scene rejections** are accepted only as upstream's spec accepts them (`no_path` /
  `max_expansions` within the budget, and only where the spec allows a rejection); a wall-clock timeout is
  a failure.
* **Final stop-point generation.** When the plan ends short of / past the goal on the same line (longitudinal
  residual only), the trajectory generator moves the final stop onto the goal's projection (truncate, or
  extend along the final curvature after an exact footprint check with the planner's 0.1 m margin).
