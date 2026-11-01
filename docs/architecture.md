# Architecture

This document is the design reference of the Dora + Godot + MPC closed-loop
autonomous driving framework. It defines the components, their message
contracts, frames/units/time, the deterministic stepping scheme and the
simulator protocol. Implementation details of the MPC are in
[`mpc.md`](mpc.md), test strategy in [`test_plan.md`](test_plan.md).

## 1. Components and data flow

```text
 scenario_manager ──scene──────────────────────────────────────────────┐
        │  └──planning_request──► planner ──planning_result──┐         │
        │                                                     ▼         ▼
        │                         trajectory_generator ◄── vehicle_state ── sim_bridge ◄──TCP──► Godot
        │                                │ trajectory            ▲   │          ▲              (physics,
        │                                ▼                       │   │          │               actuators,
        │                            controller (MPC) ──control_command──────────┘              collisions,
        │                                │ control_debug         │   └─sim_status              viz)
        └──scenario_info──► evaluator ◄──┴───────────────────────┘
                               │ scenario_done ──► sim_bridge (shutdown)
                  recorder (MCAP) ◄── all topics
```

| Node | Package | Responsibility | Knows about |
|---|---|---|---|
| `scenario_manager` | `doraware.evaluation.scenarios` | Converts a test scenario into a `SimulationScene` (simulator), a `PlanningRequest` (planner) and the expected behaviour (evaluator). | the planner repository's `scenarios.py` (evaluation side only) |
| `planner` | `doraware.planning` | Runs a planner on a `PlanningRequest`, returns a `PlanningResult` with a planner-agnostic `GeometricPath`. | the State Lattice planner (adapter) |
| `trajectory_generator` | `doraware.trajectory` | `GeometricPath` → time-parameterised profile (speed/jerk/steer-rate limits, stops at cusps) → fixed-step `Trajectory` windows at `planner_hz`; collision revalidation. | `GeometricPath`, `OccupancyGrid` |
| `controller` | `doraware.control` | LTV-MPC tracking of the `Trajectory` at `controller_hz`; gear management; safe fallback. Outputs `ControlCommand` (acceleration, front-wheel angle, gear). | `Trajectory`, `VehicleState` |
| `sim_bridge` | `doraware.simulation` | Simulation coordinator: owns sim time, steps Godot in lockstep, converts frames, publishes `VehicleState` / `SimulationStatus`. | `SimulationScene`, `ControlCommand` |
| Godot | `simulator/godot` | Rigid-body vehicle physics (Jolt), tire forces, actuator dynamics, gear logic, collisions, visualization (GUI) | its TCP protocol only |
| `evaluator` | `doraware.evaluation` | Online metrics, terminal conditions, pass/fail, result JSON. Never in the control path. | all messages |
| `recorder` | `doraware.evaluation.recorder` | Writes every topic to MCAP (JSON encoding, JSON-Schema channels). Off the control path. | all messages |

Algorithms live in plain Python modules without any Dora import; the
`doraware.nodes.*` modules are thin Dora adapters (decode → call → encode).
All algorithms are therefore unit-testable without middleware.

## 2. Messages

Defined in `src/doraware/interfaces/messages.py`, transported as typed Arrow
structs (`interfaces/codec.py`, schema derived from the dataclass
annotations; metadata carries `schema` and `schema_version`).

| Message | Key fields |
|---|---|
| `Header` | `stamp` [ns], `frame_id`, `sequence_id`, `clock` (`SIM`/`WALL`) |
| `VehicleState` | pose (base_link in map), twist/accel (base_link frame), `steering_angle` (front-wheel equivalent), `gear` |
| `Trajectory` | `start_time` [ns], `time_step` [s], `valid_until` [ns], per point: x, y, yaw, signed `longitudinal_velocity`, `longitudinal_acceleration`, `curvature`, `front_wheel_angle`, `gear` |
| `ControlCommand` | `target_acceleration` [m/s², signed along base_link x], `target_steering_angle` [rad, front wheel], `gear_request`, `valid_until`, `emergency_stop` |
| `ControlDebug` | MPC mode, solver status/time/iterations/cost, tracking errors, predicted trajectory |
| `VehicleParameters` | Autoware VehicleInfo geometry + mass, CoG, yaw inertia, friction, actuator limits |
| `OccupancyGrid` | row-major `data[iy*width+ix]`, resolution, origin |
| `PlanningRequest` | start, goal (`Pose2D`), map, vehicle, opaque `planner_config` JSON |
| `PlanningResult` | `status` (`PlanningStatus`), message, planning time, `GeometricPath` (x, y, yaw, curvature, gear) |
| `SimulationScene` | map bounds, obstacle boxes, initial pose, goal pose (for display), vehicle |
| `SimulationStatus` | state, step count, physics dt, collision count/objects, command timeouts |
| `Diagnostics` | node, level, message, JSON values |
| `ScenarioDone` | outcome, passed, JSON summary |

Rules:

* Planner-specific data (arc length, primitives, gear-change count, search
  statistics) never enters `Trajectory`; at most it goes into
  `PlanningResult.details` (diagnostics only).
* `Trajectory.gear` makes the direction explicit, also at standstill (signed
  velocity is ambiguous when v = 0).
* `Trajectory` point *i* is valid at `start_time + i * time_step`. Consumers
  query it by sim time (`doraware.trajectory.sampling.sample`), never by index.
* After the last point a trajectory may only be held if that point is
  stationary.

## 3. Frames, units and time

* SI units, angles in rad, yaw wrapped to [-π, π).
* `map`: x east, y north, z up, yaw CCW about +z.
* `base_link`: **rear axle center** on the ground, x forward, y left, z up.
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
  The conversion lives only in `doraware/simulation/godot_frame.py`
  (unit-tested); the Godot side never sees map coordinates.
* Time: `int` nanoseconds. `ClockDomain.SIM` starts at 0 for every scenario
  and is advanced only by physics steps (`step * physics_dt`). Wall time is
  used only for latency / compute-time diagnostics and timeouts.

## 4. Deterministic lockstep (simulation coordination)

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
   publishes `ControlCommand` stamped `t`.
4. `sim_bridge` steps Godot only after the command for the current controller
   tick has arrived, applies it at `t` and advances physics to the next tick.

Because each consumer waits for the producer's message of the same sim time,
the result does not depend on host load or rendering frame rate. Every
barrier has a wall-clock timeout (`lockstep_wall_timeout`): when it fires the
node proceeds with what it has and reports a `Diagnostics` error (fault
injection tests use this: a silent planner → expired trajectory → safe stop;
a silent controller → expired command → simulator emergency braking).

Execution order inside one controller period: command(t) applied → physics
steps t → t + Δ (n = physics_hz / controller_hz steps) → state(t + Δ).

## 5. Simulator protocol (sim_bridge ⇄ Godot)

TCP, the bridge listens, Godot connects (`--port` user argument).
Newline-delimited JSON, one request → at most one reply. All coordinates are
in the **Godot frame** (see §3), rear-axle reference.

| Request | Reply |
|---|---|
| `{"type":"reset","physics_hz":100,"seed":0,"vehicle":{…VehicleParameters…},"actuator":{…},"scene":{"bounds":[xmin,xmax,zmin,zmax],"obstacles":[{"x","z","rot_y","length","width","height"}],"goal":{"x","z","rot_y"}},"initial":{"x","z","rot_y"}}` | `state` |
| `{"type":"step","n":2,"command":{"accel","steer","gear","emergency"}}` | `state` after n physics steps |
| `{"type":"viz","planned":[[x,z],…],"predicted":[[x,z],…],"text":"…"}` | none |
| `{"type":"quit"}` | none (Godot exits) |

`state`: `{"type":"state","step","time","x","z","rot_y","v_local":[vx,vy,vz],"ang_vel_y","accel_local":[ax,ay,az],"steer","accel_actual","gear","contacts","contact_names":[…],"step_wall_time"}`
(`v_local`, `accel_local`: rear-axle point in vehicle local axes).

Details fixed by the implementation (`simulator/godot`, `doraware.simulation.godot_sim`):

* `gear` (command and state) is the integer `Gear` value (0 = keep current gear).
  `reset.initial` may carry an optional `gear` (default `PARK`).
* `contacts` is the cumulative number of new contacts (Jolt `body_entered`) with
  obstacle bodies; `contact_names` the unique obstacle names (`obstacle_<i>`,
  index in the `obstacles` list) in order of first contact.
* `state` additionally carries `shifting` (gear engagement in progress) and
  `gear_refusals` (cumulative gear requests refused because the car was moving).
* `viz` may carry `"path":[[x,z],…]` (the full planned geometric path); a debug
  request `{"type":"screenshot","path":…,"camera":0|1|2}` (GUI only, no reply)
  saves a rendered frame.
* Godot runs with `--fixed-fps <physics_hz>` (no real-time sync). Headless, the
  physics tick blocks until the next request; in GUI mode a tick without a
  pending step deactivates the physics server so the window keeps rendering.
  Exactly one physics step is executed per requested step in both modes.

## 6. Vehicle physics (Godot)

* `RigidBody3D` chassis (Jolt), mass, yaw inertia and custom center of mass
  from `VehicleParameters`; planar motion (linear Y and angular X/Z locked,
  gravity handled analytically through static axle loads).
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
* Actuators: dead time (FIFO), first-order lag, rate/jerk limits, angle and
  acceleration limits, optional Gaussian noise (seeded).
* Obstacles are static boxes built from the planner's occupancy grid (merged
  occupied cells), so the simulated world and the planner's map coincide
  exactly. Contacts are counted from the physics engine; the evaluator
  additionally checks the actual footprint against the grid.

## 7. Configuration

`configs/default.yaml` holds all tunables (timing, vehicle dynamics,
actuator model, trajectory generation, MPC, simulator, evaluation,
recording, fault injection). Nodes read the file named by
`$DORAWARE_CONFIG`; runs overlay dotted overrides
(`--set timing.controller_hz=20`). Scenario-specific data (vehicle geometry,
map, start, goal, planner overrides) comes from the scenario, not the config.

## 7b. Lifecycle, shutdown, restart and reset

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

## 7a. Recording and replay

The recorder node writes every dataflow edge to MCAP: topic = Dora input id, schema name = message class,
encoding JSON with a JSON-Schema derived from the same dataclass as the Arrow schema, log time = header stamp
(sim clock). Replay (`doraware.evaluation.replay`) distinguishes **state playback** (recorded VehicleState →
offline metrics/plots, no physics) from **command re-simulation** (recorded ControlCommand → fresh Godot
physics with the recorded scene, actuator config and seed; verified bit-identical to the recording).

## 8. Design decisions from closed-loop evaluation

* **Steering control margin.** The scenario's `max_steer_angle` is the planner's limit and is sent to the
  planner unchanged. The planner draws arcs at exactly that limit, so a tracking controller would have no
  authority left to correct a heading error on such an arc: the steering actuator's lag at a full-lock
  reversal (τ = 50 ms, rate limit) produced an unrecoverable heading deficit of ~0.03 rad and 12 cm lateral
  error in B1, although the Godot car's steady-state curvature equals the kinematic one within 0.3 %.
  The physical actuator limit (and the MPC's steering bound) is therefore `max_steer_angle +
  vehicle.steering_control_margin` (0.05 rad). Result on B1: lateral error 12.3 cm → 1.4 cm.
* **Planner wall-clock limit.** The planner's deterministic budget is its node-expansion limit (product
  spec). Its wall-clock limit (default 20 s) made results depend on host load when many closed loops ran in
  parallel; `planner.base_config.max_planning_time` raises it to 120 s (the same knob as the upstream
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
  (`planner.base_config`), leaving 0.05 m / 1.0° for tracking. Acceptance thresholds are unchanged;
  scenarios with their own tolerance settings (L-*) keep them and are judged with the documented rule in
  test_plan.md. The upstream planner test-suite is still run with upstream defaults.
  **Accuracy fallback:** a tighter tolerance can make a scene unsolvable within the planner's budget (N-030:
  NO_PATH after 200k expansions at 1°, solved in 20 s at the default 2°). The planner node therefore re-plans
  once with the planner's default tolerance when the tight attempt ran out of budget (timeout /
  max_expansions) — never after a proof (unreachable, start/goal in collision, invalid input) or an
  exhausted search space. Planning capability is thus never below the upstream defaults; the result records
  `tolerance_fallback` and the summed planning time.
* **Random-scene rejections** are accepted only as upstream's spec accepts them (`no_path` /
  `max_expansions` within the budget, and only where the spec allows a rejection); a wall-clock timeout is
  a failure.
* **Final stop-point generation.** When the plan ends short of / past the goal on the same line (longitudinal
  residual only), the trajectory generator moves the final stop onto the goal's projection (truncate, or
  extend along the final curvature after an exact footprint check with the planner's 0.1 m margin).
