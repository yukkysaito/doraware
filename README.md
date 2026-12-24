# doraware

**doraware is an open, modular autonomous-driving platform built on [Dora](https://github.com/dora-rs/dora).**

Its components (planning, control, and later localization and perception) are independent Dora
nodes. They talk only through typed message interfaces, and their algorithms are plugins you can swap.
A deterministic physics simulator and an evaluator are part of the platform, so every change can be
verified in closed loop on a simulated vehicle, reproducibly.

| Parking (State Lattice planner + MPC) | Lane following (lanes, route, a crossing pedestrian) |
|---|---|
| ![Closed-loop parking run in the doraware simulator](docs/images/simulator.jpg) | ![Lane following: the vehicle brakes for a crossing pedestrian](docs/images/road.jpg) |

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
* **Everything is a plugin.** Planners, controllers, simulator backends, scenario sources and world
  sources are selected from registries (by configuration; world sources by the world definition), and
  separately installed packages can add their own through Python entry points. A planner can be
  classical (search, sampling) or learning-based.
* **Verification built in.** Lockstep simulation with Godot (Jolt physics) is bit-identical with or without
  the GUI. Metrics and verdicts are computed from the simulated vehicle, never from the plan. Every run is
  recorded and can be replayed.

## Status

| Area | Available now | Planned |
|---|---|---|
| Planning | State Lattice planner plugin (parking), path → time-based trajectory generation, trajectory planner node for trajectory-output planners with an online lane-following reference plugin (lanes, route; follows lead vehicles, stops for objects and at red lights, passes stopped obstacles through a free neighbour lane, or the oncoming lane when it is clear, but queues at lights), turn indicator / hazard light decision; autonomous routes through the generated town among its traffic (`configs/town.yaml`) | Diffusion Planner and other learned planners, discretionary lane changes |
| Control | LTV-MPC plugin (OSQP): acceleration and front-wheel steering, gear manager, delay compensation, safe fallback | |
| Localization / Perception | perception message contract (`PerceivedObjects`); the simulator publishes ground truth in it, and the GUI draws any perception output; a simulated LiDAR (`simulation.sensors.lidar`: ray-cast point clouds with semantic labels, range noise and dropout, `PointCloud`; offline, a physically based one by the optional external HELIOS++: `doraware dataset helios`), front radar (`simulation.sensors.radar`: range, azimuth, elevation, range rate with noise, `RadarScan`) and front camera (`simulation.sensors.camera`, GUI runs: `CameraImage`, optional pixel noise) | localization, perception, more camera types and lens effects |
| Simulation | Godot 4.7 backend: planar vehicle with tire model, actuator delays and limits, gears, turn indicators and hazard lights, collisions, scripted traffic participants, ground truth objects, deterministic lockstep, 3D GUI; city worlds from PLATEAU 3D city models (terrain, bridges, measured and estimated elevated roads; Kamata, Tokyo Ryutsu Center, Nishi-Shinjuku), the vehicle follows the ground and grades; a generated city (doraware Town: lane graph, markings, signals, sidewalks, street trees) with reactive traffic (NPC vehicles that follow, stop at signals, yield at junctions and change lanes; pedestrians that cross on the walk signal) | traffic in the PLATEAU worlds |
| Manual driving | keyboard driving in the GUI through a device-independent `OperatorInput` and a teleop node (same commands as the controller), scripted operators for reproducible drives | joystick / steering wheel devices |
| Evaluation | closed-loop scenario suites, regression baseline, MCAP recording, replay | |

With the parking planner, all 107 fixed and 100 random scenarios pass in closed loop, and the
lane-following reference planner passes the eight road scenarios (`configs/road.yaml`: a crossing
pedestrian, oncoming and lead vehicles, passing a stopped car, Lanelet2 and OpenDRIVE map files). The median goal
error is 7 mm / 0.19° and there are no collisions. See [docs/evaluation.md](docs/evaluation.md).

## Quick start

Requirements: Linux x86_64, git, Python 3.12 via [uv](https://docs.astral.sh/uv/), and
Godot **4.7.2-stable** (the official binary).

```bash
git clone --recursive https://github.com/yukkysaito/doraware.git && cd doraware
GODOT_BIN=/path/to/Godot_v4.7.2-stable_linux.x86_64 ./scripts/setup.sh   # or: ./scripts/setup.sh --download-godot
source .venv/bin/activate

doraware run --scenario B2 --gui --set timing.realtime_factor=1.0   # watch one parking scenario
doraware run --scenario B2                                         # headless, as fast as possible
doraware run --suite all --random 100 --workers 8                  # every parking scenario
doraware run --config configs/road.yaml --scenario R3 --gui        # lane following, a pedestrian crosses
doraware run --config configs/town.yaml --scenario T2 --gui        # autonomous drive in the town: traffic, signals
doraware run --config configs/town_parking.yaml --scenario P3 --gui   # parking in the town's lot among parked cars
doraware run --config configs/town.yaml --suite random --random 50 --gui \
  --set simulation.sensors.camera.enabled=true simulation.sensors.lidar.enabled=true   # collect data on random routes
doraware dataset export results/runs/<run>/* --out data/town_ds   # camera, LiDAR, radar, ego, ground truth, future path
doraware dataset helios results/runs/<run>/T1 --out data/town_ds --helios-python <HELIOS++ env>/bin/python   # LiDAR by HELIOS++ (optional)
doraware dataset train --policy knn data/town_ds/* --out results/models/knn.npz   # a baseline driving policy
doraware run --config configs/town_e2e.yaml --scenario T1 T2 T3 T4   # ... evaluated in closed loop (docs/e2e.md)
doraware regression                                                # compare with tests/regression/baseline.json
doraware replay states results/runs/<run>/<scenario>               # offline metrics + plot from a recording
```

### The app

```bash
doraware                             # a menu in the simulator's window: drive a city, watch a scenario
```

Pick a city and a spawn point and drive it with the keyboard, or watch a parking, road or town scenario
(autonomous drives and parking in the generated town, once it is prepared) in real time. A city that is not prepared yet has a **Prepare** button: a PLATEAU city shows its data
and terms first (it downloads the needed part of the data and converts it on your machine, about a
minute or two); the generated doraware Town is made in a second.
**Esc** opens the menu from inside a drive or scenario to switch to another one; closing the window
quits. Every drive and scenario is an ordinary run in `results/` (`drives/`, `watch/`), recorded and
judged as on the command line below.

### Drive a city with traffic (doraware Town)

```bash
doraware world prepare town          # generate the town (~1 s, no download)
doraware world assets                # optional: CC0 photo textures (2k, 47 MB) and prop models (18 MB), CC-BY car models (~60 MB), MIT people (~120 MB), facade trims and street props if Blender is installed (into the cache)
doraware drive town                  # drive among 100 cars, trucks and buses and 500 pedestrians
doraware drive town --spawn downtown --set simulation.traffic.vehicles=120
doraware drive town --set simulation.environment.time_of_day=night simulation.environment.weather=rain
```

doraware Town is an original city generated from a seed: a grid of four-lane and two-lane streets
with Japanese road markings, signalised junctions with vehicle and pedestrian signals, sidewalks,
street trees and lights, towers, apartment blocks and houses, a park and a parking lot. Its traffic
reacts to the signals, to each other and to you; it is part of the ground truth objects, and touching
it is a collision. See [docs/worlds.md](docs/worlds.md#doraware-town-a-generated-city-with-traffic).

### Drive a city (PLATEAU 3D city models)

```bash
doraware world prepare kamata        # once: downloads ~60 MB of the PLATEAU Ota City model (city ~29 MB + terrain ~32 MB), converts it (~1 min)
doraware drive kamata                # drive around JR Kamata station with the keyboard (Esc: the menu;
                                     #   runs in results/drives/<time>/, --out <dir> for another root)
doraware world prepare heiwajima && doraware drive heiwajima         # the roads around Tokyo Ryutsu Center (TRC)
doraware world prepare nishishinjuku && doraware drive nishishinjuku   # the Nishi-Shinjuku high-rise district
```

↑ / ↓ accelerator and brake, ← / → steering, `P` `R` `N` `D` gear, `Z` / `C` indicators, `X` hazard lights,
space for a full brake (the letter keys drive only while the free-fly camera is off). Close the window to
end the drive; it is written to `results/drives/<timestamp>/`. The city model is open data from
[Project PLATEAU](https://www.mlit.go.jp/plateau/) (MLIT Japan; Ota City and Shinjuku City, FY2023) under the
[PLATEAU site policy](https://www.mlit.go.jp/plateau/site-policy/); it is downloaded and converted on your
machine and is **not** part of this repository. The GUI shows its attribution; keep it with anything you publish.
How worlds are made, their limits (road heights: PLATEAU roads are 2D, so bridges and elevated roads are
placed and partly estimated; the estimates are labelled) and the licence terms: [docs/worlds.md](docs/worlds.md).

### Data and attribution

doraware Town is generated by doraware and contains no external data:

* doraware Town: generated by doraware (original procedural city, no external data)

The PLATEAU worlds are built from these PLATEAU datasets (国土交通省 / MLIT Japan; copyright of the local
governments), open data under the [PLATEAU site policy](https://www.mlit.go.jp/plateau/site-policy/):
the 公共データ利用規約 第1.0版 (PDL1.0), compatible with CC BY 4.0. Source and modification must be
stated; doraware converts the data (triangulated, textures re-packed, terrain resampled and levelled
under roads, road heights placed, partly estimated), so the attribution says 「…を加工して作成」:

* [3D都市モデル（Project PLATEAU）大田区（2023年度）](https://www.geospatial.jp/ckan/dataset/plateau-13111-ota-ku-2023) (worlds `heiwajima`, `kamata`):
  * 出典：「3D都市モデル（Project PLATEAU）大田区（2023年度）」（国土交通省）（https://www.geospatial.jp/ckan/dataset/plateau-13111-ota-ku-2023）を加工して作成
  * Source: PLATEAU 3D city model of Ota City (FY2023), MLIT Japan; modified by doraware (triangulated, textures re-packed, terrain resampled and levelled under roads, road heights placed, partly estimated)
* [3D都市モデル（Project PLATEAU）新宿区（2023年度）](https://www.geospatial.jp/ckan/dataset/plateau-13104-shinjuku-ku-2023) (worlds `nishishinjuku`):
  * 出典：「3D都市モデル（Project PLATEAU）新宿区（2023年度）」（国土交通省）（https://www.geospatial.jp/ckan/dataset/plateau-13104-shinjuku-ku-2023）を加工して作成
  * Source: PLATEAU 3D city model of Shinjuku City (FY2023), MLIT Japan; modified by doraware (triangulated, textures re-packed, terrain resampled and levelled under roads, road heights placed, partly estimated)

The data and the converted worlds stay in your cache and are not part of this repository. doraware
publishes no images of the worlds: the site policy points to the Survey Act (測量法) for public survey
results, whose 第43条 requires the planning body's approval to copy their figures for publication; see
[docs/worlds.md](docs/worlds.md#data-and-licences-read-before-using-a-world) before you publish any.
Third-party software and data: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Each run writes `result.json`, `recording.mcap` (which you can open in Foxglove), the logs, and the exact
`config.yaml` / `dataflow.yml` to `results/runs/<timestamp>/<scenario>/`. Every parameter is in
[`configs/default.yaml`](configs/default.yaml), and you can override it with `--set key.path=value`.

### The simulator GUI

The GUI shows the planned path (blue forward, orange reverse, white rings at gear changes), the current
trajectory window, the controller's prediction and the driven path. The car model shows steering, brake,
reverse and indicator lamps. The HUD shows the scenario and planning status, the controller state, and an
instrument cluster with speed, gear, acceleration, steering angle, turn indicators and hazard lights.

| Key | Action |
|---|---|
| `1` / `2` / `3` / `4` | top view / chase / free fly / overview camera; the current camera's key again resets its view |
| drag (left or right button) | rotate: orbit around the vehicle (chase) or the map (overview), look (free fly), pan (top) |
| middle drag, or `Shift` + left drag | pan (top, overview, free fly) |
| mouse wheel | zoom: at the cursor (top), distance (chase, overview), forward / back (free fly) |
| `W` `A` `S` `D` `Q` `E` (`Shift`: faster) | move (free fly) |

The chase camera stays in front of a building or the ground that would hide the vehicle.
| `G` / `H` | toggle the grid / the legend and help |

Lanes are drawn as road surface (route lanes lighter) with boundary and centre lines, scripted traffic
participants as cars or pedestrians, and the output of a perception node as class-coloured boxes.

Screenshots for documentation: `--set "simulation.screenshot_times=[5.0]" "simulation.screenshot_cameras=[overview]"`
(add `simulation.screenshot_hud=false` for the scene alone, without the HUD and the overlays).

## Extending doraware

| You want to add | Where | Selected by |
|---|---|---|
| a path planner | `planning/path_planning/plugins/<name>/` + `planning/path_planning/registry.py` | `planning.path_planner.type` |
| a trajectory-output planner (e.g. Diffusion Planner) | `planning/trajectory_planning/plugins/<name>/` + its `registry.py` | `planning.trajectory_planner.type`, run with `--dataflow dataflows/trajectory_planner.yml` |
| a controller | `control/plugins/<name>/` + `control/registry.py` | `control.controller.type` |
| a simulator backend | `simulation/plugins/<name>/` + `simulation/registry.py` | `simulation.backend` |
| a scenario source | `evaluation/scenarios/` + its `registry.py` | `evaluation.scenario_source` |
| a map loader (built in: Lanelet2, OpenDRIVE, yaml) | `maps/plugins/` + `maps/registry.py` | used by scenario sources |
| a world (city model) or world source (built in: PLATEAU, the generated town) | `data/worlds/<name>.yaml`, `worlds/plugins/<name>/` + `worlds/registry.py` | `SimulationScene.world`, `doraware drive <name>` |
| an operator input device (joystick, …) | any node publishing `OperatorInput` | `connect: {teleop/operator_input: …}` in a dataflow |
| a component (perception, localization, …) | `src/doraware/<component>/` + `interfaces/<domain>.py` | a dataflow |

Plugins in separate pip packages register through entry points (`doraware.planners`,
`doraware.trajectory_planners`, `doraware.controllers`, `doraware.map_loaders`, `doraware.simulators`, `doraware.scenario_sources`,
`doraware.world_sources`). The step-by-step guide with
code skeletons is [docs/extending.md](docs/extending.md).

## Repository layout

```text
src/doraware/
  interfaces/      typed messages per domain + Arrow codec            ← the contract between components
  core/            config, clock, lockstep barrier, plugin registry, geometry, Dora node runtime
  planning/        path_planning/ (node + registry, plugins/state_lattice), trajectory_generation/,
                   trajectory_planning/ (node + registry, plugins/path_pipeline, lane_follow, e2e), signals/
  control/         controller node + registry, gear manager, delay compensation, plugins/mpc
  simulation/      sim bridge node, lockstep coordinator, sensor noise, backend contract + registry, traffic/ (NPCs), plugins/godot
  evaluation/      evaluator node, metrics, judge, scenarios/ (sources + registry), suite/ (runner, regression)
  maps/            map loaders (Lanelet2 OSM, OpenDRIVE, yaml -> LaneMap) + registry
  worlds/          world sources (city models -> simulator worlds) + registry, plugins/plateau, plugins/town
  teleop/          manual driving: teleop node (OperatorInput -> commands), scripted operator
  recording/       MCAP recorder node, replay, dataset export and policy training
  app/             the app (`doraware`): menu catalog, menu <-> run loop
  cli.py           the `doraware` command
dataflows/         Dora dataflows: closed_loop.yml (path planner), trajectory_planner.yml, manual(_scripted).yml, zenoh.json5 (transport settings)
configs/           parameters, one section per package; setups as overlays (road.yaml, town.yaml, town_e2e.yaml, drive.yaml)
data/maps/         example map files (Lanelet2, OpenDRIVE)
data/worlds/       world definitions (references to city model data; the data itself is never committed)
simulator/godot/   Godot project: scripts/sim (vehicle physics, actuators) and scripts/gui (3D view, HUD, menu)
tests/             unit/<package>/, integration (Godot), e2e (closed loop), regression baseline
tools/blender/     in-house Blender scripts (car models, facade trims and street props built into the cache by `doraware world assets`; adapt_vehicles.py: the downloaded vehicle models)
third_party/       State Lattice planner (git submodule)
```

Every Dora node is the `node.py` of its package (`control/node.py`, `planning/trajectory_planning/node.py`,
...). Everything else is plain Python that can be tested without Dora.

## Documentation

* [Architecture](docs/architecture.md): design principles, components, package layout, messages, time,
  lockstep, simulator backend and protocol, configuration
* [Extending](docs/extending.md): adding planners, components, controllers, simulator backends, scenarios,
  worlds and world sources, and operator input devices
* [MPC](docs/mpc.md): model, linearisation, cost, constraints, gear handling
* [Testing](docs/testing.md): test levels, scenario classes, acceptance criteria
* [Evaluation](docs/evaluation.md): reference results and known limitations
* [Worlds](docs/worlds.md): city models (PLATEAU) and the generated doraware Town with its traffic, how they are made, licences, manual driving
* [E2E driving](docs/e2e.md): learned driving policies: observations, datasets, training, closed-loop evaluation
* [Contributing](CONTRIBUTING.md)

## License

[Apache License 2.0](LICENSE). The State Lattice planner submodule has its own license (Apache 2.0).
Third-party components and data, and their terms: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
