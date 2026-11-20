# End-to-end driving: policies, datasets, training, closed-loop evaluation

doraware closes the loop for learned driving: record an expert in the town among its
traffic, export the recordings as samples, train a policy on them and evaluate it in
closed loop on routes it has not seen, with the same judge as every other planner.

```text
doraware run --config configs/town.yaml ...      expert drives (lane_follow), sensors on: recordings
doraware dataset export <runs> --out <ds>         samples: observation fields, sensor files, future path
doraware dataset train --policy knn <ds> ...      a model file
doraware run --config configs/town_e2e.yaml ...   the policy drives (the e2e trajectory planner)
```

## The e2e trajectory planner

`planning.trajectory_planner.type: e2e` (`planning/trajectory_planning/plugins/e2e/`,
`dataflows/trajectory_planner.yml`) drives with a **policy**: on every planner tick
(10 Hz) it builds an observation, asks the policy for the future positions of
base_link and turns them into the executable Trajectory: the vehicle moves through them
at their times (a monotone cubic in time: smooth speeds and accelerations), the yaw
follows the motion, and the last position is held. The planner adds nothing of its
own: no stop for obstacles, lights or the goal. Everything the run shows is the
policy's.

### Observation (`observation.py`)

Built by the same functions online (`observe`) and in `doraware dataset export`, so a
policy sees in closed loop exactly what it was trained on. Ego frame = base_link
(x forward, y left, z up).

| field | content |
|---|---|
| `t`, `speed`, `steering`, `acceleration` | sim time [s]; the ego state |
| `route` | the route centreline ahead in the ego frame, 1 m apart, 60 m (ends at the goal) |
| `goal` | distance along the route to the goal [m] |
| `lights` | the stop lines ahead on the route whose light is known: distance [m], `TrafficLightState` (ground truth, `traffic_lights`) |
| `lidar` | the LiDAR returns in the ego frame (no labels), when the policy needs it |
| `radar` | the radar detections: x, y, z in the ego frame and the range rate (no labels), when the policy needs it |
| `camera` | the front camera's JPEG (needs `--gui`), when the policy needs it |
| `objects` | ground truth objects in the ego frame (privileged), when the policy needs it |
| `vehicle` | the ego's size: base_link to the front / rear bumpers, width, wheel base |

### Policy (`policy.py`)

```python
class Policy(Protocol):
    step: float        # [s] spacing of the predicted positions
    needs: Set[str]    # subset of {"lidar", "radar", "camera", "objects", "traffic_lights"}
    def predict(self, obs: Observation) -> np.ndarray: ...   # (n, 2) ego-frame positions at step, 2 step, ...
```

The planner subscribes to what `needs` lists and refuses to start if a needed sensor is
off (`simulation.sensors.<name>.enabled`). Policies are created from
`planning.trajectory_planner.e2e` (`policy`: the name, `model`: the trained file,
relative to the repository, and the policy's own keys) by a factory registered in
`POLICIES`, or from a separately installed package under the `doraware.e2e_policies`
entry-point group (a learned planner with its own framework: torch, ONNX, ...). A
policy may keep state between ticks (it is called once per tick, in time order).

## Datasets (`doraware dataset export`)

One sample per sensor tick (`recording/dataset.py`): `samples.jsonl` with the ego
state, the control command, ground truth objects in the ego frame, the route's light
states, the observation fields (`route`, `goal`, `lights_ahead`) and the label
`future`: the ego's actual positions and yaws in its ego frame every 0.5 s for 5 s (the
trajectory horizon; shorter at the end of a run). Sensor data goes to files
(`camera/*.jpg`, `depth/*.npz` (the camera's depth image in cm, with `simulation.sensors.camera.depth`), `dvs/*.npz` (the event camera's events, with
`simulation.sensors.dvs`), `segmentation/*.npz` (its
classes, object instances and, with `flow`, the optical flow), `lidar/*.npz` in the sensor frame with labels and rings, `radar/*.npz` in polar
form with labels), the run's
scenario, outcome, sensor configuration and vehicle size to `meta.json`.
`doraware dataset train` uses only runs whose outcome is `goal_reached` (an expert
demonstration; `--include-failed` overrides).

## The knn baseline (`knn.py`)

A k-nearest-neighbour imitation policy that trains in a minute or two. It is a
baseline to measure learned planners against, not a planner to rely on:

* **features**: the ego speed; the distance along the route to the nearest LiDAR
  return in a 1.5 m corridor around it (returns 0.3-2.2 m above base_link) and how fast
  that distance changed over the last 0.5 s (something crossing clears it, something
  standing closes in at the ego's speed); the distance to the next red or yellow light,
  to the goal and to the next stop line whatever its light (capped at 30 m; the expert
  stands near junctions also on green, yielding to crossing or oncoming traffic: without
  this feature such samples matched the start of a route, standing on a free road, and the
  policy never moved off);
* **output**: how far along the route base_link will be every 0.5 s for 5 s (the
  distance-weighted mean of the 8 nearest samples; near the goal relative to their
  goals, so it stops at its own goal), placed on the route: the route gives the
  lateral motion;
* **one rule** (`keep_clear`): the learned progress is bounded so that the front stays
  1 m behind the nearest return in the vehicle's own corridor (half width + 0.3 m),
  that return moving on at its measured speed. Imitation alone cannot learn this: an
  expert that brakes early for a pedestrian about to cross never shows what to do with
  one that is suddenly 3 m in front, and the nearest samples of such a state are of
  pedestrians that cleared the road.

It does not see traffic crossing the route before it enters the corridor (no object
list, no motion beside the route), so it relies on crossing traffic yielding to it.

## Reference result

Training (2026-11-18, the town with 120 m north-south blocks): lane_follow on the 20 random town
routes TR-000..TR-019 (all reach the goal; 37,035 samples with LiDAR, 32,864 in the model: a
stretch of standing on with the same features, the expert yielding to something the features do
not show, e.g. a far turn waiting inside a junction for 30 s, counts as one sample; as 300 it
outvoted every start from rest and the policy never moved off on T2-T4). Evaluation: the fixed
routes T1-T4 (not in the training set), 100 NPC vehicles and 500 pedestrians:

| route | knn (e2e) | time [s] | final position error [m] | max deceleration [m/s²] | lane_follow (expert) time [s] |
|---|---|---|---|---|---|
| T1 | goal_reached | 192.9 | 0.011 | 1.08 | 189.5 |
| T2 | goal_reached | 54.9 | 0.010 | 1.05 | 61.6 |
| T3 | goal_reached | 61.3 | 0.010 | 1.05 | 66.5 |
| T4 | goal_reached | 133.0 | 0.013 | 1.84 | 128.6 |

```bash
doraware run --config configs/town.yaml --suite random --random 20 --workers 5 \
    --set simulation.sensors.lidar.enabled=true --out results/runs/expert
doraware dataset export results/runs/expert/TR-* --out results/datasets/expert
doraware dataset train --policy knn results/datasets/expert/TR-* --out results/models/knn.npz
doraware run --config configs/town_e2e.yaml --scenario T1 T2 T3 T4 --workers 4
```

Four routes are a smoke test of the workflow, not a measure of the policy: T2 (a near
turn across pedestrians) failed before the trajectory conversion took the heading only
from pieces of at least 0.25 m (a route point 0.1 m beside the standing vehicle turned
its yaw by 80 degrees; the controller crept into a pedestrian).

On the 31 random routes (TR-000..TR-030, 2026-11-18, without the safety guard) the model above
reached the goal on 28 with no collision; it stood for good on three, each a state its samples do
not cover: TR-003 and TR-001 half way through a turn inside a junction (a far turn begun in front
of an oncoming car, which then stopped nose to nose with it, as a driver would: the policy has no
feature for yielding to oncoming traffic before a far turn, lane_follow's `_oncoming_ok`; adding
one, the distance to the nearest return on the oncoming carriageway before a far turn, and
retraining on the same expert runs made it worse: TR-005, fine before, turned into an oncoming
minivan, so it was not kept), TR-026 behind a car standing 6.7 m ahead partly
in its lane (the expert would pass or wait for it to go; the policy only follows).

The numbers below are from the earlier town (100 m blocks, 2026-11-12/13, a model trained there).

On the 31 random routes (TR-000..TR-030, `--suite random --random 31`, 2026-11-12, with the
traffic of that day: road cyclists, taxis at the kerb, bus passengers, people entering the
buildings, SUVs, vans and kei trucks, none of them in the training runs) the same model
reached the goal on 25: 4 runs ended in a collision (TR-009 and TR-013, TR-014 with a car,
TR-025 with a pedestrian; three of those routes were training routes, under the traffic of
the day the data was recorded), TR-021 timed out short of the goal and TR-017 stopped at the
goal on a control command timeout (the lockstep's message loss under load, not the policy).
The baseline sees no crossing traffic before it enters the corridor (above): it is a
workflow check and a floor for learned planners, not a safe driver. The recordings show the two
kinds: in TR-009 a minivan came in from 26 degrees to the right (crossing traffic, unseen until it
was in the corridor); in TR-025 a pedestrian stepped into the corridor 5.2 m ahead and the policy
braked only in the last second (2.3 m/s to 0 m/s, the contact at the standstill).

## A safety layer after the policy (`safety_guard`)

What a deployed stack puts after a learned planner: `planning.trajectory_planner.e2e.safety_guard:
true` (`plugins/e2e/guard.py`, off by default, so that an evaluation shows the policy itself) checks
the policy's trajectory, over 4 s and up to the route's goal, against the objects (`objects`, the
ground truth here; a perception component's output in a stack) moved on at their velocity, and
where the vehicle's box (grown by 0.3 m) would touch one ahead of it, slows to stand 1 m short,
braking at most 3.5 m/s², on the same path. It takes the objects input when on; the planner
reports how often it acted (`guard_stops`). An evaluation with it is of policy plus guard.

The same knn model on the same 31 random routes (2026-11-12/13, the traffic of the day) with the
guard: 28 reached the goal and none ended in a collision (TR-009, TR-013, TR-014 and TR-025
included); TR-017 stopped on the lockstep's control command timeout again (load, as above);
TR-012 and TR-030 timed out standing about 6 m short of the goal, the guard braking for a vehicle
standing beyond the goal on the policy's trajectory: the guard now looks only up to the goal
(`until`). Rerun with that, TR-030 and TR-017 reached the goal; TR-012 timed out again (also run
alone), 6 m short of the goal, and there it is the policy: at every tick it predicts 2.5 s of
standing before moving off, so it never moves off (its last trajectories are its own, not slowed
by the guard; without the guard the route had reached the goal, under a different course of the
traffic). The policy's own limits stay visible with the guard (the baseline's TR-021 timeout was
the same kind).

| | goal reached | collisions | other |
|---|---|---|---|
| knn (2026-11-18, 120 m blocks) | 28 / 31 | 0 | TR-001, TR-003, TR-026: stood for good (above) |
| knn (2026-11-12, 100 m blocks) | 25 / 31 | 4 | TR-021 timeout, TR-017 lockstep |
| knn + safety guard (2026-11-12/13, 100 m blocks) | 29 / 31 (with the reruns of TR-017 and TR-030 above) | 0 | TR-012 timeout (the policy waits), TR-017 lockstep in the first run |

## DAgger: the expert labels the policy's states

A cloned policy reaches states its expert never was in (distribution shift). DAgger
runs the policy, lets the expert label the states it visited and trains again on both:

```bash
doraware run --config configs/town_e2e.yaml --suite random --random 10 --workers 5 --out results/runs/policy
doraware dataset export results/runs/policy/TR-* --relabel lane_follow --out results/datasets/dagger
doraware dataset train --policy knn results/datasets/expert/TR-* results/datasets/dagger/TR-* \
    --out results/models/knn_dagger.npz
```

`--relabel` replays each recorded tick (vehicle state, ground truth objects, light
states) through the expert planner (with the run's configuration) and takes its plan
from that state over the horizon as the label (`future`; the driven one stays as
`future_driven`). The expert re-plans from the measured state, so the label is what it
would do from there, also where the policy failed (`train` uses relabelled runs
whatever their outcome). On a run the expert drove itself the labels match the driven
future within 0.02 m at 1 s (median); at 5 s the median is 0.25 m and the 95th
percentile 6.6 m, where events after the tick (a light change, a pedestrian stepping
out) changed what was driven.

One iteration with the knn baseline (the policy above on TR-000..TR-009: 9 of 10 reached
the goal; TR-009 stopped with its nose on a crosswalk and waited for ever for the people on it,
who waited for it: since then they step round a standing vehicle, and run again it touched one
starting off; that run was relabelled; 15,755 relabelled
samples added to the 37,223 expert ones), evaluated on T1-T4 and TR-020..TR-029 (not in
either set):

| policy | goal reached | failure |
|---|---|---|
| knn (expert data) | 14 / 14 | (T2 timed out once under load with 5 runs in parallel, passed alone) |
| knn + DAgger | 13 / 14 | TR-024: a right turn across an oncoming taxi (collision) |

No measurable gain: the baseline's features cannot represent what went wrong (traffic
crossing its route before it enters the corridor, people about to cross), so the new
labels change little (TR-024's turn met the taxi with one policy and not with the other: a
matter of timing, not of a feature either has). The loop is the point: a learned planner with richer inputs uses the same
commands.

## Limitations and next steps

* The baseline's inputs are hand-made features of the LiDAR; a learned planner would
  take the point cloud or the camera image itself (`needs`), and its output through
  the same `Policy` contract.
* The light states are ground truth; a perception component (camera) would replace them.
