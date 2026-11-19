"""Traffic of a world: NPC vehicles and pedestrians on its lane graph and walkways
(``network.py``), stepped by the sim bridge between physics chunks. Deterministic:
the same network, counts, seed and ego motion give the same traffic.

Vehicles (kinematic, along lane centre lines). Each step: lane changes, then every
vehicle's route and yellow-light decision, then all accelerations from that one
snapshot, then all moves (so the vehicles' order does not matter).

* longitudinal: the Intelligent Driver Model (IDM) towards the most restrictive of:
  the vehicle ahead on its route, red / yellow signals at stop lines (a vehicle that
  cannot stop comfortably on yellow goes), conflicting junction traffic it must yield
  to, pedestrians on crosswalks it crosses, a full exit lane (no blocking of the
  junction), the ego vehicle in its corridor or about to cross its path through a
  junction or still clearing it when their green begins (waited for at the stop line, not inside
  the junction), and the curve speed ahead;
* drivers: each its own acceleration (``DRIVER_ACCEL``; buses and trucks ``HEAVY_ACCEL`` of it),
  headway (``DRIVER_HEADWAY``) and reaction time (``REACTION``): standing in a queue at a light, free to
  move off, it waits that long first, so the queue moves off on green one after another (their own
  random stream: no draws from the others);
* junctions: priority by movement (straight > near turn > far turn), at an unsignalised
  junction the priority road's traffic before all (``Lane.priority``); among equals
  the one that reaches the conflict first (then the lower id). A road lane with a stop sign
  (一時停止, ``Lane.stop_sign``) is left only after standing at its end for ``STOP_HOLD``. A vehicle yields if a
  vehicle is inside the conflict zone, or a priority vehicle will reach it within
  ``T_GAP``; it waits before the zone (far turns wait inside the junction);
  two oncoming far turns, or two movements from or into lanes side by side, pass side by side (no conflict),
  unless a truck or bus takes one where their centre lines come closer than ``LONG_DIST`` (it sweeps
  wide): then they conflict;
* weather (``simulation.environment.weather``): in rain and fog the drivers drive slower and keep
  longer headways, and in the rain people hurry (``WEATHER_CARE``);
* routes: at each junction a random movement allowed from its lane (seeded per vehicle);
* lane changes (roads with lanes side by side, away from the junctions): to pass a
  stopped ego vehicle or a slow vehicle, where the lane beside has room and there is
  ``LC_ROOM`` ahead to swing out (also before overtaking);
* buses: keep to the kerb lane (change only into a lane with bus stops) and stand
  ``BUS_DWELL`` at each stop on it (``Lane.stops``), then pass it for ``BUS_RESERVE``;
* overtaking on a two-lane road: behind a vehicle standing at the kerb or a bus at its stop for
  ``OVERTAKE_WAIT``, a vehicle passes it in the oncoming lane when that lane (and the ego) is clear
  where it passes and no oncoming vehicle is too fast or close to stop short of it (the oncoming
  traffic leaves it the stretch to where it is back in), moving sideways at ``OVERTAKE_RATE`` but no
  faster than ``OVERTAKE_SLOPE`` times its speed (a long body's rear would swing out over the kerb)
  (vehicles stop well back behind one at the
  kerb, ``LC_ROOM`` + 2.5 m, so they can pull out, a truck too), the lane runs straight ahead over it and
  the one passed will stand for all of it (its dwell left; one at the kerb does not pull out while it
  is passed, e.g. when its passenger got in early), then returns (also when the one passed drives off
  before it got level); while it is out there the oncoming traffic treats it as an obstacle (as the ego)
  as far as where it goes back in (room left to finish); until it is level with the one passed it minds
  the oncoming traffic too, and oncoming traffic turning up within ``OVERTAKE_ABORT`` sends it back in
  behind it (once level it goes on: the oncoming traffic waits); an ego vehicle out in a lane against
  its traffic (passing one at the kerb) is left ``EGO_PASS_ROOM`` ahead of it to go back in (only one out
  in that lane: not one coming the other way in its own lane, nor across a junction);
* taxis drop off and pick up at the kerb: on entering a kerb lane long enough (no bus stops),
  ``TAXI_STOP_P`` of the time a taxi stops mid-block for ``TAXI_DWELL``, pulled over to the kerb
  with its hazard lights on (its kerb-side indicator on the way in); the traffic behind waits or
  passes it like any stopped vehicle. An empty taxi stops only for someone walking the sidewalk
  beside the stop towards it (``HAIL_REACH`` before it; alone, not busy), who hails it: walks up to
  the kerb there, waits turned to the road, gets in (``HAIL_BOARD``; aboard, out of the world like a
  bus passenger) and gets out at the taxi's next kerb stop onto the sidewalk beside it; the taxi
  waits ``HAIL_LATE`` longer at most for its passenger;
* deliveries: trucks, kei trucks and one-box vans stop at the kerb the same way
  (``DELIVERY_STOP_P`` of the kerb lanes they can) for ``DELIVERY_DWELL`` (unloading); each has a
  courier aboard (one of the people): where a door is within ``COURIER_REACH`` along the sidewalk
  beside the stop, it gets out, carries the parcel to the door, is inside for ``COURIER_INSIDE``,
  comes back to the kerb and gets in, the vehicle waiting for it (``COURIER_LATE`` longer at most);
* street parking (``street_parked`` cars, their own random stream): parked at the kerb of two-lane
  streets for good (one per lane, ``PARKED_FROM`` past its start and ``PARKED_ROOM`` before its end:
  room to stop well back and to pass it before the junction; ``PARKED_APART`` from each other, also
  across the street), pulled over, no lights; the traffic passes them in the oncoming lane (buses and
  cyclists too), no kerb stops on their lanes and no mid-block crossing through them;
* road cyclists (``ROAD_CYCLISTS`` of the vehicles, their own random stream): on the kerb
  lanes of the roads with lanes side by side, at the kerb edge of the lane, at a cycling
  speed; they never change lanes and turn where they stay on kerb lanes if they can
  (else into the street there); the vehicles behind pass them in the lane beside.

Passengers: a pedestrian (not a cyclist) walking a sidewalk past a bus stop waits there
(``BUS_RIDERS`` of the time, facing the road, for ``BUS_PATIENCE`` at most), boards a bus that
stands at the stop and gets off at a later stop it serves (one person every ``BOARD_STEP``);
aboard, it is not in the world (``aboard``: no ground truth, its body under the ground).

Doors: a pedestrian walking a sidewalk past a building's door (``Walkways.doors``, within
``DOOR_REACH`` of the walking line) goes in ``ENTER_P`` of the time: it walks over to the door and
is inside (out of the world, like a passenger) for ``INSIDE``, then comes out, walks back to the
walking line and on.

Pedestrians (a tenth of them cyclists: faster, riding on the sidewalks as in Japan, by
the same rules) walk the sidewalks, cross at crosswalks only on the walk signal (with
time left to cross) and when no vehicle is on the crosswalk, keep to their side,
follow slower pedestrians ahead and stop for a vehicle in front of them (on a
crosswalk any vehicle, on a sidewalk, e.g. across a driveway, the ego vehicle or a car's body
over its edge, as at a city model's corners; not a road cyclist riding by); held up
on a crosswalk by a vehicle standing on it, they step round it within the crosswalk.

Pairs: ``GROUPS`` of the people on foot (not cyclists) walk beside the one spawned before them
(friends, a parent and a child), ``BESIDE_GAP`` on its left at the slower one's pace: the leader
decides for both (its checks for vehicles ahead and its sidesteps on a crosswalk cover both walking
lines), the other is where it is and does what it does (waiting, aboard, inside).

Stops and passing on the sidewalks: ``PAUSE_P`` of the time a pedestrian (not a cyclist) entering a
sidewalk stops somewhere along it for ``PAUSE`` (a look at the phone; a pair turns to face each
other and talks, ``TURN_RATE``). Behind one slower by ``PASS_SLOWER`` on the same side, a pedestrian
or cyclist on its own steps over ``PASS_GAP`` beside it (within ``PASS_SIDE``, its half of the
sidewalk) where nobody walks between, and passes; else it follows it.

Parking lot walks: with ``lot_walk`` > 0 a pedestrian (not a cyclist) at the end of one of the
walkways through a parking lot (``kind`` "lot", along its aisles) takes it that share of the time;
on it it stops for the ego vehicle as on a sidewalk; ``LOT_PEOPLE`` times ``lot_walk`` of those
walking alone start on them (their own random stream). 0 (the default): nobody walks there.

Mid-block crossings (乱横断): ``JAYWALK_P`` of the time a pedestrian (not a cyclist) entering a sidewalk
along a two-lane street walks to a point where it can cross straight to the other side, away from the
junctions (``JAYWALK_FROM``), waits at the kerb until no vehicle (nor the ego) could reach the crossing
before it is across (``JAYWALK_CLEAR``; for ``JAYWALK_PATIENCE`` at most, then it walks on), hurries
across on the road (where the vehicles stop for it as for anyone on the road) and walks on along the
other side.

The ego vehicle is an obstacle to both; nothing here knows about the controller.
"""
from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from doraware.interfaces import ObjectClass
from doraware.simulation.backend import TrafficAgents, TrafficFrame
from doraware.simulation.traffic.network import GREEN, WALK, YELLOW, TrafficNetwork

# IDM
ACCEL = 1.4               # [m/s^2]
DECEL = 2.0               # [m/s^2] comfortable
MAX_DECEL = 7.0           # [m/s^2]
HEADWAY = 1.3             # [s]
MIN_GAP = 2.0             # [m] at standstill behind a vehicle
DRIVER_ACCEL = (0.8, 1.25)   # each driver's own: ACCEL times this (buses and trucks HEAVY_ACCEL of it) ...
DRIVER_HEADWAY = (1.0, 1.7)  # [s] ... its headway (HEADWAY on average) ...
REACTION = (0.4, 1.2)        # [s] ... and how long it takes to move off once it may (a queue at a green
                             # light moves off one after another)
HEAVY_ACCEL = 0.7
WEATHER_CARE = {"rain": (0.88, 0.4, 1.1), "fog": (0.85, 0.5, 1.0)}   # weather -> the drivers' speeds times this,
                         # their headways [s] plus this (wet roads, poor sight), the pedestrians' pace times this
                         # (hurrying in the rain); clear and cloudy: as they are
STOP_GAP = 0.5            # [m] at a stop line or a waiting point
STOP_HOLD = 1.0           # [s] standing at a stop sign before going on
YELLOW_DECEL = 3.5        # [m/s^2] a vehicle that would need more goes on yellow
LOOKAHEAD = 70.0          # [m]
T_GAP = 4.5               # [s] a priority vehicle this close to a crossing conflict is waited for
T_GAP_MERGE = 3.0         # [s] ... to a merge
APPROACH = 45.0           # [m] vehicles farther from a connector are not considered
DEADLOCK = 25.0           # [s] waiting for a conflict this long (not while held by its red light; counted once): only vehicles inside the zone count, and
                          # standing ones (a ring of waits, e.g. in a roundabout) only where their body is
                          # in its way
PED_CLEARANCE = 2.0       # [m] beside a vehicle's half lane on a crosswalk
BESIDE = 15.0             # [m] vehicles on connectors leaving the same lane are checked this far
PED_LOOK = 20.0           # [m] pedestrians on the road this far ahead are looked for
IMMINENT = 2.0            # [s] a vehicle this close to a conflict is always waited for
LC_BLOCKED = 3.0          # [s] held up by a stopped ego vehicle this long: pass it in the lane beside
STEP_OUT_LOOK = 2.0       # [s] a pedestrian does not step onto a crosswalk a vehicle would reach this soon
DETOUR_WAIT = 2.0         # [s] a pedestrian held up on a crosswalk by a standing vehicle this long steps round it
STANDING = 0.3            # [m/s] a vehicle slower than this stands (pedestrians step round it)
DETOUR_LOOK = 4.5         # [m] the walking line round it must be clear this far ahead
SIDESTEP = 0.8            # [m/s] sideways pace of a detour (and back to the walking line after it)
CHILDREN = 8             # in 100 of the people on foot are children (1.1-1.4 m, a little slower)
CHILD_HEIGHT = (1.1, 1.4)  # [m]
CHILD_PACE = 0.85
GROUPS = 15              # in 100 of the people on foot walk beside the one spawned before them (pairs: friends,
                         # a parent and a child; from its look, the others unchanged)
BESIDE_GAP = 0.6         # [m] between the two of a pair, side by side (the companion on the leader's left)
PAUSE_P = 0.08           # a pedestrian (not a cyclist) entering a sidewalk stops somewhere along it this share of the
                         # time (a look at the phone; a pair turns to face each other and talks) ...
PAUSE = (5.0, 30.0)      # [s] ... for this long
TURN_RATE = math.pi / 2  # [rad/s] a pair turning to face each other and back
PASS_SLOWER = 0.3        # [m/s] one this much slower than its pace just ahead on the sidewalk is passed ...
PASS_GAP = 0.55          # [m] ... this far beside it, within the walking side (offsets PASS_SIDE), where it is free
PASS_SIDE = (0.2, 1.1)   # [m] left of the walking line (the other half is the other way's)
JAYWALK_P = 0.04         # a pedestrian (not a cyclist) entering a sidewalk along a two-lane street crosses it
                         # mid-block (no crosswalk) this share of the time ...
JAYWALK_FROM = 15.0      # [m] ... where the street is this far from its junctions at least ...
JAYWALK_CLEAR = 9.0      # [m/s] ... when no vehicle (nor the ego) could reach the crossing before it is across at
                         # this speed (standing ones count from JAYWALK_STANDING) ...
JAYWALK_STANDING = 25.0  # [m]
JAYWALK_PATIENCE = 30.0  # [s] ... waiting at the kerb for that at most (then it walks on)
JAYWALK_PACE = 1.15      # hurrying across
LEAD_OFFSET = (0.25, 0.45)   # [m] the leader of a pair keeps this close to the walking line (room beside it)
CYCLISTS = 0.1            # share of the people on the sidewalks who ride a bicycle (as in Japan, on the sidewalk)
CYCLE_SPEED = (3.0, 4.2)  # [m/s]
BIKE_SIZE = (1.8, 0.6)    # [m] length, width of a cyclist's box
ROAD_CYCLISTS = 0.06      # share of the vehicles that are road cyclists (on the kerb lanes of multi-lane roads)
ROAD_CYCLE_SPEED = (4.0, 5.5)   # [m/s]
KERB_GAP = 0.5            # [m] between a road cyclist's box and the lane's kerb edge
LC_SLOW = 6.0             # [s] behind a slow vehicle this long: pass it
LC_BIKE = 1.5             # [s] behind a road cyclist this long: pass it ...
LC_BIKE_START = 3.0       # [m] ... this far into the lane at least
LC_BIKE_REST = 20.0       # [m] ... with this much of it left at least
LC_COOLDOWN = 10.0        # [s] between lane changes of a vehicle
LC_RATE = 1.0             # [m/s] lateral speed of a lane change
LC_ROOM = 4.0             # [m] room ahead to a standing lead a vehicle needs to swing out of its lane
EGO_MARGIN = 0.4          # [m] lateral margin to the ego box
EGO_RESTART = 2.0         # [m/s] a stopped ego clearing a junction is assumed to move off at this speed
BUS_DWELL = 15.0          # [s] a bus stands this long at a stop
BUS_RESERVE = 120.0       # [s] a stop it served is not served again for this long
BUS_STOP_GAP = 0.3        # [m] a bus's middle stands this close behind the stop's mark
BUS_RIDERS = 0.3          # a pedestrian walking past a bus stop waits for the bus this share of the time
BUS_PATIENCE = 240.0      # [s] then it walks on
BOARD_STEP = 1.2          # [s] one passenger on or off the bus this often (after the doors open)
DOOR_AHEAD = 2.5          # [m] a bus's door ahead of its middle (where the stop is on the sidewalk)
HIDDEN_Z = -50.0          # [m] the body of a pedestrian out of the world (aboard, inside): under the ground
ENTER_P = 0.12            # a pedestrian walking a sidewalk with a door ahead goes in this share of the time
INSIDE = (20.0, 120.0)    # [s] inside a building
LOT_PEOPLE = 16           # people placed in the parking lots at the start (times lot_walk)
DOOR_REACH = 8.0          # [m] doors farther from a sidewalk's walking line are not used
OVERTAKE_WAIT = 4.0       # [s] standing behind a standing taxi or bus this long before passing it
OVERTAKE_ABORT = 30.0     # [m] oncoming traffic this close ahead after all while not yet level with the one passed:
                          # back in behind it
OVERTAKE_SLOPE = 0.25     # sideways at most this times its speed (its heading off the lane by atan of it at most)
EGO_PASS_ROOM = 25.0      # [m] ahead of an ego facing it in its lane (passing one at the kerb): left free to go back in
OVERTAKE_RATE = 1.2       # [m/s] lateral speed out into the oncoming lane and back
OVERTAKE_ONCOMING = 10.0  # [m/s] the oncoming traffic's speed the clear stretch allows for
TAXI_STOP_P = 0.2         # a taxi stops at the kerb on this share of the kerb lanes it can
TAXI_DWELL = (8.0, 15.0)  # [s] standing there (passengers on or off)
TAXI_LANE = 50.0          # [m] kerb lanes at least this long (the stop mid-block, below)
TAXI_FROM = 20.0          # [m] its middle stands this far past the lane's start at least ...
TAXI_BEFORE = 25.0        # [m] ... and this far before its end (clear of the junctions' crosswalks)
TAXI_PULL = 0.3           # [m] between its box and the lane's kerb edge when pulled over
TAXI_PULL_RATE = 0.4      # [m/s] lateral speed pulling over and back
HAIL_REACH = (3.0, 40.0)  # [m] an empty taxi's kerb stop: someone walking the sidewalk there this far before it
                          # (alone, not busy) hails it: walks up to the kerb beside the stop, gets in, and gets out
                          # at the taxi's next kerb stop; an empty taxi stops only for someone (no one: drives on)
HAIL_SIDEWALK = 6.0       # [m] the sidewalk's walking line this close to the stop's kerb
HAIL_LATE = 20.0          # [s] the taxi waits this much longer for its passenger (then drives on)
HAIL_BOARD = 1.5          # [s] getting in or out
COURIER_REACH = 25.0      # [m] at a delivery stop the courier (one of the people, aboard its vehicle) gets out and
                          # takes a parcel to a door this close along the sidewalk beside it ...
COURIER_INSIDE = (10.0, 40.0)   # [s] ... is inside this long, comes back and gets in ...
COURIER_LATE = 240.0      # [s] ... the vehicle waiting this much longer than its dwell at most
PARKED_KINDS = (("sedan", 0.35), ("kei", 0.3), ("minivan", 0.15), ("suv", 0.1), ("van", 0.1))
PARKED_FROM = 30.0        # [m] a street-parked car stands this far past its lane's start at least (room to stop
                          # behind it well back, for one coming off the junction) ...
PARKED_ROOM = 45.0        # [m] a street-parked car stands this far before its lane's end at least (room to pass it:
                          # back in the own lane 15 m before the junction, a bus too, and the way back in)
PARKED_APART = 40.0       # [m] street-parked cars (two-lane streets, one per lane) stand this far from each other
                          # at least (also across the street: the traffic passes one in the oncoming lane)
DELIVERY_KINDS = ("truck", "kei_truck", "van")
DELIVERY_STOP_P = 0.12    # a delivery vehicle stops at the kerb on this share of the kerb lanes it can
AMBULANCE_FROM = 50      # with this many vehicles or more, one van is an ambulance (救急車: the GUI's beacons;
                         # it keeps to the rules like the others)
DELIVERY_DWELL = (30.0, 90.0)   # [s] unloading
KERB_KINDS = ("taxi",) + DELIVERY_KINDS

VEHICLE_TYPES = (       # kind, class, length, width, height, share
    ("sedan", ObjectClass.CAR, 4.5, 1.76, 1.45, 0.30),
    ("kei", ObjectClass.CAR, 3.4, 1.48, 1.68, 0.20),
    ("minivan", ObjectClass.CAR, 4.7, 1.72, 1.85, 0.11),
    ("suv", ObjectClass.CAR, 4.6, 1.85, 1.70, 0.08),        # a crossover SUV
    ("van", ObjectClass.CAR, 4.7, 1.70, 1.98, 0.05),        # a one-box van (ハイエース型)
    ("taxi", ObjectClass.CAR, 4.4, 1.70, 1.55, 0.09),
    ("truck", ObjectClass.TRUCK, 6.6, 2.05, 2.9, 0.07),
    ("kei_truck", ObjectClass.TRUCK, 3.39, 1.47, 1.78, 0.04),   # 軽トラ
    ("bus", ObjectClass.BUS, 9.0, 2.3, 3.0, 0.05),        # a mid-size city bus
    ("scooter", ObjectClass.MOTORCYCLE, 1.9, 0.8, 1.6, 0.06),   # a scooter (原付) and its rider
)
TURN_WEIGHTS = {"straight": 0.6, "near": 0.2, "far": 0.2, "": 1.0}


LONG_TURN = 6.0          # [m] vehicles at least this long (trucks, buses) sweep wide in a turn: ...
LONG_DIST = 4.5          # [m] ... two oncoming far turns of a junction or two movements from lanes side by side (no
                         # conflict for cars) whose centre lines come this close conflict when one of the two
                         # vehicles is that long
PINCH_CLASSES = {"truck": 1, "bus": 2}   # body sizes for pinches (the others: cars): each the largest of its kinds
PINCH_STEP = 1.0         # [m] pinches: where two vehicles of other lanes (oncoming lanes of a narrow street, a
PINCH_MARGIN = 0.1       # turn near the oncoming lane) would touch, their bodies (this far apart) sampled this often
PINCH_T = 6.0            # [s] one this close to a pinch it reaches first is waited for
PINCH_NEAR = 10.0        # [m] one this close to its stop line (even slow) will stand there
LANE_SPARE = 0.4         # [m] a lane at least this much wider than a vehicle it takes (else: another way)


@dataclass
class Ego:
    """The ego vehicle's box (centre, map frame), speed and yaw rate."""
    x: float
    y: float
    yaw: float
    length: float
    width: float
    speed: float
    yaw_rate: float = 0.0          # [rad/s] (its motion is extrapolated along the turn)
    curvature: float = 0.0         # [1/m] of its steering (the turn it restarts on when stopped)

    def corners(self) -> np.ndarray:
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        hl, hw = self.length / 2, self.width / 2
        loc = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]])
        return np.column_stack([self.x + c * loc[:, 0] - s * loc[:, 1], self.y + s * loc[:, 0] + c * loc[:, 1]])

    def distance(self, pts: np.ndarray) -> np.ndarray:
        """Distance of points to the box (0 inside)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        d = pts - np.array([self.x, self.y])
        u = np.abs(d[:, 0] * c + d[:, 1] * s) - self.length / 2
        v = np.abs(-d[:, 0] * s + d[:, 1] * c) - self.width / 2
        return np.hypot(np.maximum(u, 0.0), np.maximum(v, 0.0))


@dataclass
class Vehicle:
    id: int
    kind: str
    cls: int
    length: float
    width: float
    height: float
    color: int
    lane: int
    s: float                       # centre, along the lane
    v: float
    v_factor: float
    rng: random.Random
    route: List[int] = field(default_factory=list)
    go: Dict[int, bool] = field(default_factory=dict)   # stop lines passed on yellow (lane id)
    a: float = 0.0
    wait: float = 0.0              # [s] waiting for a conflict
    conflict_wait: bool = False    # the last acceleration yields to a conflict
    pinch_hold: bool = False       # holding at its stop line for a pinch beyond the junction
    yaw_rate: float = 0.0          # [rad/s] over the last step
    pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    indicator: int = 0             # 0 off, 1 left, 2 right
    lat: float = 0.0               # [m] offset from the lane's centre line (+ left): changing lanes
    from_lane: int = -1            # the lane it is changing from (still partly in it)
    blocked: float = 0.0           # [s] held up behind a stopped ego vehicle or a slow vehicle
    cooldown: float = 0.0          # [s] until it may change lanes again
    served: Dict[Tuple[int, float], float] = field(default_factory=dict)   # bus: stop -> when it left it
    at_stop: Optional[Tuple[int, float]] = None   # bus: the stop it stands at
    dwell: float = 0.0             # [s] bus: standing at that stop so far
    vmax: float = math.inf         # [m/s] its own top speed (a road cyclist)
    kerb_stop: Optional[float] = None   # taxi, delivery: s on its lane where it will stand at the kerb
    kerb_dwell: float = 0.0        # [s] taxi, delivery: how long it stands there
    kerb_wait: float = 0.0         # [s] taxi, delivery: standing there so far
    pull: float = 0.0              # [m] taxi, delivery: pulled over towards the kerb (>= 0)
    passing: int = -1              # the vehicle (id) it overtakes in the oncoming lane, -1: none
    passenger: int = -1            # taxi: the pedestrian (id) aboard, -1: none
    hailer: int = -1               # taxi: the pedestrian (id) it stops for, -1: none
    kerb_side: Optional[Tuple[int, float]] = None   # taxi, delivery: the sidewalk edge and its s beside its stop
    delivered: bool = False        # delivery: its courier went out at this stop
    parked: bool = False           # parked at the kerb for good (street parking): never moves
    over: float = 0.0              # [m] out towards the oncoming lane (>= 0)
    over_goal: float = 0.0
    sharp: bool = False            # out round one it stood close behind: steering more sharply (slowly)
    stuck: float = 0.0             # [s] standing behind a standing taxi or bus
    stop_since: Optional[float] = None   # standing at a stop sign since
    accel: float = ACCEL           # [m/s^2] its driver's (DRIVER_ACCEL)
    headway: float = HEADWAY       # [s] its driver's (DRIVER_HEADWAY)
    reaction: float = 0.0          # [s] its driver's (REACTION)
    free_since: Optional[float] = None   # [s] standing, free to move off since


@dataclass
class Pedestrian:
    id: int
    height: float
    look: int                      # clothes / build variant for the GUI
    edge: int
    forward: bool
    s: float
    v_des: float
    offset: float                  # [m] left of the walking direction
    rng: random.Random
    v: float = 0.0
    waiting: bool = False
    pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    z: float = 0.0                 # [m] the ground under it: kerb height on sidewalks
    yaw_rate: float = 0.0          # [rad/s] over the last step
    bike: bool = False             # a cyclist (on the walkways like the pedestrians, faster, a longer box)
    detour: float = 0.0            # [m] sideways on a crosswalk, round a vehicle standing on it
    detour_goal: float = 0.0
    blocked_since: Optional[float] = None   # [s] held up on a crosswalk by a vehicle ahead since
    bus_stop: int = -1             # the bus stop (index) it walks to and waits at
    at_bus_stop: bool = False      # standing there
    stop_wait: float = 0.0         # [s] waiting there so far
    aboard: int = -1               # the bus (vehicle id) it rides, -1: on foot
    from_stop: int = -1            # the stop it boarded at (it gets off at another)
    door: int = -1                 # the door (index) it walks to and goes in at
    indoor: int = 0                # 0 out, 1 walking to the door, 2 inside, 3 walking out
    door_t: float = 0.0            # [s] walking to or from the door so far
    out_at: float = 0.0            # [s] when it comes out again
    lead: int = -1                 # the pedestrian it walks beside (a pair; it does all it does), -1: none
    pause_s: float = -1.0          # where on its sidewalk it stops for a while (-1: nowhere)
    pause_for: float = 0.0         # [s] how long
    paused_at: Optional[float] = None   # [s] standing there since
    face: float = 0.0              # [rad] turned to its left (a pair's leader facing the other one while they talk)
    offset_goal: Optional[float] = None   # [m] the offset it steps over to (passing a slower one)
    jay: int = -1                  # the mid-block crossing (index on its edge) it takes, -1: none
    jay_state: int = 0             # 1 walking to it, 2 waiting at the kerb, 3 crossing
    jay_t: float = 0.0             # [s] waiting there so far / [m] across so far
    jay_path: Optional[Tuple[float, float, float, float]] = None   # crossing: from (x, y) to (x, y)
    jay_fwd: bool = True           # the way it walks on along the other side
    hail: int = -1                 # the taxi (id) it hailed, -1: none
    hail_state: int = 0            # 1 walking up to the kerb beside its stop, 2 waiting there
    hail_t: float = 0.0            # [s] waiting there so far
    courier: int = -1              # the delivery vehicle (id) whose courier it is, -1: none

    @property
    def hidden(self) -> bool:
        """Out of the world: aboard a bus or inside a building."""
        return self.aboard >= 0 or self.indoor == 2


def _same_way(a, b) -> bool:
    """Two road lanes heading the same way."""
    da, db = a.points[-1] - a.points[0], b.points[-1] - b.points[0]
    return float(np.dot(da, db)) > 0.0


class TrafficModel:
    def __init__(self, net: TrafficNetwork, vehicles: int, pedestrians: int, seed: int,
                 ego: Optional[Ego] = None, weather: str = "clear", street_parked: int = 0,
                 goal: Optional[Tuple[float, float]] = None, lot_walk: float = 0.0):
        self.net = net
        self.lot_walk = lot_walk       # share of the turns at a lot walk's end that take it (0: never)
        self.t = 0.0
        self.rng = random.Random(seed * 1_000_003 + 17)
        self.vehicles: List[Vehicle] = []
        self.pedestrians: List[Pedestrian] = []
        self.deadlock_breaks = 0       # waits for a conflict that hit DEADLOCK (quality metric)
        self._zone_cache: Dict[Tuple[int, int], float] = {}
        self._radius: Dict[int, float] = {}            # lane -> its tightest bend radius (_tightest)
        self._ring_lanes = {j: [ln.id for ln in net.lanes if ln.kind == "connector" and ln.junction == j]
                            for j in net.ring_capacity}
        jpts: Dict[int, List[np.ndarray]] = {}
        for ln in net.lanes:
            if ln.kind == "connector" and ln.junction >= 0:
                jpts.setdefault(ln.junction, []).append(ln.points)
        self._junction_pts = {j: np.vstack(p) for j, p in jpts.items()}
        self._junction_disc = {j: (p.mean(axis=0), float(np.max(np.hypot(*(p - p.mean(axis=0)).T))))
                               for j, p in self._junction_pts.items()}
        self._long_conflicts = self._close_connectors(net)   # lane -> [(other, s0, s1, o0, o1, merge)]
        self._ego_entered: Dict[int, float] = {}     # junction -> when the ego box entered it (while in it)
        side = 1.0 if net.drive_side == "left" else -1.0     # + left: the kerb side
        self._kerb_side = side
        self._kerb = {ln.id for ln in net.road_lanes if ln.adjacent and all(o * side < 0 for o in ln.adjacent.values())}
        self._bus_stops = self._stop_points()        # [(lane, s), sidewalk edge, its s, facing yaw]
        self._stop_index = {st[0]: k for k, st in enumerate(self._bus_stops)}
        self._edge_stops: Dict[int, List[int]] = {}
        for k, st in enumerate(self._bus_stops):
            self._edge_stops.setdefault(st[1], []).append(k)
        self._last_board: Dict[int, float] = {}      # bus id -> when a passenger last got on or off
        by_road: Dict[int, List[int]] = {}
        for ln in net.road_lanes:
            if ln.road >= 0:
                by_road.setdefault(ln.road, []).append(ln.id)
        self._opposite: Dict[int, int] = {}          # a two-lane road's lane -> the oncoming one
        for ids in by_road.values():
            if len(ids) == 2:
                a, b = (net.lanes[i] for i in ids)
                if float(np.dot(a.points[-1] - a.points[0], b.points[-1] - b.points[0])) < 0.0:
                    self._opposite[a.id], self._opposite[b.id] = b.id, a.id
        self._loops = {ln.id for ln in net.lanes if ln.kind == "connector" and len(ln.predecessors) == 1
                       and len(ln.successors) == 1 and self._turns_back(net.lanes[ln.predecessors[0]],
                                                                        net.lanes[ln.successors[0]])}
        self._loop_in = {net.lanes[q].predecessors[0]: q for q in self._loops}   # lane into a loop -> it
        self._pinches = self._pinch_zones(net)       # lane -> [(other, {(class, class): zones})]
        self._doors = self._door_points()            # [sidewalk edge, its s, the door's front (x, y)]
        self._jay = self._jaywalk_points()           # sidewalk edge -> [(its s, the other side's edge, its s)]
        self._edge_doors: Dict[int, List[int]] = {}
        for k, d in enumerate(self._doors):
            self._edge_doors.setdefault(d[0], []).append(k)
        self._companions: Dict[int, Pedestrian] = {}      # a pair's leader (id) -> the one beside it
        bikes = round(vehicles * ROAD_CYCLISTS) if self._kerb else 0   # among the vehicles
        self._spawn_road_cyclists(bikes, ego, random.Random(seed * 1_000_003 + 29))   # first: the kerb lanes only
        self._spawn_vehicles(vehicles - bikes, ego)
        self._parked_lanes: set = set()
        self._spawn_street_parked(street_parked, ego, random.Random(seed * 1_000_003 + 43), goal)
        parked = [Ego(*v.pose, v.length, v.width, 0.0) for v in self.vehicles if v.parked]
        if parked:                                       # no crossing through a parked car
            w = self.net.walkways
            def _clear(k, s0, k2, s2):
                a = np.array([np.interp(s0, w.edges[k]["s"], w.edges[k]["points"][:, i]) for i in (0, 1)])
                b = np.array([np.interp(s2, w.edges[k2]["s"], w.edges[k2]["points"][:, i]) for i in (0, 1)])
                pts = a + (b - a) * np.linspace(0.0, 1.0, 12)[:, None]
                return all(float(c.distance(pts).min()) > 1.5 for c in parked)
            self._jay = {k: [c for c in cs if _clear(k, *c)] for k, cs in self._jay.items()}
            self._jay = {k: cs for k, cs in self._jay.items() if cs}
        for v in self.vehicles:                          # the drivers (their own stream: no draws from the others)
            d = random.Random((seed * 1_000_003 + v.id) * 7919 + 31)
            v.accel = ACCEL * d.uniform(*DRIVER_ACCEL) * (HEAVY_ACCEL if v.cls in (int(ObjectClass.BUS), int(ObjectClass.TRUCK)) else 1.0)
            v.headway = d.uniform(*DRIVER_HEADWAY)
            v.reaction = d.uniform(*REACTION)
        speed, headway, pace = WEATHER_CARE.get(weather, (1.0, 0.0, 1.0))
        for v in self.vehicles:
            v.v_factor *= speed
            v.headway += headway
        self._spawn_pedestrians(pedestrians, ego)
        if lot_walk > 0.0:
            self._place_in_lots(int(round(LOT_PEOPLE * lot_walk)), ego, random.Random(seed * 1_000_003 + 61))
        for p in self.pedestrians:                       # (hurrying in the rain)
            if not p.bike:
                p.v_des *= pace
        free = [p for p in reversed(self.pedestrians) if not p.bike and p.lead < 0 and p.id not in self._companions]
        for v in self.vehicles:                          # a courier aboard each delivery vehicle (of the people)
            if v.kind in DELIVERY_KINDS and free:
                p = free.pop(0)
                p.aboard, p.courier, v.passenger = v.id, v.id, p.id
        for v in self.vehicles:
            v.pose = self._vehicle_pose(v)
        for p in self.pedestrians:
            p.pose = self._ped_pose(p)
            p.z = self._ped_z(p)
        for f in self._companions.values():
            self._follow(f)

    # ------------------------------------------------------------------ spawning
    def _spawn_vehicles(self, n: int, ego: Optional[Ego]) -> None:
        lanes = [ln for ln in self.net.road_lanes if ln.length > 15.0]
        if not lanes or n <= 0:
            return
        weights = [ln.length for ln in lanes]
        shares = [t[5] for t in VEHICLE_TYPES]
        placed: Dict[int, List[Tuple[float, float]]] = {}
        at: List[Tuple[float, float, float]] = []      # where they stand (any lane)
        for w in self.vehicles:                        # the road cyclists placed before
            placed.setdefault(w.lane, []).append((w.s, w.length))
            at.append((w.pose[0], w.pose[1], w.length))
        total = len(self.vehicles) + n
        tries = 0
        while len(self.vehicles) < total and tries < n * 200:
            tries += 1
            ln = self.rng.choices(lanes, weights)[0]
            kind, cls, L, W, H, _ = self.rng.choices(VEHICLE_TYPES, shares)[0]
            if ln.length < L + 8.0:
                continue
            s = self.rng.uniform(L / 2 + 1.0, ln.length - L / 2 - 1.0)
            if any(abs(s - s2) < (L + L2) / 2 + 7.0 for s2, L2 in placed.get(ln.id, [])):
                continue
            x, y, _ = ln.pose(s)
            if ego is not None and float(ego.distance(np.array([[x, y]]))[0]) < 15.0 + L / 2:
                continue
            if any(math.hypot(x - x2, y - y2) < (L + L2) / 2 + 3.0 for x2, y2, L2 in at):
                continue                                # e.g. a pocket and the lane it leaves, side by side
            vid = len(self.vehicles)
            rng = random.Random(self.rng.getrandbits(32))
            v0 = min(ln.speed_limit * 0.6, math.sqrt(2 * DECEL * max(ln.length - s - L / 2 - 3.0, 0.0)))
            self.vehicles.append(Vehicle(vid, kind, int(cls), L, W, H, self.rng.randrange(1 << 16), ln.id, s,
                                         v0, rng.uniform(0.85, 1.08), rng))
            placed.setdefault(ln.id, []).append((s, L))
            at.append((x, y, L))
        if len(self.vehicles) >= AMBULANCE_FROM:           # one van is an ambulance (no draw: the others stay)
            van = next((v for v in self.vehicles if v.kind == "van"), None)
            if van is not None:
                van.kind = "ambulance"

    def _spawn_street_parked(self, n: int, ego: Optional[Ego], rng: random.Random,
                             goal: Optional[Tuple[float, float]] = None) -> None:
        """Cars parked at the kerb for good: on two-lane streets (the traffic passes them in the
        oncoming lane), one per lane, mid-block like a taxi's stop, PARKED_APART from each other and
        clear of the moving vehicles, the ego and its goal (their own random stream)."""
        lanes = [ln for ln in self.net.road_lanes if ln.id in self._opposite and not ln.stops
                 and ln.length - PARKED_ROOM > PARKED_FROM]
        if not lanes or n <= 0:
            return
        weights = [ln.length for ln in lanes]
        kinds = {t[0]: t for t in VEHICLE_TYPES}
        spots: List[Tuple[float, float]] = []
        tries = 0
        while len(self._parked_lanes) < n and tries < n * 100:
            tries += 1
            ln = rng.choices(lanes, weights)[0]
            if ln.id in self._parked_lanes:
                continue
            kind, cls, L, W, H, _ = kinds[rng.choices([k for k, _ in PARKED_KINDS], [w for _, w in PARKED_KINDS])[0]]
            s = rng.uniform(PARKED_FROM, ln.length - PARKED_ROOM)
            x, y, _ = ln.pose(s)
            if any(math.hypot(x - a, y - b) < PARKED_APART for a, b in spots):
                continue
            if any(w.lane in (ln.id, self._opposite[ln.id]) and abs(w.s - s) < L / 2 + w.length / 2 + 20.0
                   for w in self.vehicles):
                continue                                    # (room to stop behind it for one coming)
            if ego is not None and float(ego.distance(np.array([[x, y]]))[0]) < 30.0:
                continue
            if goal is not None and math.hypot(x - goal[0], y - goal[1]) < 30.0:
                continue                                    # (room to stop at the goal, or to pass and return)
            v = Vehicle(len(self.vehicles), kind, int(cls), L, W, H, rng.randrange(1 << 16), ln.id, s, 0.0, 1.0,
                        random.Random(rng.getrandbits(32)), parked=True)
            v.kerb_stop, v.kerb_dwell, v.kerb_wait = s, math.inf, 1.0
            v.pull = max(ln.width / 2 - TAXI_PULL - W / 2, 0.0)
            v.pose = self._vehicle_pose(v)
            self.vehicles.append(v)
            self._parked_lanes.add(ln.id)
            spots.append((x, y))

    def _spawn_road_cyclists(self, n: int, ego: Optional[Ego], rng: random.Random) -> None:
        lanes = [self.net.lanes[k] for k in sorted(self._kerb) if self.net.lanes[k].length > 15.0]
        if not lanes or n <= 0:
            return
        weights = [ln.length for ln in lanes]
        L, W = BIKE_SIZE
        tries, placed = 0, 0
        while placed < n and tries < n * 200:
            tries += 1
            ln = rng.choices(lanes, weights)[0]
            s = rng.uniform(L / 2 + 1.0, ln.length - 30.0)
            x, y, _ = ln.pose(s)
            if ego is not None and float(ego.distance(np.array([[x, y]]))[0]) < 15.0 + L / 2:
                continue
            if any(math.hypot(x - q[0], y - q[1]) < (L + w.length) / 2 + 7.0
                   for w, q in ((w, self._vehicle_pose(w)) for w in self.vehicles)):
                continue
            vr = random.Random(rng.getrandbits(32))
            vmax = vr.uniform(*ROAD_CYCLE_SPEED)
            v = Vehicle(len(self.vehicles), "bicycle", int(ObjectClass.BICYCLE), L, W, 1.7, vr.randrange(1 << 16),
                        ln.id, s, vmax, 1.0, vr, vmax=vmax)
            v.pose = self._vehicle_pose(v)
            self.vehicles.append(v)
            placed += 1

    def _edge(self, v: Vehicle) -> float:
        """[m] a road cyclist's offset from its lane's centre line to the kerb side (+ left), or a
        taxi's or delivery vehicle's while pulled over."""
        if v.kind != "bicycle":
            return self._kerb_side * (v.pull - v.over)        # (out towards the oncoming lane: away from the kerb)
        return self._kerb_side * (max(self.net.lanes[v.lane].width / 2 - KERB_GAP - v.width / 2, 0.0) - v.over)

    def _vehicle_pose(self, v: Vehicle, lat_rate: float = 0.0) -> Tuple[float, float, float]:
        x, y, yaw = self.net.lanes[v.lane].pose(v.s)
        lat = v.lat + self._edge(v)
        if lat != 0.0:
            x, y = x - math.sin(yaw) * lat, y + math.cos(yaw) * lat
        if lat_rate != 0.0:
            yaw += math.atan2(lat_rate, max(v.v, 2.0))
        return x, y, yaw

    def _spawn_pedestrians(self, n: int, ego: Optional[Ego]) -> None:
        w = self.net.walkways
        side = [k for k, e in enumerate(w.edges) if e["kind"] == "sidewalk" and e["s"][-1] > 2.0]
        if not side or n <= 0:
            return
        weights = [w.edges[k]["s"][-1] * w.edges[k]["weight"] for k in side]
        tries = 0
        while len(self.pedestrians) < n and tries < n * 50:
            tries += 1
            k = self.rng.choices(side, weights)[0]
            e = w.edges[k]
            s = self.rng.uniform(0.0, e["s"][-1])
            rng = random.Random(self.rng.getrandbits(32))
            p = Pedestrian(len(self.pedestrians), rng.uniform(1.52, 1.86), rng.randrange(1 << 16), k,
                           rng.random() < 0.5, s, rng.uniform(1.05, 1.5), rng.uniform(0.25, 1.0), rng)
            if rng.random() < CYCLISTS:                  # its own stream: the others are unchanged
                p.bike, p.v_des = True, rng.uniform(*CYCLE_SPEED)
            elif p.look % 100 < CHILDREN:                # a child (from its look: no draw, the others unchanged)
                p.height = CHILD_HEIGHT[0] + (CHILD_HEIGHT[1] - CHILD_HEIGHT[0]) * ((p.look >> 8) % 16) / 15.0
                p.v_des *= CHILD_PACE
            pose = self._ped_pose(p)
            if ego is not None and float(ego.distance(np.array([pose[:2]]))[0]) < 6.0:
                continue
            p.v = p.v_des
            self.pedestrians.append(p)
        for p in self.pedestrians[1:]:                   # pairs (from the looks: no draws)
            q = self.pedestrians[p.id - 1]
            if ((p.look >> 4) % 100 >= GROUPS or p.bike or q.bike or q.lead >= 0 or q.id in self._companions):
                continue
            p.lead = q.id
            self._companions[q.id] = p
            q.offset = LEAD_OFFSET[0] + (LEAD_OFFSET[1] - LEAD_OFFSET[0]) * ((q.look >> 4) % 16) / 15.0
            p.offset = q.offset + BESIDE_GAP
            q.v_des = min(q.v_des, p.v_des)              # at the slower one's pace
            q.v = p.v = q.v_des

    def _place_in_lots(self, n: int, ego: Optional[Ego], rng: random.Random) -> None:
        """Move ``n`` of the pedestrians walking alone (not cyclists, not pairs) onto the walkways
        through the parking lots, anywhere along them (their own random stream): people already
        among the parked cars when it starts."""
        w = self.net.walkways
        lots = [k for k, e in enumerate(w.edges) if e["kind"] == "lot"]
        if not lots or n <= 0:
            return
        alone = [p for p in self.pedestrians if not p.bike and p.lead < 0 and p.id not in self._companions]
        for p in alone[:n * 3]:
            if n <= 0:
                break
            k = rng.choice(lots)
            edge, s0, fwd = p.edge, p.s, p.forward
            p.edge, p.forward = k, rng.random() < 0.5
            p.s = rng.uniform(1.0, float(w.edges[k]["s"][-1]) - 1.0)
            pose = self._ped_pose(p)
            if ego is not None and float(ego.distance(np.array([pose[:2]]))[0]) < 6.0:
                p.edge, p.s, p.forward = edge, s0, fwd                   # (not under the ego: stays where it was)
                continue
            n -= 1

    # ------------------------------------------------------------------ stepping
    def step(self, dt: float, ego: Optional[Ego] = None) -> None:
        """Advance by ``dt`` [s] (the ego at the start of the step)."""
        t = self.t
        occ: Dict[int, List[Vehicle]] = {}
        for v in self.vehicles:
            occ.setdefault(v.lane, []).append(v)
            if v.from_lane >= 0:                     # changing lanes: still in the way of the old lane
                occ.setdefault(v.from_lane, []).append(v)
        for lst in occ.values():
            lst.sort(key=lambda q: q.s)
        changed = False
        driving = [v for v in self.vehicles if not v.parked]      # (the street-parked ones stand for good)
        for v in driving:
            lane = v.lane
            self._maybe_change_lane(v, occ, ego, dt)
            changed = changed or v.lane != lane
        if changed:                                  # the snapshot after the lane changes
            occ = {}
            for v in self.vehicles:
                occ.setdefault(v.lane, []).append(v)
                if v.from_lane >= 0:
                    occ.setdefault(v.from_lane, []).append(v)
            for lst in occ.values():
                lst.sort(key=lambda q: q.s)
        self._track_ego(ego, t)
        for v in driving:
            self._maybe_overtake(v, occ, ego, dt)
        for v in driving:                            # decisions everyone else reads, before any acceleration
            self._extend_route(v, LOOKAHEAD + v.length / 2)
            self._decide_yellow(v, t)
        on_cw: Dict[int, List[Pedestrian]] = {}
        walking = [p for p in self.pedestrians if not p.hidden]     # (not aboard a bus or inside)
        for p in walking:
            e = self.net.walkways.edges[p.edge]
            if e["kind"] == "crosswalk" and not p.waiting:
                on_cw.setdefault(e["crosswalk"], []).append(p)
        by_edge: Dict[Tuple[int, bool], List[Pedestrian]] = {}
        for p in walking:
            by_edge.setdefault((p.edge, p.forward), []).append(p)
        on_road = np.array([p.pose[:2] for p in walking if p.z == 0.0]).reshape(-1, 2)
        accs = [self._accel(v, occ, on_cw, ego, t, on_road) for v in driving]
        cars = [v for v in self.vehicles if v.kind != "bicycle"]      # (for people on the sidewalks: one over its edge)
        self._car_xy = np.array([v.pose[:2] for v in cars]).reshape(-1, 2)
        self._cars = cars
        movers = [p for p in walking if p.lead < 0]                  # (the one beside a leader does as it does)
        ped_v = [self._ped_speed(p, by_edge[(p.edge, p.forward)], ego, t) for p in movers]
        for v, a in zip(driving, accs):
            self._advance(v, a, dt)
            if v.at_stop is not None:                # a bus at its stop: passengers on and off
                v.dwell += dt
                if v.dwell >= BUS_DWELL:
                    v.served[v.at_stop] = t + dt
                    v.at_stop, v.dwell = None, 0.0
            else:
                v.dwell = 0.0
            if v.kerb_stop is not None and abs(v.kerb_stop - v.s) < BUS_STOP_GAP + 0.5 and v.v < 0.05:
                v.kerb_wait += dt                    # at the kerb: passengers on or off, unloading
                if v.kind == "taxi":
                    self._taxi_passengers(v, t + dt)
                elif v.kind in DELIVERY_KINDS:
                    self._courier(v, t + dt)
                late = v.hailer >= 0 and v.kerb_wait < v.kerb_dwell + (
                    HAIL_LATE if v.kind == "taxi" else COURIER_LATE)    # waiting for its passenger or courier
                passed = any(w.passing == v.id for w in self.vehicles)   # one passing it: stand till it is by
                if v.kerb_wait >= v.kerb_dwell and not late and not passed:
                    if v.hailer >= 0:                # did not come: on without it
                        q = self.pedestrians[v.hailer]
                        q.hail, q.hail_state, q.courier, v.hailer = -1, 0, -1, -1
                    v.kerb_stop, v.kerb_wait = None, 0.0
        for p, sp in zip(movers, ped_v):
            self._walk(p, sp, dt, t + dt)
        self._passengers(t + dt)
        for p in self.pedestrians:                   # inside long enough: out of the door again
            if p.indoor == 2 and t + dt >= p.out_at:
                d = self._doors[p.door]
                p.indoor, p.door_t = 3, 0.0
                p.forward = random.Random(p.id * 7919 + int((t + dt) * 20)).random() < 0.5
                w = self.vehicles[p.courier] if 0 <= p.courier < len(self.vehicles) else None
                if w is not None and w.hailer == p.id and w.kerb_side is not None:
                    p.forward = w.kerb_side[1] >= d[1]          # a courier: back towards its vehicle
                p.s = d[1] if p.forward else self.net.walkways.edges[d[0]]["s"][-1] - d[1]
                p.waiting, p.detour, p.detour_goal, p.blocked_since = False, 0.0, 0.0, None
        for f in self._companions.values():
            self._follow(f, dt)
        for p in self.pedestrians:                   # a taxi no longer stopping for them: on
            if p.hail >= 0:
                w = self.vehicles[p.hail] if p.hail < len(self.vehicles) else None
                if w is None or w.id != p.hail or w.hailer != p.id:
                    p.hail, p.hail_state = -1, 0
        self.t = t + dt

    # ------------------------------------------------------------------ vehicles
    def _maybe_change_lane(self, v: Vehicle, occ, ego: Optional[Ego], dt: float) -> None:
        """Change to a lane beside it (same road and direction) to pass a stopped ego vehicle
        (after LC_BLOCKED) or a slow vehicle (after LC_SLOW; a road cyclist after LC_BIKE),
        where the target lane has room; never near the junctions (closer behind a cyclist:
        it is slow, so the change is done sooner) or while changing."""
        ln = self.net.lanes[v.lane]
        ahead = [w for w in occ.get(v.lane, []) if w is not v and 0.0 < w.s - v.s < 30.0 and w.lane == v.lane]
        lead = min(ahead, key=lambda q: q.s) if ahead else None
        bike = lead is not None and lead.kind == "bicycle"
        start, rest = (LC_BIKE_START, LC_BIKE_REST) if bike else (10.0, 35.0)
        if (not ln.adjacent or v.lat != 0.0 or v.cooldown > 0.0 or v.s < start or ln.length - v.s < rest
                or v.kind == "bicycle" or v.kerb_stop is not None or v.pull > 0.0):
            # (a road cyclist keeps to the kerb, a taxi to its stop there)
            v.blocked = 0.0
            return
        if v.kind == "bus":                          # a bus keeps to the kerb lane with the stops
            v.blocked = 0.0
            if not ln.stops:
                for target in sorted(ln.adjacent):
                    if self.net.lanes[target].stops and self._lane_has_room(v, target, ego):
                        v.from_lane, v.lane, v.lat = v.lane, target, -ln.adjacent[target]
                        v.route, v.cooldown = [], LC_COOLDOWN
                        return
            return
        front = v.length / 2
        held = False
        if ego is not None and ego.speed < 1.0:
            ob = self._box_obstacle(v, [(v.lane, -v.s)], front, ego)
            held = ob is not None and ob[0] < 25.0
        slow = False
        if bike:
            slow = lead.v < ln.speed_limit * v.v_factor - 1.0 and lead.v < v.v + 1.0
        elif lead is not None:
            w = lead
            slow = w.v < ln.speed_limit * v.v_factor - 3.0 and w.v < v.v + 1.0 and w.s < ln.length - 40.0
        v.blocked = v.blocked + dt if (held or slow) else 0.0
        if v.blocked < (LC_BLOCKED if held else (LC_BIKE if bike else LC_SLOW)):
            return
        if lead is not None and lead.v < 1.0 and lead.s - lead.length / 2 - (v.s + front) < LC_ROOM:
            return                                   # too close to swing out without touching it
        for target, off in sorted(ln.adjacent.items(), key=lambda kv: kv[0]):
            if self._lane_has_room(v, target, ego):
                v.from_lane, v.lane, v.lat = v.lane, target, -off
                v.route = []
                v.blocked, v.cooldown = 0.0, LC_COOLDOWN
                return

    def _lane_has_room(self, v: Vehicle, target: int, ego: Optional[Ego]) -> bool:
        for w in self.vehicles:
            if w is v or (w.lane != target and w.from_lane != target):
                continue
            behind = v.s - w.s
            need_back = v.length / 2 + w.length / 2 + 6.0 + max(w.v - v.v, 0.0) * 2.5
            need_front = v.length / 2 + w.length / 2 + 6.0
            if -need_front < behind < need_back:
                return False
        if ego is not None:                            # the ego vehicle in that lane, near or coming
            ln = self.net.lanes[target]
            near = (ln.s > v.s - v.length - 8.0 - ego.speed * 2.5) & (ln.s < v.s + v.length + 8.0)
            if near.any() and float(ego.distance(ln.points[near]).min()) < v.width / 2 + 0.3:
                return False
        return True

    def _extend_route(self, v: Vehicle, ahead: float) -> List[Tuple[int, float]]:
        """The lanes of the vehicle's route with the distance from its centre to their start."""
        lanes = self.net.lanes
        path = [(v.lane, -v.s)]
        dist = lanes[v.lane].length - v.s
        k = 0
        while dist < ahead:
            if k >= len(v.route):
                last = path[-1][0] if k == 0 else v.route[-1]
                succ = lanes[last].successors
                if not succ:
                    break
                ws = [TURN_WEIGHTS.get(lanes[q].turn, 1.0) for q in succ]
                if v.kind == "bicycle":                # a road cyclist stays on the kerb lanes if it can
                    keep = [float(q in self._kerb or any(n in self._kerb for n in lanes[q].successors)) for q in succ]
                    if any(keep):
                        ws = [w * k for w, k in zip(ws, keep)]
                fits = [float(self._fits(v, q)) for q in succ]      # a bus or a truck: not into a lane too narrow
                if any(fits) and not all(fits):
                    ws = [w * f for w, f in zip(ws, fits)]
                v.route.append(succ[0] if len(succ) == 1 else v.rng.choices(succ, ws)[0])
            nxt = v.route[k]
            path.append((nxt, dist))
            dist += lanes[nxt].length
            k += 1
        return path

    def _fits(self, v: Vehicle, q: int) -> bool:
        """The lane ``q`` (a connector: the lane it leads into) is ``LANE_SPARE`` wider than the
        vehicle, or as much as a long body swings out on its tightest bend (an estimated lane graph
        has lanes of 2.2 m on narrow streets and bends of a few metres: a bus or a truck and the
        oncoming traffic would not pass)."""
        ln = self.net.lanes[q]
        if ln.kind == "connector" and ln.successors:
            ln = self.net.lanes[ln.successors[0]]
        swing = v.length ** 2 / (8.0 * self._tightest(ln))     # a long body's ends out of the lane on a bend
        return ln.width >= v.width + max(LANE_SPARE, swing)

    def _tightest(self, ln) -> float:
        """The lane's tightest bend radius [m] (heading change over 10 m)."""
        r = self._radius.get(ln.id)
        if r is None:
            p = ln.points
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
            r = 1e9
            if s[-1] > 10.0:
                t = np.arange(0.0, s[-1], 0.5)
                x, y = np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])
                a = np.arctan2(np.diff(y), np.diff(x))
                turn = np.abs(np.angle(np.exp(1j * (a[20:] - a[:-20]))))
                if turn.size and turn.max() > 1e-6:
                    r = 10.0 / float(turn.max())
            self._radius[ln.id] = r
        return r

    def _pedestrian_obstacle(self, v: Vehicle, path, front: float, on_road: np.ndarray):
        """The first pedestrian on the road (not on a sidewalk) in this vehicle's swept
        corridor ahead (wider for long vehicles)."""
        if not len(on_road):
            return None
        x, y, _ = v.pose
        near = on_road[np.hypot(on_road[:, 0] - x, on_road[:, 1] - y) < PED_LOOK + v.length]
        if not len(near):
            return None
        half = v.width / 2 + 0.6 + 0.15 * max(v.length - 5.0, 0.0)
        lanes = self.net.lanes
        for lid, off in path:
            ln = lanes[lid]
            d = off + ln.s - front
            m = (d > -front) & (d < PED_LOOK)
            if not m.any():
                continue
            pts = ln.points[m]
            dist = np.min(np.linalg.norm(pts[:, None, :] - near[None, :, :2], axis=2), axis=1)
            hit = np.nonzero(dist < half)[0]
            if len(hit):
                return (float(d[m][hit[0]]) - 1.0, 0.0, STOP_GAP)
            if off > PED_LOOK:
                break
        return None

    def _accel(self, v: Vehicle, occ, on_cw, ego: Optional[Ego], t: float, on_road=np.zeros((0, 2))) -> float:
        net = self.net
        lanes = net.lanes
        front = v.length / 2
        path = self._extend_route(v, LOOKAHEAD + front)
        obstacles: List[Tuple[float, float, float]] = []      # gap from the front, its speed, standstill gap
        conflict_wait = False
        held = False
        # vehicles ahead on the route, and vehicles on connectors leaving the same lane (or on the
        # other lane where a road splits: a right-turn pocket) whose body is still in this vehicle's
        # corridor (long vehicles sweep wide on turns; the split lanes start side by side)
        for lid, off in path:
            split = lanes[lid].kind == "connector" or any(len(lanes[q].successors) > 1 for q in lanes[lid].predecessors)
            if split and -BESIDE < off < APPROACH:
                for pred in lanes[lid].predecessors:
                    for sib in lanes[pred].successors:
                        for w in occ.get(sib, []) if sib != lid else ():
                            if w.s < BESIDE + w.length:
                                ob = self._box_obstacle(v, path, front, Ego(*w.pose, w.length, w.width, w.v))
                                if ob is not None:
                                    obstacles.append(ob)
            ahead = [w for w in occ.get(lid, []) if w is not v and off + w.s > 0.0 and w.id != v.passing]
            if lid == v.lane:
                ahead = [w for w in ahead if w.s > v.s]
            if ahead:
                w = ahead[0]
                at_kerb = w.kerb_wait > 0.0 or w.pull > 0.0 or (w.kind == "bus" and w.at_stop is not None)
                # behind one standing at the kerb (or a bus at its stop): room to pull out round it
                room = self._pass_room(v, w) + 1.0 if at_kerb else MIN_GAP
                obstacles.append((off + w.s - w.length / 2 - front, w.v, room))
                break
        if v.kerb_stop is not None:                   # a taxi or delivery: its stop at the kerb (its middle there)
            obstacles.append((v.kerb_stop - v.s, 0.0, BUS_STOP_GAP))
        # a bus: the next stop on its lane it has not served lately (its middle at the stop)
        if v.kind == "bus":
            v.at_stop = None
            for lid, off in path:
                key = next(((lid, st) for st in lanes[lid].stops if off + st > -1.0 and
                            t - v.served.get((lid, st), -1e9) > BUS_RESERVE), None)
                if key is not None:
                    gap = off + key[1]
                    obstacles.append((gap, 0.0, BUS_STOP_GAP))
                    if gap < BUS_STOP_GAP + 0.5 and v.v < 0.05:
                        v.at_stop = key
                    break
        # signals at stop lines (road lanes ending at a signalised junction), stop signs
        for lid, off in path:
            ln = lanes[lid]
            if ln.kind == "road" and ln.stop_sign:
                gap = off + ln.length - front
                if gap >= 0.0 and not v.go.get(lid):
                    obstacles.append((gap, 0.0, STOP_GAP))
                continue
            if ln.kind != "road" or not ln.group:
                continue
            gap = off + ln.length - front
            if gap < 0.0:
                continue                      # over the line: committed
            if net.signals.vehicle(ln.group, t) == GREEN or v.go.get(lid):
                continue
            obstacles.append((gap, 0.0, STOP_GAP))
            if gap < STOP_GAP + 1.0:
                held = True                   # standing at its red (or yellow) light: not waiting for a conflict
        # junction conflicts, crosswalks, a full exit lane
        for idx, (lid, off) in enumerate(path):
            ln = lanes[lid]
            if ln.kind != "connector" or off > APPROACH:
                continue
            ob = self._ego_crossing(v, ln, off, front, ego, t)
            if ob is not None and ob[0] > -1.0:
                obstacles.append(ob)
                conflict_wait = True
            long_v = v.length >= LONG_TURN
            for (other, s0, s1, o0, o1, merge, close) in ([c + (False,) for c in ln.conflicts] +
                                                          [c + (True,) for c in self._long_conflicts.get(lid, ())]):
                my_front = front - off                          # s of my front on this connector
                my_rear = -v.length / 2 - off
                if my_rear > s1:
                    continue
                inside = my_front >= s0
                if (inside and ln.junction in self._ring_lanes) or v.wait > DEADLOCK:   # round a ring or
                    # undoing a lock: mind the bodies there (elsewhere the one in the zone goes first)
                    for w in occ.get(other, []):
                        if w.s + w.length / 2 >= o0 and w.s - w.length / 2 <= o1:
                            ob = self._box_obstacle(v, path, front, Ego(*w.pose, w.length, w.width, w.v))
                            if ob is not None:
                                obstacles.append(ob)
                if inside:
                    continue
                t_v = (s0 - my_front) / max(v.v, 0.5)
                for w, w_front in self._approaching(other, occ, t):
                    if close and not long_v and w.length < LONG_TURN:
                        continue                                # close side by side: two cars pass
                    w_rear = w_front - w.length
                    if w_rear > o1:
                        continue
                    if w_front >= o0:                           # it is in the zone
                        if v.wait > DEADLOCK and w.v < 0.1:
                            ob = self._box_obstacle(v, path, front, Ego(*w.pose, w.length, w.width, w.v))
                            if ob is not None:                  # stuck both: wait only if it is in the way
                                obstacles.append(ob)
                                conflict_wait = True
                            continue
                        must = True
                    else:
                        t_w = (o0 - w_front) / max(w.v, 0.5)
                        if v.wait > DEADLOCK and t_w > IMMINENT:
                            continue                            # waited long: only imminent ones
                        prio = (lanes[other].rank > ln.rank or
                                (lanes[other].rank == ln.rank and (t_w, w.id) < (t_v, v.id)))
                        must = prio and t_w < (T_GAP_MERGE if merge else T_GAP)
                    if must:                                    # wait before the zone (corners included),
                        first = s0 if close else self._first_zone(ln, other)   # of the whole carriageway it comes on
                        at = first if first > my_front else s0
                        if ln.turn != "far":                    # not standing in an earlier one (blocking
                            back = at - 1.0 - v.length          # its traffic): before it (a far turn waits
                            at = min([c[1] for c in ln.conflicts   # in the middle for the oncoming traffic)
                                      if my_front < c[1] < at and c[2] > back], default=at)
                        obstacles.append((off + at - front - (2.0 if ln.turn == "far" else 1.0), 0.0, STOP_GAP))
                        conflict_wait = True
                        break
            for (cw, s0, s1, pt) in ln.crossings:
                peds = on_cw.get(cw)
                if not peds:
                    continue
                if front - off > s1:
                    continue
                pts = net.crosswalks[cw]["points"]
                along = (pts[1] - pts[0]) / max(np.linalg.norm(pts[1] - pts[0]), 1e-9)
                t_clear = (s1 - (front - off) + v.length) / max(v.v, 1.0)   # until this vehicle is across
                band = ln.width / 2 + PED_CLEARANCE + 0.5 * max(v.length - 5.0, 0.0)   # long vehicles sweep wider
                for p in peds:
                    d0 = float(np.dot(np.asarray(p.pose[:2]) - pt, along))
                    d1 = d0 + p.v * float(math.cos(p.pose[2]) * along[0] + math.sin(p.pose[2]) * along[1]) * t_clear
                    if min(abs(d0), abs(d1)) < band or d0 * d1 < 0.0:
                        if off + s0 - front - 1.0 > -1.0:
                            obstacles.append((off + s0 - front - 1.0, 0.0, STOP_GAP))
                        break
            if idx > 0 and lanes[path[idx - 1][0]].kind == "road" and ln.successors:
                stop_gap = off - front                          # the stop line: the connector's start
                ring = self._ring_lanes.get(ln.junction)
                if stop_gap > 0.3 and ring is not None and sum(
                        len(occ.get(q, [])) for q in ring) >= net.ring_capacity[ln.junction]:
                    obstacles.append((stop_gap, 0.0, STOP_GAP))  # a roundabout as full as it may be: wait
                if stop_gap > 0.3:
                    exit_lane = lanes[ln.successors[0]]
                    room = min([w.s - w.length / 2 for w in occ.get(exit_lane.id, [])], default=exit_lane.length)
                    for q in exit_lane.predecessors:            # vehicles on their way into it take room too
                        room -= sum(w.length + MIN_GAP for w in occ.get(q, []) if w is not v)
                    if room < v.length + MIN_GAP:
                        obstacles.append((stop_gap, 0.0, STOP_GAP))
            break                                               # only the next connector
        v.pinch_hold = False
        for idx, (lid, off) in enumerate(path):                 # pinches with other lanes (narrow streets)
            if off > APPROACH:
                break
            gap = self._pinch_wait(v, path, front, occ, idx, lid, off, t)
            if gap is not None:
                obstacles.append((gap, 0.0, 0.5))
                conflict_wait = True
        for idx, (lid, off) in enumerate(path):                 # a dead end's turning loop: one at a time
            if off > APPROACH:
                break
            if lid in self._loop_in:
                gap = self._loop_wait(v, path, front, occ, idx)
                if gap is not None:
                    obstacles.append((gap, 0.0, 0.5))
                    conflict_wait = True
                break
        if ego is not None:
            box = ego
            hx, hy = math.cos(v.pose[2]), math.sin(v.pose[2])
            own = self.net.lanes[v.lane]
            if (own.kind != "connector" and hx * math.cos(ego.yaw) + hy * math.sin(ego.yaw) < -0.7
                    and min(math.hypot(px - ego.x, py - ego.y) for px, py, _ in
                            (own.pose(min(own.length, v.s + k)) for k in range(0, 61, 2))) < 0.75 * own.width):
                # facing it, out in this lane (to pass one at the kerb, as the overtakers; not one coming
                # the other way in its own lane, nor across a junction): its box stretched ahead by the way
                # it has to go to be back in its lane, which this traffic leaves it
                c, sn = math.cos(ego.yaw), math.sin(ego.yaw)
                box = Ego(ego.x + c * EGO_PASS_ROOM / 2, ego.y + sn * EGO_PASS_ROOM / 2, ego.yaw,
                          ego.length + EGO_PASS_ROOM, ego.width, ego.speed)
            ob = self._box_obstacle(v, path, front, box)
            if ob is not None:
                obstacles.append(ob)
        for w in self._overtakers:                     # out in the oncoming lane: in that traffic's way, as far as
            if w is not v and w.id != v.passing:       # where it goes back in (room left to finish passing)
                ob = self._box_obstacle(v, path, front, self._passing_box(w))
                if ob is not None:
                    obstacles.append(ob)
        if v.over > 0.3 and not self._level(v):        # out in the oncoming lane, not yet level with the one it
            for box in self._oncoming(v, ego):         # passes (or going back in): that lane's traffic (and the ego)
                                                       # in its way, as seen from its own lane's centre line (once
                                                       # level, it goes on: the oncoming traffic waits for it)
                ob = self._box_obstacle(v, path, front, box)
                if ob is not None:
                    obstacles.append(ob)
        ob = self._pedestrian_obstacle(v, path, front, on_road)
        if ob is not None:
            obstacles.append(ob)
        v0 = self._desired_speed(v, path, front)
        acc = v.accel
        a = acc * (1.0 - (v.v / max(v0, 0.1)) ** 4) if v.v < v0 * 1.5 else -DECEL
        for gap, vo, s0g in obstacles:
            if gap <= 0.05:
                a = min(a, -MAX_DECEL)
                continue
            s_star = s0g + v.v * v.headway + v.v * (v.v - vo) / (2 * math.sqrt(acc * DECEL))
            a = min(a, acc * (1.0 - (v.v / max(v0, 0.1)) ** 4 - (max(s_star, s0g) / gap) ** 2))
        v.conflict_wait = conflict_wait and not held
        queue = lanes[v.lane].kind == "road" and lanes[v.lane].group and not conflict_wait
        if v.v < 0.05 and a > 0.0 and queue:           # standing at a light (in its queue), free to go: after
                                                       # its reaction time (not where it gives way: a yield
                                                       # decided again each step would never start it)
            v.free_since = t if v.free_since is None else v.free_since
            if t - v.free_since < v.reaction:
                a = 0.0
        elif v.v < 0.05 or not queue:
            v.free_since = None
        return max(a, -MAX_DECEL)

    def _decide_yellow(self, v: Vehicle, t: float) -> None:
        """At its own stop line: a vehicle too close to stop comfortably on yellow goes (and
        the decision holds for this passage); on green the decision is cleared."""
        ln = self.net.lanes[v.lane]
        if ln.kind == "road" and ln.stop_sign:             # stood at the stop sign long enough: go on
            gap = ln.length - v.s - v.length / 2
            if gap < STOP_GAP + 1.5 and v.v < 0.1:
                v.stop_since = t if v.stop_since is None else v.stop_since
                if t - v.stop_since >= STOP_HOLD:
                    v.go[ln.id] = True
            else:
                v.stop_since = None
            return
        if ln.kind != "road" or not ln.group:
            return
        gap = ln.length - v.s - v.length / 2
        state = self.net.signals.vehicle(ln.group, t)
        if state == GREEN:
            v.go.pop(ln.id, None)
        elif state == YELLOW and gap >= 0.0 and v.v * v.v > 2 * YELLOW_DECEL * gap:
            v.go[ln.id] = True

    def _track_ego(self, ego: Optional[Ego], t: float) -> None:
        """Which junctions the ego box is in, and since when."""
        inside = set()
        if ego is not None:
            for j, (c, r) in self._junction_disc.items():
                if math.hypot(ego.x - c[0], ego.y - c[1]) < r + ego.length and \
                        float(np.min(ego.distance(self._junction_pts[j]))) < 0.3:
                    inside.add(j)
        self._ego_entered = {j: self._ego_entered.get(j, t) for j in inside}

    def _ego_crossing(self, v: Vehicle, ln, off: float, front: float, ego: Optional[Ego], t: float):
        """The ego vehicle about to cross this connector (its motion extrapolated over T_GAP at
        its speed and yaw rate: a car finishing a turn through the junction sweeps round it, not
        straight on): wait at the stop line (the connector's start), or None. A stopped ego counts
        only while it clears the junction (in it since before this vehicle's green began): it is
        assumed to move off at ``EGO_RESTART`` on the turn of its steering. Only a vehicle that has not
        entered the junction waits for it so: one already in the junction does not stop in the
        ego's way (it reacts to the ego only in its corridor, ``_box_obstacle``), which would
        lock both. Ego traffic in this vehicle's own direction is car following."""
        if ego is None or off - front < 0.5:
            return None
        speed, yaw_rate = ego.speed, ego.yaw_rate
        if speed < 0.3:
            entered = self._ego_entered.get(ln.junction)
            src = self.net.lanes[ln.predecessors[0]] if ln.predecessors else None
            since = self.net.signals.green_since(src.group, t) if src is not None and src.group else None
            if entered is None or since is None or entered >= since:
                return None
            speed, yaw_rate = EGO_RESTART, EGO_RESTART * ego.curvature
        my_front = front - off
        pts, ss = ln.points, ln.s
        m = ss > my_front
        if not m.any():
            return None
        pts, ss, hs = pts[m], ss[m], ln.heading[m]
        c = pts.mean(axis=0)
        if math.hypot(ego.x - c[0], ego.y - c[1]) > speed * T_GAP + 40.0:
            return None
        reach = v.width / 2 + 0.6
        fx, fy, fyaw = ego.x, ego.y, ego.yaw
        for tau in np.arange(0.0, T_GAP + 1e-9, 0.25):
            if tau > 0.0:                                    # constant speed and yaw rate (a quarter turn at most)
                fyaw = ego.yaw + max(min(yaw_rate * tau, math.pi / 2), -math.pi / 2)
                mid = fyaw - (fyaw - ego.yaw) * 0.125 / tau     # heading over the last 0.25 s (midpoint)
                fx, fy = fx + math.cos(mid) * speed * 0.25, fy + math.sin(mid) * speed * 0.25
            fut = Ego(fx, fy, fyaw, ego.length, ego.width, speed)
            hit = np.nonzero(fut.distance(pts) < reach)[0]
            for k in hit:
                if math.cos(fyaw - hs[k]) > 0.85:         # same direction there: following, not crossing
                    continue
                return (off - front - 0.5, 0.0, STOP_GAP)
        return None

    @staticmethod
    def _close_connectors(net) -> Dict[int, List[Tuple[int, float, float, float, float, bool]]]:
        """Pairs of connectors of a junction (not conflicting already) whose centre lines come closer
        than LONG_DIST: oncoming far turns, and movements from or into lanes side by side (e.g. one
        straight on, one turning beside it); with their zones: conflicts for long vehicles."""
        out: Dict[int, List[Tuple[int, float, float, float, float, bool]]] = {}
        by_junction: Dict[int, list] = {}
        for ln in net.lanes:
            if ln.kind == "connector" and ln.junction >= 0:
                by_junction.setdefault(ln.junction, []).append(ln)
        for group in by_junction.values():
            for x, a in enumerate(group):
                known = {c[0] for c in a.conflicts}
                for b in group[x + 1:]:
                    if b.id in known or a.predecessors == b.predecessors or not a.predecessors or not b.predecessors:
                        continue
                    pa, pb = net.lanes[a.predecessors[0]], net.lanes[b.predecessors[0]]
                    beside = pb.id in pa.adjacent                                   # from lanes side by side
                    if a.successors and b.successors:                               # or into them
                        beside = beside or b.successors[0] in net.lanes[a.successors[0]].adjacent
                    if not (a.turn == b.turn == "far" or beside):
                        continue
                    d = np.linalg.norm(a.points[:, None, :] - b.points[None, :, :], axis=2)
                    close = d < LONG_DIST
                    if not close.any():
                        continue
                    ia, ib = np.nonzero(close)
                    za = (float(a.s[ia.min()]), float(a.s[ia.max()]))
                    zb = (float(b.s[ib.min()]), float(b.s[ib.max()]))
                    merge = a.successors == b.successors
                    out.setdefault(a.id, []).append((b.id, *za, *zb, merge))
                    out.setdefault(b.id, []).append((a.id, *zb, *za, merge))
        return out

    def _pinch_zones(self, net) -> Dict[int, List[Tuple[int, Dict[Tuple[int, int], Tuple[float, float, float, float]]]]]:
        """Pinches: pairs of road lanes (not side by side, not two exits or two approaches of one junction)
        where two vehicles' bodies on them would touch: the oncoming lanes of a narrow street (on its bends
        a long body's corners swing over); and a dead end's turning loop with the lanes it leaves and
        joins (its two ends lie beside them); and a junction's movement passing the end of a road it does
        not leave from or lead to (a stop line it sweeps over: ``_mouths``; one coming along the road
        yields to it, one before its junction waits at its stop line for one standing in the way). Per lane: [(other lane, {(its size class, the other's):
        (centre s from, to on it, on the other)})], from the bodies (PINCH_CLASSES' largest kind each)
        along both lanes' centre lines every PINCH_STEP, within PINCH_MARGIN (heights within 2.5 m: not
        a bridge over the other)."""
        dims = {}
        for kind, _, length, width, _, _ in VEHICLE_TYPES:
            c = PINCH_CLASSES.get(kind, 0)
            old = dims.get(c, (0.0, 0.0))
            dims[c] = (max(old[0], length), max(old[1], width))
        reach = max(math.hypot(*d) for d in dims.values()) + PINCH_MARGIN
        cell = 10.0
        grid: Dict[Tuple[int, int], set] = {}
        samples = {}                                     # lane -> (s, points, headings, heights)
        for ln in net.lanes:
            ss = np.append(np.arange(0.0, ln.length, PINCH_STEP), ln.length)
            pts = np.stack([np.interp(ss, ln.s, ln.points[:, 0]), np.interp(ss, ln.s, ln.points[:, 1])], axis=1)
            hd = np.interp(ss, ln.s, np.unwrap(ln.heading))
            zs = np.interp(ss, ln.s, ln.zs) if ln.zs is not None else np.zeros(len(ss))
            samples[ln.id] = (ss, pts, hd, zs)
            for cx, cy in {(int(math.floor(x / cell)), int(math.floor(y / cell))) for x, y in pts}:
                grid.setdefault((cx, cy), set()).add(ln.id)
        near: Dict[int, set] = {}
        for (cx, cy), ids in grid.items():
            around = set().union(*(grid.get((cx + i, cy + j), ()) for i in (-1, 0, 1) for j in (-1, 0, 1)))
            for a in ids:
                near.setdefault(a, set()).update(b for b in around if b > a)
        self._mouths = set()                             # (lane, lane): a road's end and a junction's movement

        def junctions(ids):
            return {net.lanes[q].junction for q in ids if net.lanes[q].junction >= 0}
        out: Dict[int, list] = {}
        for a_id, others in near.items():
            a = net.lanes[a_id]
            for b_id in sorted(others):
                b = net.lanes[b_id]
                loop = ((a_id in self._loops and b.kind == "road" and (b_id in a.successors or b_id in a.predecessors))
                        or (b_id in self._loops and a.kind == "road" and (a_id in b.successors or a_id in b.predecessors)))
                mouth = False                                   # a junction's movement passing the end of a
                if {a.kind, b.kind} == {"road", "connector"}:   # road (its stop line) or the start of one
                    r, c = (a, b) if a.kind == "road" else (b, a)
                    ends = c.predecessors + c.successors
                    mouth = c.junction >= 0 and not loop and r.id not in ends
                if not (a.kind == b.kind == "road" or loop or mouth) or b_id in a.adjacent or a_id in b.adjacent:
                    continue
                if not loop and (junctions(a.predecessors) & junctions(b.predecessors)
                                 or junctions(a.successors) & junctions(b.successors)):
                    continue                                    # two exits (or approaches) of one junction
                sa_all, pa, ha_all, za = samples[a_id]
                sb_all, pb, hb_all, zb = samples[b_id]
                d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2)
                i, j = np.nonzero((d < reach) & (np.abs(za[:, None] - zb[None, :]) < 2.5))
                if not len(i):
                    continue
                follow = None                                   # one lane after the other: one behind the
                if b_id in a.successors:                        # other there (car following), not a pinch
                    follow = (a.length - sa_all[i]) + sb_all[j]
                elif a_id in b.successors:
                    follow = (b.length - sb_all[j]) + sa_all[i]
                ha, hb = ha_all[i], hb_all[j]
                dc = pb[j] - pa[i]
                zones = {}
                for ca, (la, wa) in dims.items():
                    for cb, (lb, wb) in dims.items():
                        hit = np.ones(len(i), dtype=bool)
                        for axis in (ha, ha + math.pi / 2, hb, hb + math.pi / 2):
                            ux, uy = np.cos(axis), np.sin(axis)
                            ext_a = la / 2 * np.abs(np.cos(ha - axis)) + wa / 2 * np.abs(np.sin(ha - axis))
                            ext_b = lb / 2 * np.abs(np.cos(hb - axis)) + wb / 2 * np.abs(np.sin(hb - axis))
                            hit &= np.abs(dc[:, 0] * ux + dc[:, 1] * uy) < ext_a + ext_b + PINCH_MARGIN
                        if follow is not None:
                            hit &= follow > (la + lb) / 2 + 2.0 * PINCH_STEP
                        if hit.any():
                            sa, sb = sa_all[i[hit]], sb_all[j[hit]]
                            zones[(ca, cb)] = (float(sa.min()), float(sa.max()), float(sb.min()), float(sb.max()))
                if zones and mouth:
                    self._mouths |= {(a_id, b_id), (b_id, a_id)}
                if zones:
                    out.setdefault(a_id, []).append((b_id, zones))
                    out.setdefault(b_id, []).append((a_id, {(cb, ca): (z[2], z[3], z[0], z[1])
                                                            for (ca, cb), z in zones.items()}))
        return out

    def _pinch_wait(self, v: Vehicle, path, front: float, occ, idx: int, lid: int, off: float, t: float = 0.0):
        """Waiting before a pinch on lane ``lid`` of its path (at ``off``) for one of the other lane that
        is in it, or reaches it first (one already in the junction before it first, then one that cannot
        stop before it; the sooner one; the lower id): a stop gap, or None. Before a pinch at the start of a road it waits at the stop line of the
        junction before (not in it)."""
        lanes = self.net.lanes
        cv = PINCH_CLASSES.get(v.kind, 0)
        c_v = -off                                          # its centre's s on that lane
        best = None
        for other, zones in self._pinches.get(lid, ()):
            cands = [(w, w.s) for w in occ.get(other, [])]
            for pred in lanes[other].predecessors:
                cands += [(w, w.s - lanes[pred].length) for w in occ.get(pred, []) if w.route and w.route[0] == other]
            for w, c_w in cands:
                z = zones.get((cv, PINCH_CLASSES.get(w.kind, 0)))
                if z is None or c_v > z[1] or c_w > z[3] or w is v:
                    continue
                a0, b0 = z[0], z[2]
                mouth = (lid, other) in self._mouths            # a road's end and a movement past it
                if c_v >= a0 and not (w.v < 0.1 and (c_w >= b0 or (mouth and lanes[lid].kind == "connector"))):
                    continue                                    # in it: on (but not into one standing there)
                if c_w >= b0 or (mouth and lanes[lid].kind == "connector" and w.v < 0.1):   # it is in it (or
                    if w.v < 0.1:                           # stands by it): only if its body is in the way
                        ob = self._box_obstacle(v, path, front, Ego(*w.pose, w.length, w.width, w.v), PINCH_MARGIN)
                        if ob is not None:
                            g = ob[0]
                            if lanes[lid].kind == "connector" and lanes[v.lane].kind == "road" and off - front > 0.3:
                                g = min(g, off - front - 0.3)   # not into the junction: it waits at its stop line
                                v.pinch_hold = True             # (held there: not coming for the others)
                            elif lanes[lid].kind == "road" and g - (off - front) < v.length:
                                g = self._hold_line(v, path, front, idx, g)   # not with its rear in the junction
                            best = g if best is None else min(best, g)
                        continue
                elif mouth and lanes[lid].kind == "connector":
                    # one coming along the road yields to it, at its stop line: still on its way to the
                    # junction, it waits at its own line if that one standing there would be in its way
                    if (lanes[v.lane].kind == "road" and off - front > 0.3 and w.lane == other
                            and ((lanes[other].length - c_w) / max(w.v, 0.5) < PINCH_T
                                 or lanes[other].length - c_w - w.length / 2 < PINCH_NEAR)):
                        x, y, yaw = lanes[other].pose(lanes[other].length - w.length / 2 - STOP_GAP)
                        if self._box_obstacle(v, path, front, Ego(x, y, yaw, w.length, w.width, 0.0),
                                              PINCH_MARGIN) is not None:
                            v.pinch_hold = True
                            g = off - front - 0.3
                            best = g if best is None else min(best, g)
                    continue
                elif mouth and w.lane != other and self._held(w, other, t):
                    continue                                # one held at its stop line does not come
                elif mouth:
                    if (b0 - c_w) / max(w.v, 0.5) > PINCH_T:
                        continue                            # it yields to one coming
                else:
                    d_v, d_w = a0 - c_v, b0 - c_w
                    t_v, t_w = d_v / max(v.v, 0.5), d_w / max(w.v, 0.5)
                    in_v = lanes[v.lane].kind == "connector"    # in a junction (or a turning loop)
                    in_w = lanes[w.lane].kind == "connector"
                    if t_w > PINCH_T or (v.wait > DEADLOCK and t_w > IMMINENT):
                        continue
                    key_v = (not in_v, d_v > v.v * v.v / (2 * DECEL), t_v, v.id)   # (False: cannot stop before it)
                    key_w = (not in_w, d_w > w.v * w.v / (2 * DECEL), t_w, w.id)
                    if key_v < key_w:
                        continue
                gap = a0 - c_v - 0.5
                if mouth and lanes[lid].kind == "connector" and lanes[v.lane].kind == "road" and off - front > 0.3:
                    gap = min(gap, off - front - 0.3)       # not into the junction: it waits at its stop line
                    v.pinch_hold = True
                if a0 - v.length / 2 < 0.0 and lanes[lid].kind == "road":   # its rear would stand in the junction
                    gap = self._hold_line(v, path, front, idx, gap)
                best = gap if best is None else min(best, gap)
        return best

    def _pass_room(self, v: Vehicle, lead: Vehicle) -> float:
        """The room ahead to one standing at the kerb that it needs to swing out past its side by the
        time it gets there (sideways at most its slope times its speed; a cyclist rides near the kerb,
        so it has further to go): at least LC_ROOM."""
        def to_kerb(w):                                     # its centre's offset towards the kerb (of its lane;
            ln = self.net.lanes[w.lane]                     # a connector's: none)
            if ln.kind != "road":
                return 0.0
            cx, cy, cyaw = ln.pose(min(max(w.s, 0.0), ln.length))
            return ((w.pose[0] - cx) * -math.sin(cyaw) + (w.pose[1] - cy) * math.cos(cyaw)) * self._kerb_side
        out = to_kerb(v) - to_kerb(lead) + (lead.width + v.width) / 2.0 + 0.2
        return max(LC_ROOM, out / self._slope(v))

    @staticmethod
    def _slope(v: Vehicle) -> float:
        """How far sideways per metre ahead it moves out to overtake: a cyclist steers more sharply."""
        return 2.0 * OVERTAKE_SLOPE if v.kind == "bicycle" else OVERTAKE_SLOPE

    @staticmethod
    def _turns_back(p, q) -> bool:
        """Lane ``q`` goes back the way lane ``p`` came: a lane of the same road the other way (a dead
        end's turning loop between them)."""
        return (p.id != q.id and p.road == q.road and p.road >= 0 and p.kind == q.kind == "road"
                and float(np.dot(p.points[-1] - p.points[-2], q.points[1] - q.points[0])) < 0.0)

    def _loop_wait(self, v: Vehicle, path, front: float, occ, idx: int):
        """On or before lane ``path[idx]`` into a dead end's turning loop:
        the loop's start and its end lie side by side, so one behind another would meet it there; it
        waits at the line, clear of the loop's end, while another is in it. Where the street is narrow
        (a pinch of the lane in and the lane out) whatever goes in comes back along it: it waits before
        that pinch while another is ahead in it, in the loop or on its way back in it (at the stop line
        of the junction before if that pinch starts at its exit). A gap, or None."""
        lanes = self.net.lanes
        pid, poff = path[idx]
        lid = self._loop_in[pid]
        succ = lanes[lid].successors[0]
        cv = PINCH_CLASSES.get(v.kind, 0)
        c_v = -poff                                         # its centre's s on the lane in
        line = poff + lanes[pid].length - front             # the loop's start
        inside = [w for w in occ.get(lid, []) if w is not v]
        gap = None
        if line > 0.3 and inside:
            gap = line - 0.3
            zones = next((z for o, z in self._pinches.get(pid, ()) if o == lid), {})
            for w in inside:
                z = zones.get((cv, PINCH_CLASSES.get(w.kind, 0)))
                if z is not None:
                    gap = min(gap, z[0] - c_v - 0.5)
        zones = next((z for o, z in self._pinches.get(pid, ()) if o == succ), None)
        if zones:
            ahead = [w for w in occ.get(pid, []) if w.s > c_v and w is not v]
            for w in inside + ahead + occ.get(succ, []):
                z = zones.get((cv, PINCH_CLASSES.get(w.kind, 0)))
                if z is None or c_v + v.length / 2 >= z[0]:
                    continue                                # (in it already)
                if w.lane == succ and w.s - w.length / 2 > z[3]:
                    continue                                # out of the narrow street
                if w.lane == pid and w.s + w.length / 2 < z[0]:
                    continue                                # not in it yet (it waits too)
                g = z[0] - c_v - v.length / 2 - 0.5
                if z[0] - v.length < 0.0:
                    g = self._hold_line(v, path, front, idx, g)   # not with its rear in the junction
                gap = g if gap is None else min(gap, g)
        return gap

    def _hold_line(self, v: Vehicle, path, front: float, idx: int, gap: float) -> float:
        """Before a pinch on road ``path[idx]`` that would leave its rear in the junction before: the
        gap to that junction's stop line instead (``pinch_hold``), if it has not passed it (standing
        with its front just over it counts as not)."""
        lanes = self.net.lanes
        k = idx
        while k > 0 and lanes[path[k - 1][0]].kind == "connector":
            k -= 1
        line = path[k][1] - front
        if k < idx and (line > 0.3 or (line > -1.0 and v.v < 0.5)):   # (standing at it: not in yet)
            v.pinch_hold = True
            return max(line, 0.0)
        return gap

    def _first_zone(self, ln, other: int) -> float:
        """Where on connector ``ln`` its first conflict zone with traffic from the same road
        (and direction) as connector ``other`` starts: a vehicle waiting for one lane of a
        carriageway waits clear of all its lanes, not standing in the nearer ones."""
        key = (ln.id, other)
        if key not in self._zone_cache:
            lanes = self.net.lanes
            src = lanes[other].predecessors[0] if lanes[other].predecessors else -1
            road = lanes[src].road if src >= 0 else -1
            starts = [c[1] for c in ln.conflicts if lanes[c[0]].predecessors and
                      lanes[lanes[c[0]].predecessors[0]].road == road and road >= 0 and
                      _same_way(lanes[lanes[c[0]].predecessors[0]], lanes[src])]
            self._zone_cache[key] = min(starts) if starts else next(c[1] for c in ln.conflicts if c[0] == other)
        return self._zone_cache[key]

    def _held(self, w: Vehicle, lid: int, t: float) -> bool:
        """Vehicle ``w``, before connector ``lid``, stops at its stop line (red, or holding for a pinch)."""
        p = self.net.lanes[w.lane]
        if p.kind != "road" or not w.route or w.route[0] != lid:
            return False
        state = self.net.signals.vehicle(p.group, t) if p.group else GREEN
        return (state != GREEN and not w.go.get(w.lane)) or w.pinch_hold

    def _approaching(self, lid: int, occ, t: float):
        """Vehicles on connector ``lid`` or about to take it, with their front's s on it."""
        lanes = self.net.lanes
        out = [(w, w.s + w.length / 2) for w in occ.get(lid, [])]
        for pred in lanes[lid].predecessors:
            p = lanes[pred]
            state = self.net.signals.vehicle(p.group, t) if p.group else GREEN
            for w in occ.get(pred, []):
                if not w.route or w.route[0] != lid:
                    continue
                dist = p.length - w.s - w.length / 2
                if dist > APPROACH:
                    continue
                if dist > 0.0 and ((state != GREEN and not w.go.get(pred)) or w.pinch_hold):
                    continue                  # it will stop at its stop line (or holds there for a pinch)
                out.append((w, -dist))
        return out

    def _desired_speed(self, v: Vehicle, path, front: float) -> float:
        lanes = self.net.lanes
        best = lanes[v.lane].speed_limit
        reach = v.v * v.v / (2 * DECEL) + 10.0
        for lid, off in path:
            if off > reach:
                break
            ln = lanes[lid]
            d = off + ln.s - front
            m = d > -v.length
            if m.any():
                best = min(best, float(np.min(np.sqrt(ln.vmax[m] ** 2 + 2 * DECEL * np.maximum(d[m], 0.0)))))
        return min(best * v.v_factor, v.vmax)

    def _box_obstacle(self, v: Vehicle, path, front: float, box: Ego, margin: float = EGO_MARGIN):
        """A box (the ego, another vehicle) in this vehicle's corridor ahead: (gap, its speed
        along the path, standstill gap), or None. The corridor: its centre line within half its
        width of the box, or its body (centred on the path, along it) touching the box there (on
        a curve its front swings out; the gap is then to where its centre would be)."""
        x, y, _ = v.pose
        if math.hypot(box.x - x, box.y - y) > LOOKAHEAD + 10.0:
            return None
        lanes = self.net.lanes
        for lid, off in path:
            ln = lanes[lid]
            d = off + ln.s - front
            m = (d > -front) & (d < LOOKAHEAD)
            if not m.any():
                continue
            dist = box.distance(ln.points[m])
            near = np.nonzero(dist < v.length / 2 + v.width / 2 + margin)[0]   # (its body could reach it)
            quad = box.corners()
            for k in near:                     # its body, centred on the path there, along the path's heading
                body = Ego(float(ln.points[m][k][0]), float(ln.points[m][k][1]), float(ln.heading[m][k]),
                           v.length, v.width, 0.0)
                on_line = dist[k] < v.width / 2 + margin
                if on_line or _box_hits_quad(body, quad, margin):
                    vo = max(box.speed * math.cos(box.yaw - ln.heading[m][k]), 0.0)
                    # (on its line: its front to there; its body there: as far as its centre can go)
                    gap = float(d[m][k]) - 0.5 if on_line else float(d[m][k]) + front - 1.0
                    return (gap, vo, MIN_GAP)
        return None

    def _advance(self, v: Vehicle, a: float, dt: float) -> None:
        lanes = self.net.lanes
        v_new = max(v.v + a * dt, 0.0)
        v.s += (v.v + v_new) / 2.0 * dt
        v.a = a
        if v.conflict_wait and v_new < 0.1:
            v.wait += dt
            if v.wait > DEADLOCK and v.wait - dt <= DEADLOCK:
                self.deadlock_breaks += 1     # (once per lock: not again while it holds, creeping out)
        elif v_new > 2.0 or (not v.conflict_wait and v.wait <= DEADLOCK):
            v.wait = 0.0                      # (past DEADLOCK it holds while creeping out of the lock)
        v.v = v_new
        while v.s > lanes[v.lane].length and v.route:
            v.s -= lanes[v.lane].length
            v.go.pop(v.lane, None)                     # a decision at a stop line holds for one passage
            v.lane = v.route.pop(0)
            v.kerb_stop = None
            if v.kind in KERB_KINDS:
                self._plan_kerb_stop(v)
        v.cooldown = max(v.cooldown - dt, 0.0)
        lat_rate = 0.0
        if v.over != v.over_goal and (v.v > 0.3 or v.over_goal < v.over):   # out to overtake, or back
            rate = min(OVERTAKE_RATE, self._slope(v) * (2.0 if v.sharp else 1.0) * max(v.v, 0.5))   # (sideways no
            # faster than it can steer:
            step = max(min(v.over_goal - v.over, rate * dt), -rate * dt)  # a long body's rear swings out else)
            v.over += step
            lat_rate -= self._kerb_side * step / dt
        if v.kind in KERB_KINDS:                       # pull over before its stop, back out after
            near = v.kerb_stop is not None and v.kerb_stop - v.s < 12.0
            target = max(lanes[v.lane].width / 2 - TAXI_PULL - v.width / 2, 0.0) if near else 0.0
            step = max(min(target - v.pull, TAXI_PULL_RATE * dt), -TAXI_PULL_RATE * dt)
            if step != 0.0 and v.v > 0.05:
                v.pull += step
                lat_rate += self._kerb_side * step / dt
        if v.lat != 0.0:                               # drift to the new lane's centre (about 3 s)
            lc_rate = max(min(-v.lat * 1.1, LC_RATE), -LC_RATE)
            v.lat += lc_rate * dt
            lat_rate += lc_rate
            if abs(v.lat) < 0.03:
                v.lat, v.from_lane = 0.0, -1
            elif abs(v.lat) < lanes[v.lane].width * 0.45:
                v.from_lane = -1                       # clear of the old lane
        old_yaw = v.pose[2]
        v.pose = self._vehicle_pose(v, lat_rate)
        yaw = v.pose[2]
        v.yaw_rate = ((yaw - old_yaw + math.pi) % (2 * math.pi) - math.pi) / dt
        v.indicator = 0
        if v.lat != 0.0 and abs(v.lat) > 0.3:
            v.indicator = 2 if v.lat > 0 else 1       # moving right / left
        nxt = [lanes[q] for q in [v.lane] + v.route[:2] if lanes[q].kind == "connector"]
        if nxt and nxt[0].turn in ("near", "far"):
            dist = 0.0 if nxt[0].id == v.lane else lanes[v.lane].length - v.s
            if dist < 30.0:
                left = (nxt[0].turn == "near") == (self.net.drive_side == "left")
                v.indicator = 1 if left else 2
        if v.passing >= 0 or v.over > 0.0:               # out to overtake (towards the centre), back in
            kerb, away = (1, 2) if self._kerb_side > 0 else (2, 1)
            v.indicator = away if v.over_goal > v.over or (v.over_goal > 0.0 and v.over < v.over_goal) else kerb
        if v.kind in KERB_KINDS:
            kerb, away = (1, 2) if self._kerb_side > 0 else (2, 1)
            if v.kerb_stop is not None and v.kerb_stop - v.s < 30.0:
                v.indicator = 3 if v.v < 0.05 and v.kerb_stop - v.s < BUS_STOP_GAP + 0.5 else kerb   # hazards
            elif v.pull > 0.0:
                v.indicator = away                     # pulling out

    @property
    def _overtakers(self) -> List[Vehicle]:
        return [w for w in self.vehicles if w.over > 0.3]

    def _maybe_overtake(self, v: Vehicle, occ, ego: Optional[Ego], dt: float) -> None:
        """Start, carry on or end passing a vehicle standing at the kerb or a bus at its stop in the
        oncoming lane (module doc)."""
        lanes = self.net.lanes
        if v.passing >= 0:
            lead = next((w for w in self.vehicles if w.id == v.passing), None)
            behind = lead is not None and v.s + v.length / 2 < lead.s - lead.length / 2 - 1.0
            coming = behind and any(                        # oncoming traffic close ahead after all: back in behind it
                0.0 < (b.x - v.pose[0]) * math.cos(v.pose[2]) + (b.y - v.pose[1]) * math.sin(v.pose[2]) < OVERTAKE_ABORT
                for b in self._oncoming(v, ego))
            if (lead is None or lead.lane != v.lane or v.s > lead.s + lead.length / 2 + v.length / 2 + 3.0
                    or (behind and lead.v > 0.5) or coming):   # past it, or it drove off before: back in
                v.over_goal = 0.0
            if coming:
                v.passing = -1                              # (it is in the way again: stop behind it)
            if v.over_goal == 0.0 and v.over < 0.02:
                v.passing, v.over, v.sharp = -1, 0.0, False
            return
        if v.over > 0.0:                                    # still on its way back in
            return
        ln = lanes[v.lane]
        if (v.lane not in self._opposite or v.lat != 0.0 or v.from_lane >= 0
                or v.kerb_stop is not None or v.pull > 0.0 or v.v > 1.0):
            v.stuck = 0.0
            return
        ahead = [w for w in occ.get(v.lane, []) if w is not v and w.lane == v.lane and 0.0 < w.s - v.s < 20.0]
        lead = min(ahead, key=lambda q: q.s) if ahead else None
        standing = lead is not None and lead.v < 0.05 and (
            lead.kerb_wait > 0.0 or (lead.kind == "bus" and lead.at_stop is not None))
        if standing and v.kind in ("bus", "bicycle") and not lead.parked:
            standing = False                                        # a bus or cyclist passes only a parked car
        if not standing:
            v.stuck = 0.0
            return
        v.stuck += dt
        if v.stuck < OVERTAKE_WAIT:
            return
        gap = lead.s - lead.length / 2 - (v.s + v.length / 2)
        room = self._pass_room(v, lead)
        if gap < max(LC_ROOM, room / 2.0) - 0.5:
            return                                                  # too close to swing out round it
        v.sharp = gap < room - 0.5                                  # (from close behind: a sharper turn out,
                                                                    # at a crawl; one that left room needs none)
        end = lead.s + lead.length / 2 + v.length + 6.0           # back in the own lane by here
        if ln.length - end < 15.0 + ln.width / OVERTAKE_SLOPE:
            return                                                  # too near the junction (with the way back in:
                                                                    # one coming out of it would meet it there)
        span = end - v.s + ln.width / OVERTAKE_SLOPE / 2.0       # (moving back in takes a little further)
        needs = span / 4.0 + 2.0 * ln.width / OVERTAKE_RATE      # [s] out, past it and back in
        left = (lead.kerb_dwell - lead.kerb_wait) if lead.kerb_wait > 0.0 else BUS_DWELL - lead.dwell
        if left < needs + 2.0:
            return                                                  # it will drive off before
        k0, k1 = (int(np.searchsorted(ln.s, q)) for q in (v.s, min(ln.length, v.s + span + 10.0)))
        turn = float(np.ptp(np.unwrap(ln.heading[max(k0 - 1, 0):k1 + 1]))) if k1 > k0 else 0.0
        if turn > 0.15:
            return                                                  # not straight ahead: cannot see far
        reach = span + 10.0 + OVERTAKE_ONCOMING * needs
        x, y, yaw = v.pose
        c, s_ = math.cos(yaw), math.sin(yaw)
        out = -self._kerb_side * ln.width                           # the oncoming lane's centre, + left
        boxes = [(w.pose[0], w.pose[1], w.pose[2], w.v, False) for w in self.vehicles if w is not v and w is not lead]
        if ego is not None:
            boxes.append((ego.x, ego.y, ego.yaw, ego.speed, True))
        for bx, by, byaw, bv, is_ego in boxes:
            along = (bx - x) * c + (by - y) * s_
            side = -(bx - x) * s_ + (by - y) * c
            if not (-10.0 < along < reach and abs(side - out) < ln.width * 0.75):
                continue                                            # (not the own lane's: those behind it)
            if is_ego or along < span + 10.0:
                return                                              # the ego, or traffic where it would pass
            toward = max(-bv * math.cos(byaw - yaw), 0.0)          # oncoming: stops short of where it goes back
            if along - span - 10.0 < toward * toward / (2.0 * DECEL) + toward * 2.0 + 5.0:
                return                                              # in (it sees the passing stretch), unless
                                                                    # too fast and close for that
            if lead.s - v.s < along < span + 8.0 and abs(side) < ln.width * 0.6:
                return                                              # no room to come back in after it
        v.passing, v.over_goal, v.stuck = lead.id, ln.width, 0.0

    def _courier(self, v: Vehicle, t: float) -> None:
        """A delivery vehicle standing at the kerb: its courier gets out onto the sidewalk beside it
        (after HAIL_BOARD) when a door is within COURIER_REACH along it and takes the parcel there;
        back at the kerb, it gets in (then the vehicle drives on)."""
        if v.passenger >= 0 and not v.delivered and v.kerb_wait >= HAIL_BOARD and v.kerb_side is not None:
            k, s0 = v.kerb_side
            v.delivered = True
            doors = [d for d in self._edge_doors.get(k, []) if abs(self._doors[d][1] - s0) <= COURIER_REACH]
            if not doors:
                return                                      # nowhere to take it: unloading only
            d = min(doors, key=lambda q: abs(self._doors[q][1] - s0))
            p = self.pedestrians[v.passenger]
            p.aboard, p.edge, p.forward = -1, k, self._doors[d][1] >= s0
            p.s = s0 if p.forward else self.net.walkways.edges[k]["s"][-1] - s0
            p.waiting, p.detour, p.detour_goal, p.blocked_since = False, 0.0, 0.0, None
            p.door, p.bus_stop, p.pause_s, p.jay, p.jay_state = d, -1, -1.0, -1, 0
            p.v, p.yaw_rate = 0.0, 0.0
            p.pose, p.z = self._ped_pose(p), self._ped_z(p)
            v.passenger, v.hailer = -1, p.id                # (it waits for it to come back)
        elif v.hailer >= 0:
            p = self.pedestrians[v.hailer]
            if p.hail_state == 2 and p.hail_t >= HAIL_BOARD:
                p.aboard, p.hail, p.hail_state, p.v = v.id, -1, 0, 0.0
                v.passenger, v.hailer = p.id, -1
                v.kerb_dwell = v.kerb_wait + HAIL_BOARD

    def _taxi_passengers(self, v: Vehicle, t: float) -> None:
        """A taxi standing at the kerb: its passenger gets out (after HAIL_BOARD) onto the sidewalk
        beside it; the one who hailed it, waiting at the kerb, gets in."""
        if v.passenger >= 0 and v.kerb_wait >= HAIL_BOARD and v.kerb_side is not None:
            p = self.pedestrians[v.passenger]
            k, s0 = v.kerb_side
            p.aboard, p.edge = -1, k
            p.forward = random.Random(p.id * 7919 + int(t * 20)).random() < 0.5
            p.s = s0 if p.forward else self.net.walkways.edges[k]["s"][-1] - s0
            p.waiting, p.detour, p.detour_goal, p.blocked_since = False, 0.0, 0.0, None
            p.v, p.yaw_rate = 0.0, 0.0
            p.pose, p.z = self._ped_pose(p), self._ped_z(p)
            v.passenger = -1
            v.kerb_dwell = v.kerb_wait + HAIL_BOARD          # (the door shut, it drives on)
        if v.hailer >= 0:
            p = self.pedestrians[v.hailer]
            if p.hail_state == 2 and p.hail_t >= HAIL_BOARD and v.kerb_wait >= HAIL_BOARD:
                p.aboard, p.hail, p.hail_state, p.v = v.id, -1, 0, 0.0
                v.passenger, v.hailer = p.id, -1
                v.kerb_dwell = v.kerb_wait + HAIL_BOARD

    def _passing_box(self, w: Vehicle) -> Ego:
        """One out in the oncoming lane: its box stretched ahead to where it is back in (past the one it
        passes, its own length and 6 m more, and the way back in), the stretch the oncoming traffic
        leaves it."""
        lead = next((q for q in self.vehicles if q.id == w.passing), None) if w.passing >= 0 else None
        extra = max(lead.s + lead.length / 2 + w.length + 6.0 - w.s, 0.0) if lead is not None else 0.0
        extra += w.over / OVERTAKE_SLOPE                    # (moving back in takes this far at most)
        x, y, yaw = w.pose
        return Ego(x + math.cos(yaw) * extra / 2, y + math.sin(yaw) * extra / 2, yaw, w.length + extra, w.width, 0.0)

    def _level(self, v: Vehicle) -> bool:
        """One passing: its front level with the rear of the one it passes (committed: it goes on)."""
        lead = next((w for w in self.vehicles if w.id == v.passing), None) if v.passing >= 0 else None
        return lead is not None and v.s + v.length / 2 >= lead.s - lead.length / 2 - 1.0

    def _oncoming(self, v: Vehicle, ego: Optional[Ego]) -> List[Ego]:
        """For one out in the oncoming lane: the vehicles in that lane (and the ego) as boxes moved
        across by its offset from its own lane's centre line (so its own lane's corridor finds them)."""
        opp = self._opposite.get(v.lane)
        off = self._edge(v)
        _, _, yaw = self.net.lanes[v.lane].pose(min(max(v.s, 0.0), self.net.lanes[v.lane].length))
        dx, dy = math.sin(yaw) * off, -math.cos(yaw) * off      # (left by `off` is back to the centre line)
        boxes = [Ego(w.pose[0] + dx, w.pose[1] + dy, w.pose[2], w.length, w.width, w.v)
                 for w in self.vehicles if w is not v and opp is not None and w.lane == opp]
        if ego is not None:
            boxes.append(Ego(ego.x + dx, ego.y + dy, ego.yaw, ego.length, ego.width, ego.speed))
        return boxes

    def _plan_kerb_stop(self, v: Vehicle) -> None:
        """A taxi or delivery vehicle entering a lane: on a kerb lane long enough without bus stops,
        stop mid-block (``TAXI_STOP_P`` / ``DELIVERY_STOP_P`` of the time) where it can brake
        comfortably."""
        ln = self.net.lanes[v.lane]
        if (ln.kind != "road" or ln.stops or ln.length < TAXI_LANE or ln.id in self._parked_lanes
                or (ln.adjacent and ln.id not in self._kerb)):
            return
        taxi = v.kind == "taxi"
        if v.rng.random() >= (TAXI_STOP_P if taxi else DELIVERY_STOP_P):
            return
        lo = max(TAXI_FROM, v.s + v.v * v.v / (2 * DECEL) + 5.0)
        hi = ln.length - TAXI_BEFORE
        if lo < hi:
            v.kerb_stop = v.rng.uniform(lo, hi)
            v.kerb_dwell = v.rng.uniform(*(TAXI_DWELL if taxi else DELIVERY_DWELL))
            if taxi:
                self._taxi_stop(v)
            elif v.passenger >= 0:                          # its courier gets out there
                x, y, yaw = ln.pose(v.kerb_stop)
                v.kerb_side, v.delivered = self._sidewalk_near(x, y, yaw), False

    def _taxi_stop(self, v: Vehicle) -> None:
        """A taxi's kerb stop: with a passenger, where it gets out; empty, for someone walking the
        sidewalk beside it towards the stop (HAIL_REACH before it) who hails it; else no stop."""
        x, y, yaw = self.net.lanes[v.lane].pose(v.kerb_stop)
        side = self._sidewalk_near(x, y, yaw)
        v.kerb_side, v.hailer = side, -1                    # (one who hailed it before: see _release_hailers)
        if side is None:
            v.kerb_stop = None if v.passenger < 0 else v.kerb_stop
            return
        if v.passenger >= 0:
            return
        k, s0 = side
        length = float(self.net.walkways.edges[k]["s"][-1])
        best = None
        for p in self.pedestrians:
            if (p.edge != k or p.hidden or p.bike or p.lead >= 0 or p.id in self._companions or p.hail >= 0
                    or p.bus_stop >= 0 or p.door >= 0 or p.at_bus_stop or p.jay_state or p.paused_at is not None
                    or p.pause_s >= 0.0 or p.indoor):
                continue
            ahead = (s0 if p.forward else length - s0) - p.s
            if HAIL_REACH[0] <= ahead <= HAIL_REACH[1] and (best is None or ahead < best[0]):
                best = (ahead, p)
        if best is None:
            v.kerb_stop = None                              # nobody to pick up: on
            return
        p = best[1]
        v.hailer, p.hail, p.hail_state, p.hail_t = p.id, v.id, 1, 0.0

    def _sidewalk_near(self, x: float, y: float, yaw: float) -> Optional[Tuple[int, float]]:
        """The sidewalk edge (of a generated town) whose walking line passes nearest the kerb beside a
        point of a kerb lane (within HAIL_SIDEWALK of the lane's centre, on the kerb side), and its s."""
        if not hasattr(self, "_seg"):
            w = self.net.walkways
            side = [k for k, e in enumerate(w.edges) if e["kind"] == "sidewalk" and e.get("zs") is None]
            self._seg = None if not side else (
                np.concatenate([np.full(len(w.edges[k]["points"]) - 1, k) for k in side]),
                np.vstack([w.edges[k]["points"][:-1] for k in side]),
                np.vstack([np.diff(w.edges[k]["points"], axis=0) for k in side]),
                np.concatenate([w.edges[k]["s"][:-1] for k in side]))
        if self._seg is None:
            return None
        ks, a, d, s0 = self._seg
        q = np.array([x, y])
        ll = np.maximum(np.einsum("ij,ij->i", d, d), 1e-12)
        f = np.clip(np.einsum("ij,ij->i", q - a, d) / ll, 0.0, 1.0)
        foot = a + d * f[:, None]
        dist = np.hypot(*(foot - q).T)
        kerb = ((foot[:, 0] - x) * -math.sin(yaw) + (foot[:, 1] - y) * math.cos(yaw)) * self._kerb_side > 0.0
        dist = np.where(kerb, dist, np.inf)
        i = int(np.argmin(dist))
        if not dist[i] <= HAIL_SIDEWALK:
            return None
        return int(ks[i]), float(s0[i] + f[i] * math.sqrt(ll[i]))

    # ------------------------------------------------------------------ pedestrians
    def _ped_pose(self, p: Pedestrian) -> Tuple[float, float, float]:
        e = self.net.walkways.edges[p.edge]
        xs, ys, ss = e["xs"], e["ys"], e["ss"]           # plain lists: per-pedestrian lookups stay cheap
        s = p.s if p.forward else ss[-1] - p.s
        s = min(max(s, 0.0), ss[-1])
        k = min(max(bisect.bisect_right(ss, s) - 1, 0), len(ss) - 2)
        f = (s - ss[k]) / max(ss[k + 1] - ss[k], 1e-9)
        dx, dy = xs[k + 1] - xs[k], ys[k + 1] - ys[k]
        qx, qy = xs[k] + f * dx, ys[k] + f * dy
        if not p.forward:
            dx, dy = -dx, -dy
        yaw = math.atan2(dy, dx)
        off = (p.offset if e["kind"] == "sidewalk" else p.offset * 0.5) + p.detour
        return qx - math.sin(yaw) * off, qy + math.cos(yaw) * off, yaw

    def _ped_speed(self, p: Pedestrian, same_edge: List[Pedestrian], ego: Optional[Ego], t: float) -> float:
        w = self.net.walkways
        e = w.edges[p.edge]
        if p.at_bus_stop or p.indoor:
            return 0.0
        if p.hail_state == 2:                               # at the kerb, the taxi coming
            return 0.0
        if p.jay_state == 3:                                # crossing the street: on across it
            return p.v_des * JAYWALK_PACE
        if p.jay_state == 2:                                # at the kerb: across when it is clear
            if self._jay_clear(p, ego):
                p.jay_state, p.jay_t, p.jay_path = 3, 0.0, self._jay_path(p, t)
            elif p.jay_t > JAYWALK_PATIENCE:
                p.jay, p.jay_state, p.jay_t = -1, 0, 0.0
            return 0.0
        if p.waiting:
            if self._can_cross(e, p, ego, t):
                p.waiting = False
            else:
                return 0.0
        v = p.v_des
        f = self._companions.get(p.id)                      # the one beside it (a pair: both must get by)
        pair = (p,) if f is None else (p, f)
        if e["kind"] == "crosswalk":
            if self.net.signals.pedestrian(self.net.crosswalks[e["crosswalk"]]["group"], t) != WALK:
                v *= 1.35                                   # hurry across
            box = self._vehicle_ahead(p, 1.6, ego)
            if box is None and f is not None:
                box = self._vehicle_ahead(f, 1.6, ego)
            if box is not None:
                if p.blocked_since is None:
                    p.blocked_since = t
                if t - p.blocked_since >= DETOUR_WAIT and box.speed < STANDING and p.detour == p.detour_goal:
                    p.detour_goal = self._detour(p, e, ego)      # step round a vehicle that stands there
                return 0.0
            p.blocked_since = None
            if p.detour_goal != 0.0 and p.detour != p.detour_goal:
                return 0.0                                     # sidestepping round it first
        elif ego is not None and any(self._ego_ahead(q, 1.6, ego) for q in pair):   # e.g. a car in a driveway
            return 0.0
        elif any(self._car_over_edge(q) for q in pair):                    # a car's body over the sidewalk's edge (a city model's
            return 0.0                                  # corners): wait for it rather than walk into it
        slower = None
        for q in same_edge:                                 # a slower pedestrian just ahead on the same side
            if (q is p or q is f or q.at_bus_stop or q.indoor or q.jay_state == 3
                    or all(abs(q.offset - r.offset) > 0.45 for r in pair)):
                continue                                    # (those waiting for a bus stand aside, ...)
            gap = q.s - p.s
            if 0.0 < gap < 1.6:
                v = min(v, q.v if gap > 0.9 else 0.0)
                if q.v < p.v_des - PASS_SLOWER:
                    slower = q
        if (slower is not None and f is None and p.lead < 0 and e["kind"] == "sidewalk"
                and p.offset_goal is None):                 # step out beside it where that is free
            p.offset_goal = self._passing_offset(p, slower, same_edge)
        if p.hail_state == 1:                               # walking up to where its taxi stops
            rem = self._hail_s(p) - p.s
            if rem <= 0.05:
                p.hail_state, p.hail_t = 2, 0.0
                return 0.0
            v = min(v, max(rem * 1.5, 0.3))
        if p.jay_state == 1:                                # walking to where it crosses
            rem = self._jay_s(p) - p.s
            if rem <= 0.05:
                p.jay_state, p.jay_t = 2, 0.0
                return 0.0
            v = min(v, max(rem * 1.5, 0.3))
        if p.pause_s >= 0.0 and e["kind"] == "sidewalk":   # a stop along the sidewalk (phone, a talk)
            rem = p.pause_s - p.s
            if rem <= 0.05:
                if p.paused_at is None:
                    p.paused_at = t
                if t - p.paused_at < p.pause_for:
                    return 0.0
                p.pause_s, p.paused_at = -1.0, None
            else:
                v = min(v, max(rem * 1.5, 0.3))
        if p.bus_stop >= 0 and self._bus_stops[p.bus_stop][1] == p.edge:
            rem = self._stop_s(p) - p.s
            if rem <= 0.05:
                p.at_bus_stop, p.stop_wait = True, 0.0
                return 0.0
            v = min(v, max(rem * 1.5, 0.2))                 # slowing to a stop there
        if p.door >= 0 and self._doors[p.door][0] == p.edge:
            rem = self._door_s(p) - p.s
            if rem <= 0.05:
                p.indoor, p.door_t = 1, 0.0                 # turning off to the door
                return 0.0
            v = min(v, max(rem * 1.5, 0.3))
        return v

    def _passing_offset(self, p: Pedestrian, q: Pedestrian, same_edge: List[Pedestrian]) -> Optional[float]:
        """The offset PASS_GAP beside a slower one ahead (either side, the nearer first) within
        PASS_SIDE where nobody walks between here and there (1 m behind to 3 m ahead), else None."""
        for target in sorted((q.offset + PASS_GAP, q.offset - PASS_GAP), key=lambda o: abs(o - p.offset)):
            if not PASS_SIDE[0] <= target <= PASS_SIDE[1]:
                continue
            lo, hi = min(p.offset, target), max(p.offset, target)
            if all(r is p or r is q or not -1.0 < r.s - p.s < 3.0 or r.offset < lo - 0.45 or r.offset > hi + 0.45
                   for r in same_edge):
                return target
        return None

    def _detour(self, p: Pedestrian, e: dict, ego: Optional[Ego]) -> float:
        """The nearest sideways shift on the crosswalk (within its width) whose walking line
        is clear of the vehicles for DETOUR_LOOK ahead; the current one if there is none."""
        half = float(self.net.crosswalks[e["crosswalk"]].get("width", 4.0)) / 2.0 - 0.3
        x, y, yaw = p.pose
        nx, ny = -math.sin(yaw), math.cos(yaw)
        boxes = [] if ego is None else [ego]
        boxes += [Ego(*v.pose, v.length, v.width, v.v) for v in self.vehicles
                  if abs(v.pose[0] - x) < 10.0 and abs(v.pose[1] - y) < 10.0]
        base = p.offset * 0.5
        lines = (0.0,) if p.id not in self._companions else (0.0, BESIDE_GAP)   # a pair: both walking lines
        for k in range(1, 8):
            for sgn in (1.0, -1.0):
                d = p.detour + sgn * 0.3 * k
                if any(abs(base + d + g) > half for g in lines):
                    continue
                probe = np.array([[x + nx * (d - p.detour + g) + math.cos(yaw) * DETOUR_LOOK * f,
                                   y + ny * (d - p.detour + g) + math.sin(yaw) * DETOUR_LOOK * f]
                                  for g in lines for f in np.linspace(0.0, 1.0, 9)])
                if all(float(b.distance(probe).min()) > 0.6 for b in boxes):
                    return d
        return p.detour

    def _ego_ahead(self, p: Pedestrian, dist: float, ego: Ego) -> bool:
        x, y, yaw = p.pose
        if abs(ego.x - x) > 8.0 or abs(ego.y - y) > 8.0:
            return False
        probe = np.array([[x + math.cos(yaw) * dist * f, y + math.sin(yaw) * dist * f] for f in (0.0, 0.5, 1.0)])
        return float(ego.distance(probe).min()) < 0.6

    def _car_over_edge(self, p: Pedestrian) -> bool:
        """A vehicle (not a road cyclist) whose body is within 0.6 m of the pedestrian's next 1.6 m."""
        xy = getattr(self, "_car_xy", None)
        if xy is None or not len(xy):
            return False
        x, y, yaw = p.pose
        near = np.nonzero((np.abs(xy[:, 0] - x) < 6.0) & (np.abs(xy[:, 1] - y) < 6.0))[0]
        if not len(near):
            return False
        probe = np.array([[x + math.cos(yaw) * 1.6 * f, y + math.sin(yaw) * 1.6 * f] for f in (0.0, 0.5, 1.0)])
        for k in near:
            v = self._cars[k]
            if float(Ego(*v.pose, v.length, v.width, v.v).distance(probe).min()) < 0.6:
                return True
        return False

    def _vehicle_ahead(self, p: Pedestrian, dist: float, ego: Optional[Ego]) -> Optional[Ego]:
        """The box of a vehicle (or the ego) in the pedestrian's way within ``dist``, else None."""
        x, y, yaw = p.pose
        probe = np.array([[x + math.cos(yaw) * dist * f, y + math.sin(yaw) * dist * f] for f in (0.0, 0.5, 1.0)])
        if ego is not None and float(ego.distance(probe).min()) < 0.6:
            return ego
        for v in self.vehicles:
            vx, vy, vyaw = v.pose
            if abs(vx - x) > 8.0 or abs(vy - y) > 8.0:
                continue
            box = Ego(vx, vy, vyaw, v.length, v.width, v.v)
            if float(box.distance(probe).min()) < 0.6:
                return box
        return None

    def _can_cross(self, e: dict, p: Pedestrian, ego: Optional[Ego], t: float) -> bool:
        cw = self.net.crosswalks[e["crosswalk"]]
        sig = self.net.signals
        length = float(e["s"][-1])
        if sig.pedestrian(cw["group"], t) != WALK or sig.remaining_walk(cw["group"], t) < length / p.v_des * 0.6:
            return False
        poly = cw["polygon"]
        c = poly.mean(axis=0)
        r = float(np.max(np.linalg.norm(poly - c, axis=1))) + 1.5
        boxes = [Ego(*v.pose, v.length, v.width, v.v) for v in self.vehicles
                 if abs(v.pose[0] - c[0]) < r + 6 and abs(v.pose[1] - c[1]) < r + 6]
        if ego is not None:
            boxes.append(ego)
        for b in boxes:          # a vehicle on it, moving close to it (it may sweep across) or onto it
            if _box_hits_quad(b, poly, 0.8) or (b.speed > 0.3 and _box_hits_quad(b, poly, 3.0)):
                return False
            if b.speed > 0.3:    # where it is within STEP_OUT_LOOK (it may not stop in time)
                for tt in (0.5, 1.0, 1.5, STEP_OUT_LOOK):
                    d = b.speed * tt
                    ahead = Ego(b.x + math.cos(b.yaw) * d, b.y + math.sin(b.yaw) * d, b.yaw, b.length, b.width, b.speed)
                    if _box_hits_quad(ahead, poly, 0.8):
                        return False
        return True

    def _walk(self, p: Pedestrian, v: float, dt: float, t: float) -> None:
        w = self.net.walkways
        if p.indoor in (1, 3):                            # between the walking line and a door
            self._door_walk(p, dt, t)
            return
        if p.at_bus_stop:                                 # waiting for the bus, aside and facing the road
            p.stop_wait += dt
            p.v, p.yaw_rate = 0.0, 0.0
            p.pose = self._waiting_pose(p)
            if p.stop_wait > BUS_PATIENCE:                # gives up and walks on
                p.at_bus_stop, p.bus_stop = False, -1
                p.pose = self._ped_pose(p)
            return
        if p.hail_state == 2:                             # at the kerb, turned to the road for its taxi
            p.hail_t += dt
            p.v, p.yaw_rate = 0.0, 0.0
            p.pose = self._hail_pose(p)
            return
        if p.jay_state == 2:
            p.jay_t += dt
        if p.jay_state == 3:                              # across the street, straight
            self._jay_walk(p, v, dt)
            return
        p.v = v
        p.s += v * dt
        if p.offset_goal is not None:                     # stepping over to pass (at a sidestep's pace)
            step = SIDESTEP * dt
            if abs(p.offset_goal - p.offset) <= step:
                p.offset, p.offset_goal = p.offset_goal, None
            else:
                p.offset += math.copysign(step, p.offset_goal - p.offset)
        talk = p.paused_at is not None and p.id in self._companions
        goal = math.pi / 2 if talk else 0.0                # a pair stopped: the leader turns to the other one
        if p.face != goal:
            turn = TURN_RATE * dt
            p.face = goal if abs(goal - p.face) <= turn else p.face + math.copysign(turn, goal - p.face)
        if p.detour != p.detour_goal:                     # a sidestep at walking pace
            step = SIDESTEP * dt
            p.detour = p.detour_goal if abs(p.detour_goal - p.detour) <= step else \
                p.detour + math.copysign(step, p.detour_goal - p.detour)
        e = w.edges[p.edge]
        if p.s >= e["s"][-1]:
            node = e["b"] if p.forward else e["a"]
            options = [k for k in w.at_node.get(node, []) if k != p.edge and w.edges[k]["kind"] != "lot"]
            lots = [k for k in w.at_node.get(node, []) if k != p.edge and w.edges[k]["kind"] == "lot"] \
                if self.lot_walk > 0.0 and not p.bike else []
            if not options:
                options = [p.edge]
            cross = [k for k in options if w.edges[k]["kind"] == "crosswalk"]
            walk = [k for k in options if w.edges[k]["kind"] != "crosswalk"]
            through = random.Random(p.id * 104729 + int(t * 20) + 7)    # (its own: the other draws stay)
            if lots and through.random() < self.lot_walk:
                nxt = through.choice(lots)                 # through the parking lot
            elif cross and (not walk or p.rng.random() < 0.45):
                nxt = p.rng.choice(cross)
            else:
                nxt = p.rng.choice(walk or options)
            ne = w.edges[nxt]
            p.forward = ne["a"] == node
            p.s = 0.0
            p.edge = nxt
            p.waiting = ne["kind"] == "crosswalk"
            p.detour_goal = 0.0                         # back to the walking line, at walking pace
            p.blocked_since = None
            p.bus_stop, p.door = -1, -1
            pick = random.Random(p.id * 7919 + int(t * 20))
            if not p.bike and nxt in self._edge_stops:   # a bus stop along it: wait for the bus there?
                ahead = [k for k in self._edge_stops[nxt] if self._stop_s(p, k) > 1.0]
                if ahead and pick.random() < BUS_RIDERS:
                    p.bus_stop = ahead[0]
            if not p.bike and p.bus_stop < 0 and nxt in self._edge_doors:   # a door along it: go in?
                ahead = [k for k in self._edge_doors[nxt] if self._door_s(p, k) > 1.0]
                if ahead and pick.random() < ENTER_P:
                    p.door = pick.choice(ahead)
            p.pause_s, p.paused_at = -1.0, None
            p.jay, p.jay_state = -1, 0
            if not p.bike and p.door < 0 and p.bus_stop < 0 and nxt in self._jay and pick.random() < JAYWALK_P:
                ahead = [k for k in range(len(self._jay[nxt])) if self._jay_s(p, k) > 2.0]
                if ahead:                                  # across the street mid-block
                    p.jay, p.jay_state = pick.choice(ahead), 1
            if (p.jay < 0 and not p.bike and p.bus_stop < 0 and p.door < 0 and ne["kind"] == "sidewalk" and ne["s"][-1] > 6.0
                    and pick.random() < PAUSE_P):          # a stop somewhere along it
                p.pause_s = pick.uniform(2.0, float(ne["s"][-1]) - 2.0)
                p.pause_for = pick.uniform(*PAUSE)
        old_yaw = p.pose[2]
        p.pose = self._ped_pose(p)
        if p.face:
            p.pose = (p.pose[0], p.pose[1], p.pose[2] + p.face)
        p.z = self._ped_z(p)
        p.yaw_rate = ((p.pose[2] - old_yaw + math.pi) % (2 * math.pi) - math.pi) / dt

    def _stop_points(self):
        """Each bus stop's (lane, s) with the sidewalk edge beside the bus's door, the arc length
        on that edge there, and the waiting spot's centre and facing (towards the road)."""
        out = []
        w = self.net.walkways
        side = [k for k, e in enumerate(w.edges) if e["kind"] == "sidewalk"]
        for ln in self.net.road_lanes:
            for st in ln.stops:
                x, y, yaw = ln.pose(min(st + DOOR_AHEAD, ln.length))
                door = np.array([x, y]) + self._kerb_side * (ln.width / 2 + 1.0) * np.array([-math.sin(yaw), math.cos(yaw)])
                best = None
                for k in side:
                    e = w.edges[k]
                    pts = e["points"]
                    seg = np.diff(pts, axis=0)
                    lens = np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-12)
                    f = np.clip(np.einsum("ij,ij->i", door - pts[:-1], seg) / lens, 0.0, 1.0)
                    proj = pts[:-1] + seg * f[:, None]
                    d = np.hypot(*(proj - door).T)
                    i = int(np.argmin(d))
                    if best is None or d[i] < best[0]:
                        best = (float(d[i]), k, float(e["s"][i] + f[i] * math.sqrt(lens[i])), proj[i])
                if best is None or best[0] > 6.0:
                    continue
                to_road = np.array([x, y]) - best[3]
                face = math.atan2(to_road[1], to_road[0])
                spot = best[3] + to_road / max(float(np.hypot(*to_road)), 1e-9) * 1.0
                out.append(((ln.id, st), best[1], best[2], (float(spot[0]), float(spot[1]), face)))
        return out

    def _jaywalk_points(self) -> Dict[int, List[Tuple[float, int, float]]]:
        """Where people may cross a two-lane street mid-block: every 6 m along a sidewalk (of a generated
        town: no heights of its own), straight across to the sidewalk on the other side when the line
        crosses just the street's two lanes, JAYWALK_FROM from their ends at least."""
        import shapely
        w = self.net.walkways
        lanes = [ln for ln in self.net.lanes if ln.kind in ("road", "connector")]
        tree = shapely.STRtree([shapely.LineString(ln.points) for ln in lanes])
        side = [k for k, e in enumerate(w.edges) if e["kind"] == "sidewalk" and e.get("zs") is None]
        if not side or not lanes:
            return {}
        seg_k = np.concatenate([np.full(len(w.edges[k]["points"]) - 1, k) for k in side])
        seg_a = np.vstack([w.edges[k]["points"][:-1] for k in side])
        seg_d = np.vstack([np.diff(w.edges[k]["points"], axis=0) for k in side])
        seg_s = np.concatenate([w.edges[k]["s"][:-1] for k in side])
        out: Dict[int, List[Tuple[float, int, float]]] = {}
        for k in side:
            e = w.edges[k]
            for s in np.arange(12.0, float(e["s"][-1]) - 12.0, 6.0):
                x, y = float(np.interp(s, e["s"], e["points"][:, 0])), float(np.interp(s, e["s"], e["points"][:, 1]))
                i = min(int(np.searchsorted(e["s"], s)), len(e["s"]) - 1)
                tx, ty = e["points"][i] - e["points"][max(i - 1, 0)]
                n = math.hypot(tx, ty)
                if n < 1e-9:
                    continue
                for nx, ny in ((-ty / n, tx / n), (ty / n, -tx / n)):
                    den = nx * seg_d[:, 1] - ny * seg_d[:, 0]
                    ok = (np.abs(den) > 1e-9) & (seg_k != k)
                    den = np.where(ok, den, 1.0)
                    rx, ry = seg_a[:, 0] - x, seg_a[:, 1] - y
                    u = (rx * seg_d[:, 1] - ry * seg_d[:, 0]) / den      # along the normal
                    g = (rx * ny - ry * nx) / den                        # along the segment
                    ok &= (u >= 4.0) & (u <= 14.0) & (g >= 0.0) & (g <= 1.0)
                    if not ok.any():
                        continue
                    j = int(np.argmin(np.where(ok, u, np.inf)))
                    best = (float(u[j]), int(seg_k[j]), float(seg_s[j] + g[j] * np.hypot(*seg_d[j])))
                    line = shapely.LineString([(x, y), (x + nx * best[0], y + ny * best[0])])
                    hit = [lanes[j] for j in tree.query(line, predicate="intersects")]
                    if (len(hit) != 2 or any(ln.kind != "road" for ln in hit)
                            or self._opposite.get(hit[0].id) != hit[1].id):
                        continue
                    if all(JAYWALK_FROM <= shapely.LineString(ln.points).project(line.intersection(
                            shapely.LineString(ln.points)).centroid) <= ln.length - JAYWALK_FROM for ln in hit):
                        out.setdefault(k, []).append((float(s), best[1], float(best[2])))
        return out

    def _hail_s(self, p: Pedestrian) -> float:
        """The arc length (in its walking direction) beside its taxi's stop."""
        k, s0 = self.vehicles[p.hail].kerb_side
        return s0 if p.forward else self.net.walkways.edges[k]["s"][-1] - s0

    def _hail_pose(self, p: Pedestrian) -> Tuple[float, float, float]:
        """Waiting for its taxi: a step from the walking line towards the road, facing the taxi's stop
        (turned to it within a second)."""
        wx, wy, wyaw = self._ped_pose(p)
        v = self.vehicles[p.hail]
        if v.kerb_stop is None:
            return wx, wy, wyaw
        x, y, _ = self.net.lanes[v.lane].pose(v.kerb_stop)
        face = math.atan2(y - wy, x - wx)
        f = min(p.hail_t / 1.0, 1.0)
        return (wx + math.cos(face) * 0.6 * f, wy + math.sin(face) * 0.6 * f,
                wyaw + ((face - wyaw + math.pi) % (2 * math.pi) - math.pi) * f)

    def _jay_s(self, p: Pedestrian, k: int = -1) -> float:
        """The arc length (in its walking direction) on its edge where crossing ``k`` (default: its own) starts."""
        s = self._jay[p.edge][p.jay if k < 0 else k][0]
        return s if p.forward else self.net.walkways.edges[p.edge]["s"][-1] - s

    def _jay_path(self, p: Pedestrian, t: float) -> Tuple[float, float, float, float]:
        """Starting across: from where it stands to its walking line on the other side (choosing
        which way it walks on there)."""
        _, k2, s2 = self._jay[p.edge][p.jay]
        x, y, _ = p.pose
        fwd = random.Random(p.id * 7919 + int(t * 20) + 1).random() < 0.5
        tx, ty, _ = self._edge_pose(k2, fwd, s2 if fwd else self.net.walkways.edges[k2]["s"][-1] - s2, p.offset)
        p.jay_fwd = fwd
        return (x, y, tx, ty)

    def _edge_pose(self, k: int, forward: bool, s: float, offset: float) -> Tuple[float, float, float]:
        q = Pedestrian(-1, 0.0, 0, k, forward, s, 0.0, offset, self.rng)
        return self._ped_pose(q)

    def _jay_walk(self, p: Pedestrian, v: float, dt: float) -> None:
        """Across the street on its straight path; on the other side, on along that sidewalk."""
        x0, y0, x1, y1 = p.jay_path
        length = max(math.hypot(x1 - x0, y1 - y0), 1e-6)
        p.v = v
        p.jay_t = min(p.jay_t + v * dt, length)
        f = p.jay_t / length
        old_yaw = p.pose[2]
        yaw = math.atan2(y1 - y0, x1 - x0)
        p.pose = (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f, yaw)
        on_kerb = p.jay_t < 0.4 or length - p.jay_t < 0.4
        p.z = self.net.walkways.kerb if on_kerb else 0.0
        if f >= 1.0:                                       # over: on along the sidewalk there
            _, k2, s2 = self._jay[p.edge][p.jay]
            fwd = p.jay_fwd
            p.edge, p.forward = k2, fwd
            p.s = s2 if fwd else self.net.walkways.edges[k2]["s"][-1] - s2
            p.jay, p.jay_state, p.jay_t, p.jay_path = -1, 0, 0.0, None
            p.pose = self._ped_pose(p)
            p.z = self._ped_z(p)
        p.yaw_rate = ((p.pose[2] - old_yaw + math.pi) % (2 * math.pi) - math.pi) / dt

    def _jay_clear(self, p: Pedestrian, ego: Optional[Ego]) -> bool:
        """No vehicle (nor the ego) could reach the crossing before the pedestrian (and the one beside
        it) is across, at JAYWALK_CLEAR (moving away from it: unless close; standing: from JAYWALK_STANDING)."""
        _, k2, s2 = self._jay[p.edge][p.jay]
        x, y, _ = p.pose
        e2 = self.net.walkways.edges[k2]
        tx, ty = float(np.interp(s2, e2["s"], e2["points"][:, 0])), float(np.interp(s2, e2["s"], e2["points"][:, 1]))
        mx, my = (x + tx) / 2, (y + ty) / 2
        across = math.hypot(tx - x, ty - y) + 1.5
        reach = JAYWALK_CLEAR * (across / (p.v_des * JAYWALK_PACE) + 2.0) + across / 2 + 6.0
        movers = [(v.pose[0], v.pose[1], v.pose[2], v.v) for v in self.vehicles if not v.parked]
        if ego is not None:
            movers.append((ego.x, ego.y, ego.yaw, ego.speed))
        for vx, vy, vyaw, sp in movers:
            d = math.hypot(vx - mx, vy - my)
            if d > reach:
                continue
            if sp < 0.3:
                if d < JAYWALK_STANDING:
                    return False
                continue
            if (mx - vx) * math.cos(vyaw) + (my - vy) * math.sin(vyaw) < 0.0 and d > 10.0:
                continue                                    # moving away from it
            return False
        return True

    def _door_points(self):
        """Each door near a sidewalk: the sidewalk edge whose walking line passes it (within
        DOOR_REACH), the arc length there and the point just in front of the door."""
        out = []
        w = self.net.walkways
        side = [k for k, e in enumerate(w.edges) if e["kind"] == "sidewalk"]
        for x, y, ox, oy in w.doors:
            front = np.array([x + ox * 0.4, y + oy * 0.4])
            best = None
            for k in side:
                pts = w.edges[k]["points"]
                seg = np.diff(pts, axis=0)
                lens = np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-12)
                f = np.clip(np.einsum("ij,ij->i", front - pts[:-1], seg) / lens, 0.0, 1.0)
                d = np.hypot(*(pts[:-1] + seg * f[:, None] - front).T)
                i = int(np.argmin(d))
                if best is None or d[i] < best[0]:
                    best = (float(d[i]), k, float(w.edges[k]["s"][i] + f[i] * math.sqrt(lens[i])))
            if best is not None and best[0] <= DOOR_REACH:
                out.append((best[1], best[2], (float(front[0]), float(front[1]))))
        return out

    def _door_s(self, p: Pedestrian, k: int = -1) -> float:
        """The arc length (in its walking direction) on its edge where door ``k`` (default: its own) is."""
        d = self._doors[p.door if k < 0 else k]
        return d[1] if p.forward else self.net.walkways.edges[d[0]]["s"][-1] - d[1]

    def _door_walk(self, p: Pedestrian, dt: float, t: float) -> None:
        """From the walking line to its door (then inside for INSIDE), or back (then on)."""
        wx, wy, wyaw = self._ped_pose(p)
        fx, fy = self._doors[p.door][2]
        dist = math.hypot(fx - wx, fy - wy)
        p.door_t += dt
        f = min(p.door_t * p.v_des / max(dist, 1e-6), 1.0)
        old_yaw = p.pose[2]
        if p.indoor == 1:
            p.pose = (wx + (fx - wx) * f, wy + (fy - wy) * f, math.atan2(fy - wy, fx - wx))
        else:
            out = math.atan2(wy - fy, wx - fx)
            g = max(f - 0.6, 0.0) / 0.4                       # turning into the walking direction at the end
            p.pose = (fx + (wx - fx) * f, fy + (wy - fy) * f,
                      out + ((wyaw - out + math.pi) % (2 * math.pi) - math.pi) * g)
        p.v = p.v_des if f < 1.0 else 0.0
        p.z = self._ped_z(p)
        p.yaw_rate = ((p.pose[2] - old_yaw + math.pi) % (2 * math.pi) - math.pi) / dt
        if f >= 1.0:
            if p.indoor == 1:                                 # in
                p.indoor, p.v, p.yaw_rate = 2, 0.0, 0.0
                p.out_at = t + random.Random(p.id * 104729 + int(t * 20)).uniform(
                    *(COURIER_INSIDE if p.courier >= 0 else INSIDE))
            else:                                             # back on the walking line
                p.indoor, p.door, p.v = 0, -1, p.v_des
                w = self.vehicles[p.courier] if 0 <= p.courier < len(self.vehicles) else None
                if w is not None and w.hailer == p.id:        # a courier: back to the kerb beside its vehicle
                    p.hail, p.hail_state, p.hail_t = w.id, 1, 0.0

    def _stop_s(self, p: Pedestrian, k: int = -1) -> float:
        """The arc length (in its walking direction) of bus stop ``k`` (default: its own) on its edge."""
        st = self._bus_stops[p.bus_stop if k < 0 else k]
        return st[2] if p.forward else self.net.walkways.edges[st[1]]["s"][-1] - st[2]

    def _waiting_pose(self, p: Pedestrian) -> Tuple[float, float, float]:
        """Waiting at its bus stop: a step aside from the walking line towards the road (spread
        along the kerb), facing it; walked over to in a second."""
        x, y, face = self._bus_stops[p.bus_stop][3]
        along = ((p.id * 0.618034) % 1.0 - 0.5) * 3.0
        tx, ty = -math.sin(face), math.cos(face)
        wx, wy, wyaw = self._ped_pose(p)
        f = min(p.stop_wait / 1.0, 1.0)
        return (wx + (x + tx * along - wx) * f, wy + (y + ty * along - wy) * f,
                wyaw + ((face - wyaw + math.pi) % (2 * math.pi) - math.pi) * f)

    def _passengers(self, t: float) -> None:
        """At a bus standing at its stop with the doors open: one passenger off (one aboard that
        got on at another stop), else one on (one waiting there), every BOARD_STEP."""
        for bus in self.vehicles:
            if bus.kind != "bus" or bus.at_stop is None or bus.dwell < 1.0:
                continue
            k = self._stop_index.get(bus.at_stop)
            if k is None or t - self._last_board.get(bus.id, -1e9) < BOARD_STEP:
                continue
            off = [p for p in self.pedestrians if p.aboard == bus.id and p.from_stop != k and p.lead < 0]
            if off:
                p = min(off, key=lambda q: q.id)
                st = self._bus_stops[k]
                p.aboard, p.from_stop, p.edge = -1, -1, st[1]
                p.forward = random.Random(p.id * 7919 + int(t * 20)).random() < 0.5
                p.s = st[2] if p.forward else self.net.walkways.edges[st[1]]["s"][-1] - st[2]
                p.waiting, p.detour, p.detour_goal, p.blocked_since = False, 0.0, 0.0, None
                p.v, p.yaw_rate = 0.0, 0.0
                p.pose, p.z = self._ped_pose(p), self._ped_z(p)
                self._last_board[bus.id] = t
                continue
            on = [p for p in self.pedestrians if p.at_bus_stop and p.bus_stop == k and p.lead < 0]
            if on and bus.dwell < BUS_DWELL - 1.0:
                p = max(on, key=lambda q: (q.stop_wait, -q.id))
                p.aboard, p.from_stop = bus.id, k
                p.bus_stop, p.at_bus_stop, p.stop_wait, p.v = -1, False, 0.0, 0.0
                self._last_board[bus.id] = t

    def _follow(self, f: Pedestrian, dt: float = 0.0) -> None:
        """The one beside a pair's leader: where the leader is and what it does (waiting, on a bus,
        inside), BESIDE_GAP on its left (beside it along the kerb at a bus stop, facing the road)."""
        q = self.pedestrians[f.lead]
        for name in ("edge", "forward", "s", "waiting", "detour", "detour_goal", "blocked_since", "bus_stop",
                     "at_bus_stop", "stop_wait", "aboard", "from_stop", "door", "indoor", "door_t", "out_at", "v",
                     "pause_s", "pause_for", "paused_at", "jay", "jay_state", "jay_t", "jay_path", "jay_fwd"):
            setattr(f, name, getattr(q, name))
        old_yaw = f.pose[2]
        x, y, yaw = q.pose
        yaw -= q.face                                   # (the leader turned to face it: it faces the leader)
        f.pose = (x - math.sin(yaw) * BESIDE_GAP, y + math.cos(yaw) * BESIDE_GAP, yaw - q.face)
        f.offset = q.offset + BESIDE_GAP
        f.z = q.z
        f.yaw_rate = ((f.pose[2] - old_yaw + math.pi) % (2 * math.pi) - math.pi) / dt if dt > 0.0 else 0.0

    def _ped_z(self, p: Pedestrian) -> float:
        e = self.net.walkways.edges[p.edge]
        s = p.s if p.forward else e["ss"][-1] - p.s
        if e.get("zs") is not None:                       # a city model's walkway: its own heights
            return float(np.interp(s, e["ss"], e["zs"]))
        return self.net.walkways.kerb if any(a - 1e-6 <= s <= b + 1e-6 for a, b in e["raised"]) else 0.0

    # ------------------------------------------------------------------ outputs
    def frame(self, signals: bool = True) -> TrafficFrame:
        """Poses now (``signals``: with the signal states)."""
        lanes = self.net.lanes
        veh = np.array([[*v.pose, v.v, 0 if v.parked else (1 if v.a < -0.6 or v.v < 0.05 else 0) | (v.indicator << 1),
                         lanes[v.lane].z_at(v.s)]
                        for v in self.vehicles], dtype=float).reshape(-1, 6)
        ped = np.array([[*p.pose, p.v, HIDDEN_Z if p.hidden else p.z, self._activity(p)] for p in self.pedestrians],
                       dtype=float).reshape(-1, 6)
        return TrafficFrame(veh, ped, self.signal_states() if signals else {})

    def _activity(self, p: Pedestrian) -> int:
        """What a pedestrian does (for the GUI): 1 stopped alone on the sidewalk (a look at the phone),
        2 stopped with the one beside it (talking), 0 else."""
        if p.courier >= 0 and p.door >= 0 and p.indoor in (0, 1):
            return 3                                        # a courier with a parcel on the way to the door
        if p.paused_at is None:
            return 0
        return 2 if p.lead >= 0 or p.id in self._companions else 1

    def _pair_spec(self, p: Pedestrian) -> dict:
        """For the GUI: the one it walks beside (``beside``, its id) and whether that one is on its
        left (``beside_left``: the leader's companion walks on its left); nothing if alone."""
        if p.lead >= 0:
            return {"beside": p.lead, "beside_left": False}
        f = self._companions.get(p.id)
        return {} if f is None else {"beside": f.id, "beside_left": True}

    def agents(self) -> TrafficAgents:
        return TrafficAgents(
            [{"id": v.id, "kind": v.kind, "cls": v.cls, "length": v.length, "width": v.width, "height": v.height,
              "color": v.color} for v in self.vehicles],
            [{"id": p.id, "height": round(p.height, 3), "look": p.look, "bike": p.bike, **self._pair_spec(p)}
             for p in self.pedestrians],
            self.frame())

    def lights(self) -> Tuple[np.ndarray, np.ndarray]:
        """Each stop line's light now: the ids of the road lanes ending at one and their
        ``TrafficLightState`` (GREEN 1, YELLOW 2, RED 3)."""
        ids, states = [], []
        for ln in self.net.lanes:
            if ln.kind == "road" and ln.group:
                ids.append(ln.id)
                states.append(1 + self.net.signals.vehicle(ln.group, self.t))
        return np.array(ids, dtype=np.int64), np.array(states, dtype=np.int8)

    def signal_states(self) -> Dict[str, Tuple[int, int]]:
        """Each signal group's (vehicle state, pedestrian state) now."""
        sig = self.net.signals
        return {g: (sig.vehicle(g, self.t), sig.pedestrian(g, self.t)) for g in sorted(sig.groups)}

    def objects(self) -> Dict[str, np.ndarray]:
        """Ground truth of every vehicle and pedestrian out in the world (box centres, map frame;
        not the passengers aboard a bus nor those inside a building): the fields of ``PerceivedObjects`` (ids: vehicles 0..,
        pedestrians after them)."""
        vs = self.vehicles
        ps = [p for p in self.pedestrians if not p.hidden]
        n = len(vs) + len(ps)
        out = {k: np.zeros(n) for k in ("x", "y", "z", "yaw", "length", "width", "height", "velocity_x",
                                        "velocity_y", "yaw_rate")}
        cls = np.zeros(n, dtype=np.int8)
        for i, v in enumerate(vs):
            x, y, yaw = v.pose
            out["x"][i], out["y"][i], out["yaw"][i] = x, y, yaw
            out["length"][i], out["width"][i], out["height"][i] = v.length, v.width, v.height
            out["z"][i] = self.net.lanes[v.lane].z_at(v.s) + v.height / 2
            out["velocity_x"][i], out["velocity_y"][i] = v.v * math.cos(yaw), v.v * math.sin(yaw)
            out["yaw_rate"][i] = v.yaw_rate
            cls[i] = v.cls
        for j, p in enumerate(ps):
            i = len(vs) + j
            x, y, yaw = p.pose
            out["x"][i], out["y"][i], out["yaw"][i] = x, y, yaw
            out["length"][i], out["width"][i] = BIKE_SIZE if p.bike else (0.5, 0.5)
            out["height"][i] = p.height + (0.15 if p.bike else 0.0)     # a rider sits a little higher
            out["z"][i] = p.z + out["height"][i] / 2
            out["velocity_x"][i], out["velocity_y"][i] = p.v * math.cos(yaw), p.v * math.sin(yaw)
            out["yaw_rate"][i] = p.yaw_rate
            cls[i] = int(ObjectClass.BICYCLE if p.bike else ObjectClass.PEDESTRIAN)
        out["classification"] = cls
        out["object_id"] = np.concatenate([np.arange(len(vs)), [len(vs) + p.id for p in ps]]).astype(np.int64)
        return out


def _box_hits_quad(b: Ego, quad: np.ndarray, margin: float) -> bool:
    """Whether a box comes within ``margin`` of a convex quad (corners in order)."""
    corners = b.corners()
    axes = []                                   # separating axis test, with the margin as slack
    for poly in (corners, quad):
        for k in range(4):
            e = poly[(k + 1) % 4] - poly[k]
            axes.append(np.array([-e[1], e[0]]) / max(np.linalg.norm(e), 1e-9))
    for ax in axes:
        pa, pb = corners @ ax, quad @ ax
        if pa.max() + margin < pb.min() or pb.max() + margin < pa.min():
            return False
    return True
