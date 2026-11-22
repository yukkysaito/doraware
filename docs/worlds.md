# Worlds: city models in the simulator

A **world** is the static 3D environment of a scene beyond the scenario's own
obstacles: a city model with buildings and roads. You can drive a world with the
keyboard (`doraware drive`), and a scenario can be set in one through
`SimulationScene.world` (not yet one with obstacles, scripted actors or traffic in a world with a
ground: they do not follow it, see [Known limitations](#known-limitations)). The generated
[doraware Town](#doraware-town-a-generated-city-with-traffic) adds a lane graph, signals,
markings, street furniture and traffic.

```bash
doraware world list                 # defined worlds and whether they are prepared
doraware world prepare kamata       # download (cached) + convert, ~1 min
doraware drive kamata               # drive it (GUI, keyboard)
doraware world info kamata          # layers, notes, attribution
```

Built-in worlds, from the PLATEAU 3D city models of Ota City and Shinjuku City, Tokyo (FY2023):

| World | Area | Mesh codes | Spawn points |
|---|---|---|---|
| `kamata` | JR Kamata station, 1.3 km x 1.0 km | 53392576, 53392577 (buildings LOD2 with textures) | `east_exit`, `west_exit` |
| `heiwajima` | Tokyo Ryutsu Center (TRC), Heiwajima, 1.2 km x 1.0 km | 53392599, 53393509, 53392690, 53393600 (the data has LOD1 buildings only here) | `trc_north` |
| `nishishinjuku` | Nishi-Shinjuku, around the Tokyo Metropolitan Government Building, 1.4 km x 0.8 km (PLATEAU Shinjuku City FY2023) | 53394525, 53394526 (densely textured LOD2 buildings, LOD3 roads) | `tocho_west`, `under_deck` (a lower-level street passing under the upper level) |

How realistic a world looks depends first on its data: `heiwajima` has only LOD1 buildings
(boxes, shown with generated windows), `kamata` has photo-textured LOD2 for about a third of its
buildings, and `nishishinjuku` has photo-textured LOD2 almost everywhere plus LOD3 road surfaces
(carriageway, sidewalks, islands; no lane markings in the data) **with measured heights**: its
two-level streets are in the data. All worlds stand on the terrain of the data (DEM); bridges and
elevated roads are placed as described in [Heights](#heights-terrain-bridges-and-elevated-roads):
`heiwajima`'s Shuto Expressway is raised to an **estimated** height.

| World | Terrain (relative to the origin) | Bridges / decks |
|---|---|---|
| `kamata` | -6.8 .. 6.0 m (river channels below, the origin at 3.77 m T.P.) | 10 bridges |
| `heiwajima` | -6.6 .. 7.5 m (canals) | 11 bridges, 8 bridge roads lifted over the roads they cross (estimate); 8 expressway roads at +12 m (estimate) |
| `nishishinjuku` | -13.4 .. 4.6 m (the sunken lower streets) | 45 roads with measured heights (the upper-level streets) |

## doraware Town: a generated city with traffic

`town` (`data/worlds/town.yaml`, source `town`, `worlds/plugins/town/`) is an original city that
doraware generates from a seed: no external data, nothing to download, prepared in about a second,
and covered by the repository's licence (so, unlike the PLATEAU worlds, its images can be
published). It is built as a driving simulator town needs: everything that is drawn is also data the
simulation uses.

```bash
doraware world prepare town          # generate it (~1 s)
doraware world assets                # optional: CC0 photo textures (2k, 47 MB) and prop models (18 MB), car models (CC-BY downloads, ~60 MB, else generated), facade trims and street props if Blender is installed (into the cache), used by the GUI
doraware drive town                  # drive among its traffic (spawn points: avenue, downtown, side_street, parking_lot)
doraware drive town --set simulation.traffic.vehicles=120 simulation.traffic.pedestrians=600
```

* **Streets** (`network.py`, `layout.py`): a 5 x 5 grid of junctions 100 m apart east-west and 120 m
  north-south (a 516 m x 596 m town with an outer belt; the longer north-south blocks leave room for
  cars parked at the kerb of their local streets, and to pass them), a four-lane arterial avenue and street through the centre with a lane-wide
  median, two-lane local streets elsewhere; Japanese rules (`drive_side: left`; `right` mirrors everything). Kerbs, 3 to
  4.5 m paved sidewalks, rounded kerb corners. 21 of the 25 junctions are signalised (three or four
  arms); the four corners are curves (`corner_radius`, 30 m on the centre line; 0: square bends):
  the perimeter road is a ring with rounded corners, its lanes, kerbs, sidewalks and lines follow
  the arcs. Junctions listed in `roundabouts` (the town has one, `[3, 1]`, of local streets) are
  roundabouts: a kerbed island with a tree, a one-lane ring (clockwise when driving on the left), a
  dashed outer edge and give-way lines at the entries, a connector per movement round the ring
  (first exit: near turn, second: straight, third: far turn; no U-turns), unsignalised.
* **Right-turn pockets** (右折専用レーン; far turns, so left turns when driving on the right): on
  the arterials, each direction approaching a signalised junction where it can go straight on gets
  a pocket in the median: lane 0 splits 30 m before the stop line (12 m taper, up to 18 m of
  storage, shorter where both directions' pockets share a road), far turns leave from the pocket
  only (on into the junction before they bend, at a 9 m radius, so that waiting for the oncoming
  traffic they keep clear of its lanes, which run right beside the pocket) and lane 0 goes straight
  only. In the lane graph the pocket is a road lane with `index` -1
  and `turn` "far" (never a lane-change neighbour); the road's lanes of that direction are split
  where its taper starts.
* **Markings** (`markings.py`, after 道路標示): white or double yellow centre lines (the arterials'
  median: a hatched zone giving way to the pockets, a yellow line between a pocket and the oncoming
  lanes, a white one beside lane 0, turn arrows and a stop line in it), dashed lane
  lines (solid near stop lines), edge lines, stop lines, zebra crosswalks, diamond marks before
  crosswalks and direction arrows on the arterials' approach lanes, parking bays; tactile paving at
  every crosswalk.
* **Signals**: two groups per junction (the arms along x and along y) with fixed cycles (green 24 s
  on local, 32 s on arterial axes, 3 s yellow, 2 s all red) and offsets; pedestrian signals walk with
  the parallel traffic and flash 5 s before turning red, 3 s before the vehicles' yellow. Japanese
  horizontal vehicle heads over the lanes on the far side, pedestrian heads at every crosswalk; the
  GUI lights the lamps from the simulated states.
* **Land use and buildings** (`buildings.py`): downtown towers on podiums (some glass curtain
  walls, those on stone podiums with shop fronts on the street; half with a company name board on the top storey's street wall) in varied forms (`tower_form`): boxes, setbacks (two tiers stepping in), chamfered or rounded
  corners, a crown (a narrower top with a spire) or a twisting glass tower (3.8 m slabs turned
  90 to 130 degrees in all, their floor edges standing out), each tier within the footprint, mid-rise perimeter blocks, houses with gable roofs (tiles in four colours, eaves and verges over the walls with fascia boards, solar panels on the south slope of a quarter of them, TV aerials on the ridge of two fifths; gutters along both eaves with a rain pipe down the wall; a second-floor balcony with a solid parapet and a laundry pole on half; a small hood over each window (drawn by the facade shader, where it draws the windows); the residential blocks filled with back rows of houses in rings along 3 m paved alleys, `alleys`, and small pines and cherries in their gardens, `garden_trees`; plant pots by the front doors of most houses and of some urban entrances), a park, a parking lot with painted
  bays (a `parking` surface; on drives and routes 60 % of them hold a parked car, below), a belt of buildings around the town.
  Around it, out of reach (`outskirts.py`, the `outskirts` and `outskirts_buildings` layers): a grid
  of streets and blocks 420 m deep, mid-rise buildings (urban facades with windows, a few towers)
  near the town and low houses farther out, fields beyond them and two rings of hills (1.25-1.9 km,
  30-260 m high, hazy in the fog), so that the cameras see a city and a horizon past the outer belt
  instead of an empty plain. The outskirts' buildings within 160 m of the bounds are collision
  footprints (a LiDAR on the perimeter road sees them as the cameras do); nothing out there has
  lanes, traffic or walkways.
  Road signs on posts at the drive-side kerb (`furniture.json` `road_signs`, drawn by the GUI, segmentation
  class `traffic_sign`, their posts collision footprints): a speed limit sign on every road leaving a
  junction (30 or 40 km/h, the road class's limit), a crosswalk sign (横断歩道) before every crosswalk
  and a roundabout sign (環状の交差点) on the roundabouts' approaches, each facing its traffic; on the
  arterials' approaches to the signalised junctions an overhead guide sign (案内標識, `guide_signs`: a
  post, an arm over the lanes, a blue board with an arrow and a place name in kanji and romaji each
  way; a CJK system font when the host has one, e.g. Noto Sans CJK JP).
  A small shrine in each park (`shrines`): a vermilion torii facing the plaza, a hall 5 m behind it on a
  stone base, stone lanterns; the park's trees keep off its ground (torii pillars and hall: collision
  footprints).
  Red post boxes (郵便ポスト, `post_boxes`) stand at the kerb of a third of the streets, their slot to the
  sidewalk (collision footprints).
  Wheel paths: two strips of each road lane (`wheel_paths`, material `road_surface_wear`, 6 mm over the
  road and under the markings) that the GUI draws as darker, smoother asphalt, faded at their edges and
  varying along them (`wear.gdshader`; segmentation `road`; visual only, not in the drivable ground).
  Street trees (zelkova, ginkgo, cherry; the park also pine) in tree pits and street lights are
  instanced by the GUI (`furniture.json`); trunks and poles are collision walls like the buildings.
  Street-facing facades get balconies (apartment blocks), shop awnings, A-frame signboards out front (`_aframe`), shop flags (のぼり旗) on poles beside the door on the other side (`_nobori`), noren (暖簾) over a fifth of the entrances, vertical signboards (lettered with glyph-like strokes, `sign.gdshader`) and,
  on a fifth of the mixed, residential and outer buildings, vending machines in the setback beside
  the door (display only; rows of drink samples behind glass, `vending.gdshader`, lit brightly at night). Urban buildings have an entrance in the middle bay of their street wall and houses a front
  door; some houses (half of those 8 m wide or more along the street) give a 3 m strip beside them
  to a parking space (駐車場), the block wall open in front of it; houses stand behind a block wall (ブロック塀: 0.4 x 0.2 m blocks with mortar joints, `block_wall.gdshader`) open at a gate with posts (a letterbox and a nameplate on one) before the door
  (collision footprints; the doors are drawn by the GUI as Blender models of `doraware world assets`:
  glass double doors under a steel canopy, a wooden door under a small canopy). The local streets
  have utility poles with wires (電柱), a third of them street trees; the
  arterials have white pedestrian guard fences along both kerbs, open at crosswalks, driveways,
  street lights and bus stops, and bus stops (a shelter with a bench on the kerb side of the
  sidewalk, a pole with the stop's sign and timetable) on both sides of every other arterial street;
  the park has benches along its edge with litter bins, and vending machines have a recycling bin
  beside them; clipped hedges run between the arterials' street trees (a third of them azaleas in bloom: pink, magenta or white). Fences, stops, benches, park
  bins and hedges are collision footprints (the LiDAR sees them). Rows of parked city bicycles stand
  in the setback of some mixed and residential buildings, clear of their doors (`furniture.json` `bicycles`, drawn by the
  GUI; display only, like the facade details). Fire hydrants stand at the kerb about every 60 m
  (collision footprints) and air conditioner units with a pipe cover up the wall beside them on the street side of half the buildings (on
  brackets at storey height, at the wall's foot of houses; display only). Bollards (車止め) stand on the
  sidewalk at both ends of the crosswalks, one beside each edge where nothing else stands (collision
  footprints); the arterials' street lights carry a banner. Urban buildings have a cornice
  under the roof line; carriageways are asphalt with grain, older and newer stretches, repair
  patches (the same aggregate, darker where newer, greyer where older), cracks, oil stains and manhole
  covers (GUI: `asphalt.gdshader`).
* **Lane graph** (`traffic.json`, manifest `traffic`): road lanes and junction connectors (straight;
  near turns concentric with the kerb corner; far turns as wide as the junction allows), their
  successors, speed limits (40 km/h arterial, 30 km/h local), signal groups, the conflicts between
  connectors with their zones (centre lines closer than 3.2 m; two turns, which a long vehicle's body
  sweeps out of, closer than 3.8 m unless they pass side by side in opposite directions), the
  roundabouts' capacities, where connectors cross crosswalks, and the pedestrians' walkways
  (a loop along every sidewalk, joined by the crosswalks; how busy each block is: downtown 5, mixed and park 2, outer 1.2, parking 1, residential 0.8 (people per metre of sidewalk, relative); the buildings' doors).

### Traffic

A drive in a world with a lane graph has traffic (`simulation.traffic`: `vehicles` / `pedestrians`
default to the definition's `traffic`, 100 and 500 for the town; `0` turns it off; `seed` places and
routes it). It is a deterministic model in plain Python (`simulation/traffic/`), stepped by the sim
bridge between physics chunks with the ego vehicle as an obstacle; the simulator moves its bodies,
and contacts with them are collisions. The ground truth objects include it (ids `2_000_000 + k`).

Cars are parked in the town's parking lot and in the houses' parking spaces on its drives and
routes (`simulation.traffic.parked`: the share of the bays and of the spaces, default the
definition's 0.6, `0` none; seeded by `seed`; `worlds/plugins/town/parked.py`): sedans, kei cars,
minivans, SUVs and vans of the traffic's sizes, in the middle of their bays, most reversed in;
at the houses mostly kei cars, nose in. They are stationary scene actors (collisions,
ground truth objects, LiDAR and cameras see them); the GUI draws them with the traffic's car models,
lamps off. The town parking scenarios place their own instead.

* **Vehicles** (sedans, kei cars, minivans, crossover SUVs, one-box vans, taxis, box trucks, kei trucks
  (軽トラ), city buses, scooters with a rider:
  ground truth class MOTORCYCLE) follow their lane's centre
  line with the Intelligent Driver Model: the vehicle ahead, red and yellow signals (a vehicle that
  cannot stop comfortably on yellow goes; a decision holds for one passage), the curve speed,
  junction conflicts (priority straight > near turn > far turn, among equals whoever reaches the
  conflict first; a vehicle waits before the conflict zone, far turns inside the junction, before the
  first zone of the carriageway the traffic it waits for comes on (not standing in its nearer lanes); after
  25 s of waiting (not counting time held by its red light) only vehicles inside the zone or less than
  2 s from it are waited for, counted once per wait as `deadlock_breaks`; a vehicle in a conflict zone always goes first, so round a roundabout those in
  the ring do, and movements sharing the ring take turns where they overlap; vehicles stuck that long
  move on past standing ones inside the zone whose body is not in their way, and round a roundabout's
  ring (or undoing a lock) they mind the bodies of the vehicles on the conflicting connectors; a roundabout takes at
  most `capacity` vehicles (`traffic.json` `roundabouts`: ring length / 8 m - 2, 5 in the town), the
  entries wait while it is that full, so a full ring never closes on itself), pedestrians on the crosswalks they cross and on the road in their corridor, a
  full exit lane (no blocking of the junction), and the ego vehicle: in their corridor, or about to
  cross their path through a junction (its motion extrapolated 4.5 s at its speed and yaw rate, so a car
  finishing a turn through the junction is seen sweeping round; a stopped ego still in the junction from
  before their green, i.e. clearing it, is assumed to move off at 2 m/s on the turn of its steering: a vehicle
  that has not entered the junction waits at its stop line; one already in it does not stop in the ego's way). Each driver has its own acceleration (0.8-1.25 of 1.4 m/s², buses and trucks 0.7 of that), headway (1.0-1.7 s) and reaction time (0.4-1.2 s): standing in a queue at a light and free to move off, it waits that long first, so the queue moves off on green one after another. Two oncoming far turns, or two movements from lanes side by side, pass side by side, unless a truck or bus takes one where their centre lines come closer than 4.5 m (it sweeps wide): then they give way as in a conflict. In rain and fog (`simulation.environment.weather`) the drivers drive slower (0.88 and 0.85 of their speeds) with longer headways (+0.4 and +0.5 s), and in the rain people on foot hurry (1.1 of their pace). They choose a movement at every
  junction, indicate their turns, show brake lights, and change lanes on four-lane roads to pass a
  stopped ego vehicle or a slow vehicle. City buses keep to the kerb lane (they change lanes only
  into a lane with bus stops) and stand 15 s at each stop on it (`traffic.json`: a road lane's
  `stops`, the arc lengths where a bus's middle stands; the town puts each shelter's stop on the
  lane nearest it), a stop served is passed for 120 s; the traffic behind passes them. People ride
  them: 30 % of the pedestrians (not the cyclists) walking a sidewalk past a stop wait there, a step
  aside from the walking line and facing the road (for 4 minutes at most, then they walk on); at a bus
  standing at the stop, the passengers who got on at another stop get off first, then those waiting
  get on, one every 1.2 s. Aboard, a passenger is out of the world: no ground truth, its body under
  the ground (`HIDDEN_Z`). People go in and out of the buildings: a pedestrian walking a sidewalk
  past a door (an urban entrance or a house's front door within 8 m of the walking line,
  `traffic.json` walkways `doors`) goes in 12 % of the time, walks over to the door, is inside for
  20-120 s (out of the world like a passenger), then comes out and walks on. Some walk in pairs
  (15 % of the people on foot walk 0.6 m beside the one before them, at the slower one's pace; the
  leader's checks for vehicles cover both). On 8 % of the sidewalks they walk, people stop somewhere
  for 5-30 s (a look at the phone; a pair turns to face each other and talks), and one held up behind
  a slower one (0.3 m/s slower, e.g. a cyclist behind a walker) steps over 0.55 m beside it within
  its half of the sidewalk, where nobody walks between, and passes. Now and then (4 % of the sidewalks along a two-lane street they walk) someone crosses the street mid-block, away from the junctions (乱横断): waiting at the kerb until no vehicle, nor the ego, could reach the crossing before they are across (giving up after 30 s), then hurrying straight across on the road, where the vehicles stop for them as for anyone on the road. Taxis drop
  off and pick up at the kerb: on a fifth of the kerb lanes they enter that are at least 50 m long
  and have no bus stop, they stop mid-block (20 m past the lane's start to 25 m before its end) for
  8-15 s, pulled over to the kerb with their hazard lights on (the kerb-side indicator on the way
  in, the other on the way out); the traffic behind waits or passes them in a lane beside. An empty
  taxi stops only for someone walking the sidewalk there towards the stop (3-40 m before it, on
  their own), who hails it: walks up to the kerb beside it, waits turned to the road, gets in (out
  of the world while aboard, like a bus passenger) and gets out at the taxi's next stop onto the
  sidewalk beside it; the taxi waits 20 s longer at most for someone not there yet.
  Deliveries stop the same way: trucks, kei trucks and one-box vans on 12 % of those kerb lanes, for
  30-90 s of unloading; each has a courier aboard (one of the people), who, where a door is within
  25 m along the sidewalk beside the stop, gets out, carries the parcel to it (the GUI draws the box
  in both arms), is inside for 10-40 s, comes back to the kerb and gets in, the vehicle waiting for
  it (4 minutes longer than its dwell at most) (on a short block the queue behind one can reach back into the junction
  before; the traffic there keeps the junction clear and waits). On a
  two-lane road, a vehicle (not a bus or cyclist) held up behind one at the kerb or a bus at its
  stop (it stops 6.5 m behind such a vehicle, not 2 m as in a queue, so that it can pull out; no
  lane change or overtake starts with less than 4 m to a standing lead) for 4 s overtakes it in the
  oncoming lane: only with 15 m of the lane left after it, room to
  come back in after it, and the oncoming lane (and the ego vehicle) clear where it passes, with no
  oncoming vehicle too fast or close to stop short of the stretch to where it is back in (the one at the
  kerb does not pull out while it is passed); it moves out and back at 1.2 m/s, but no faster sideways
  than a quarter of its speed (a bus's rear would swing out over the kerb), with its indicators, and
  while it
  is out there the oncoming traffic treats it as an obstacle, as it does the ego vehicle, as far as where
  it goes back in (leaving it room to finish); until it is level with the one passed it minds the
  oncoming traffic too, and oncoming traffic turning up within 30 m sends it back in behind it.
* **People in the parking lot** (`simulation.traffic.lot_walk`, default 0): the walkways include one
  along each aisle of the lot (`kind` "lot": in from a sidewalk node at its west end, clear of the
  bays, out at its east end); with `lot_walk` > 0 a pedestrian at such a node takes it that share of
  the time and walks among the parked cars at road level, stopping for the ego vehicle as on a
  sidewalk; 16 times `lot_walk` of the people start in the lot (a parking run is short). Off by default: the parking pipeline plans on the lot's static grid and does not plan
  round people, so this is for evaluating a planner that does (e.g. `doraware run --config
  configs/town_parking.yaml --set simulation.traffic.lot_walk=0.5`).
* **Street parking** (free drives: `simulation.traffic.street_parked`, the town's default 10, as many
  as fit; the autonomous town scenarios only with `simulation.traffic.street_parked` set, and
  `lane_follow` passes them through the oncoming lane): cars parked for good at the kerb of two-lane
  streets, one per lane, 30 m past its start and 45 m before its end (room to stop well back and to
  pass and be back in before the junction, a bus too), 40 m apart, also across the street, 30 m clear
  of the ego's start and of its goal (TR-002 once had its goal inside one). The north-south local
  streets (about 90 m between junctions) have room for them: about 7 per route with 10 asked (the
  old 100 m grid's 55-70 m streets fitted 0-1). The traffic, buses and cyclists too, passes them in
  the oncoming lane: it stops far enough behind to swing out past the parked car's side by the time it
  gets there (sideways at most 0.25 times its speed, a cyclist 0.5; a cyclist rides near the kerb, so
  further to go), from close behind (left there by one that passed first) at a crawl with a sharper
  turn, and only where it is back in its lane, with the way back in, 15 m before the junction. An ego
  out in a lane against its traffic (passing one there) is left 25 m ahead of it to go back in (only
  one out in that lane: a car turning across a junction in front of an ego in its own lane once stood
  still for it, T4), and `lane_follow` stops 12 m further back from a vehicle coming the other way in
  its lane (TR-023: the two stood face to face). No taxi or delivery stops on their lane.
* **Road cyclists** (6 % of the vehicles, placed from their own random stream; ground truth class
  BICYCLE with a 1.8 x 0.6 m box; the GUI draws the sidewalk cyclists' bicycle and pedalling rider)
  ride at 4 to 5.5 m/s on the kerb lanes of the four-lane roads, 0.5 m from the lane's kerb edge
  (as the law asks in Japan), by the same rules as the other vehicles. They never change lanes and
  at a junction take a movement that keeps them on a kerb lane where there is one (else they turn
  into the street there, and the traffic follows them for a while). A vehicle held up behind one
  for 1.5 s passes it in the lane beside, also on the town's short blocks (from 3 m into the lane
  with 20 m of it left: it is slow behind the cyclist, so the change is done before the junction).
* **Pedestrians** (a tenth of them cyclists, riding on the sidewalks at 3 to 4.2 m/s as many do in
  Japan, by the same rules; ground truth class BICYCLE with a 1.8 x 0.6 m box; the GUI draws a city
  bicycle and a pedalling rider) walk the sidewalks (keeping to a side, following slower people), cross only on
  the walk signal with time left and when no vehicle is on or near the crosswalk nor would reach it
  within 2 s, hurry when the
  signal flashes, and stop for a vehicle in front of them (on a crosswalk any vehicle; on a sidewalk,
  e.g. across the parking lot's driveway, which is at road level, the ego vehicle). Held up on a
  crosswalk for 2 s by a vehicle standing on it (e.g. a nose over the line), they step sideways round
  it within the crosswalk and walk on (else they and a vehicle waiting for them would wait for ever).
* **Checked** by unit tests (`tests/unit/simulation/test_traffic.py`) on a generated town: no two
  vehicles overlap, no vehicle touches a pedestrian, no vehicle's front crosses a stop line on red,
  vehicles stop behind a stopped ego vehicle and pass it where there is a lane beside, yield to an
  ego vehicle driving through a junction on green, pedestrians do not step onto a crosswalk a vehicle
  stands on nor walk into an ego vehicle standing in the driveway, road cyclists keep to the kerb
  edge below their speed and are passed, taxis stand at the kerb mid-block with their hazards on and
  drive on, delivery vehicles unload at the kerb the same way, a car overtakes a standing taxi in
  the oncoming lane without touching anything, passengers get off a bus at its stop before those waiting there get on (aboard, they
  have no ground truth), a pedestrian walks into a building, stays inside and comes out again, and the ground truth has yaw rates. Ten-minute runs of the town (seeds 0, 3, 5 with
  100 / 500, 120 / 500 and 70 / 300 vehicles / pedestrians) gave the same: 0 overlaps, 0 pedestrian
  contacts, 0 red light runs, with 3, 9 and 1 `deadlock_breaks`; 9, 8 and 5 passes of a road
  cyclist; 21, 19 and 26 delivery stops; 11, 6 and 8 overtakes of a vehicle at the kerb or a bus;
  2, 14 and 8 passengers boarding a bus (0, 9 and 1 getting off); 231, 242 and 153 people going
  into a building; the longest standstill of a vehicle was 92, 125 and 108 s (dense
  traffic queues through more than one signal cycle; the 125 s: a sedan at its stop line kept out of
  the next block by the queue behind an unloading kei truck). After the NPC behaviour additions (pairs, stops, couriers, taxis,
  drivers, weather) ten-minute runs of the town (100 / 500, seeds 0-3) in clear, rain and fog gave 0
  overlaps and 0 pedestrian contacts, 0-8 `deadlock_breaks` and standstills of at most 107 s.
* **Photo textures and models** (optional, `doraware world assets`: CC0 PBR maps and prop models from
  Poly Haven listed in `data/textures.yaml`, downloaded into `$DORAWARE_CACHE_DIR/textures` and
  `/models`, never into the repository; fire hydrants, air conditioner units and the park's bins are
  drawn as those models, else as simple shapes):
  the GUI then draws carriageways with photo asphalt, sidewalks with photo pavers and walls with photo
  plaster, brick, concrete or tiles (colour, roughness and the normal map's relief, tinted to the generated colours; windows,
  shop fronts, patches and manholes stay procedural on top). Without them it draws its procedural
  surfaces. The camera sensor renders the same. Hedges are covered in small leaf cards (about 6 cm leaves,
  `hedge_leaf.gdshader`, at random tilts) over a dark leafy core (`hedge.gdshader`).
* **Realistic vehicle models** (optional, `doraware world assets` with Blender): CC-BY 4.0 models
  listed in `data/vehicles.yaml` (a Japanese sedan '86 and an 80s midsize sedan for the taxis, a van,
  a light box truck, a city bus, and a compact, a minivan and an SUV from a pack; Sketchfab via its
  Objaverse mirror) are downloaded into the cache and adapted by `tools/blender/adapt_vehicles.py` to
  the generated models' contract (facing +X, scaled to the traffic's sizes, the wheels under
  `wheel_*` spinning about their own centres, the lamps as `lamp_head` / `lamp_brake` / `ind_*`, the
  paint `paint_plain` that the GUI paints each vehicle's colour, badges removed); the GUI prefers
  them to the generated ones (the kei truck stays generated). Credits: `THIRD_PARTY_NOTICES.md`, the
  cache's `models/vehicles_cc/CREDITS.txt`. The pack's three keep their own colours (their lamps
  and grilles are painted in the colour texture).
* **Realistic people** (optional, `doraware world assets` with Blender): 20 adults and 3 children of
  Microsoft's Rocketbox avatars (MIT, everyday clothes; `data/people.yaml`) with their in-place
  walking, idle and texting animations baked onto each (`tools/blender/adapt_people.py`, the clips'
  rig rests in another pose, so each bone follows the clip's world rotation) into
  `$DORAWARE_CACHE_DIR/models/people` (about 120 MB; the 12 MB source textures are deleted after the
  build). The GUI draws every walking pedestrian as one of them (by its look, a child by its
  height), scaled to its height: the walk clip at the person's speed (`WALK_CLIP_SPEED`), idle when
  standing, texting when it looks at its phone, frozen beyond `ANIMATE_DIST`; school satchels,
  umbrellas on its bones. Cyclists (on the sidewalks and on the road) ride with an adult of them on
  the saddle, posed rather than animated: its upper body leaning forward, its hands on the grips
  and its legs on the pedals by two-bone IK, turning the cranks with its speed (`_rider_model`,
  `_pedal` in `traffic_view.gd`). A child and a grown-up walking hand in hand stay generated people
  (gui/human.gd, which have that pose), and a courier becomes one when it takes its parcel (carried in
  both arms); without the download every pedestrian is a generated person. Credits:
  `THIRD_PARTY_NOTICES.md`.
* **Car models** (optional, built by `doraware world assets` when Blender is installed): the
  in-house script `tools/blender/make_vehicles.py` builds the sedan, taxi, kei car and minivan
  (body smoothed from a cage of sections, windows set in behind frames with blacked-out B pillars,
  lamp lenses and grille cut from the body's surface, see-through glass (drawn tinted and reflective, `car_body.gd` `car_glass`) over a simple cabin with
  seats, dashboard and steering wheel, mirrors, handles, five-spoke wheels nearly flush with the body
  in black arch liners closed by an inner wall, sills tucked under, a crisp waistline, dark panel seams
  (doors, bonnet, boot lid, bumpers) and ends rounded in plan; all surfaces single-sided,
  so the front camera sees out from inside the ego's roof, with its bonnet in the image's bottom) into
  `$DORAWARE_CACHE_DIR/models/vehicles` (rebuilt when the script changes). The GUI draws the NPC cars
  and the ego vehicle (scaled to its size, front wheels steered) with them in the car's paint with
  panel gaps, its lamps and indicators lit as before; without them it keeps the lofted bodies. The
  same script builds the box truck (a cab-over cab with a large windscreen, an aluminium box with ribs
  and rear doors, side guards, dual rear wheels) and the city bus (a destination display over the
  windscreen, a band of side windows, the doors on the kerb side, a roof air conditioner, a green
  band), drawn in their colours as before.
* **Facade trims** (optional, built the same way by `tools/blender/make_facades.py` into
  `$DORAWARE_CACHE_DIR/models/facades`): the urban buildings' walls (mixed, outer belt and downtown,
  not glass curtain walls or houses) lay out their window bays per wall: as many whole 3 m bays as
  fit, centred on it (`meshkit.facade_u`, encoded in the walls' u), with a window type per building
  (narrow, wide or ribbon; materials `urban_<style>_<type>`; 15 % of the mixed and outer buildings get a
  classic stone facade instead: type 3 in stone or granite, tall windows over an arcade, a heavier
  cornice). The facade shader draws the windows
  in those bays (corners and short walls stay plain), and the GUI sets the trims on them
  (`furniture.json` `facades`, instanced in 60 m chunks drawn within 180 m of them, tinted to the wall): narrow windows get a
  moulded surround, sill and hood; wide ones a slim frame, a metal sill and a band at the slab; ribbon
  windows spandrel bands and fins between the bays; classic windows an architrave, a pediment, a sill on
  corbels, pilasters with capitals and a string course; the ground floor's shop fronts pilasters, the
  fascia's ledges, a stall riser and a head frame, or (classic facades) an arcade: rusticated piers,
  arches with keystones, an entablature and a cornice. They stand out of the wall (up to 0.3 m) and cast
  shadows; the glass and the reveals stay the shader's. Without the models the windows are the
  shader's alone.
* **Street props** (optional, built the same way by `tools/blender/make_props.py` into
  `$DORAWARE_CACHE_DIR/models/props`): the street lights (a tapered steel pole on a base cover, an arm
  curving out to a slim LED luminaire), the arterials' banners (two brackets and a cloth banner facing
  along the street, in one of five colours per light) and the bollards (stainless, a domed cap, two
  reflective bands), the entrances and the house doors. Without them the GUI draws simple poles and
  posts (and no banners or doors).
* **Trees** (GUI): clumps of leaves at the ends of tapered main branches (a ginkgo narrow and
  upright, a zelkova a wide vase from a fork, a cherry low and spreading, a pine in loose layers;
  three crown shapes per kind, taken by position; gaps between the clumps let the sky through; the
  ginkgo's 15 irregular clumps round its leader, not a stack of balls), each
  clump a lumpy dense darker core well inside leaf cards spread through it (some standing out: a broken
  outline; the inner ones darker, in the crown's shade), the leaves (about 8 cm, pointed, each tilted
  its own way, with some sheen) cut out by a shader (`street_view.gd` LEAF_SHADER), swaying in the wind. **Lighting**: the city look adds SDFGI (light
  bounced off streets and walls, and the sky's light in the shade: shaded asphalt about 1.75 times as
  bright as before, readable rather than black) to SSAO, SSIL and SSR.
* **Display** (GUI only): the ego vehicle is dark grey metallic in a city (the camera sees its bonnet;
  blue on a parking lot, as before); without the car models, passenger cars (the ego and the traffic's sedans,
  kei cars, minivans and taxis; SUVs and vans drawn as minivans, kei trucks as box trucks) are lofted bodies (`gui/car_body.gd`: rounded sections along the side silhouette, a cabin
  narrower than the body, wheel arches, glass with pillars and roof panel, trim band; paint with door,
  bonnet and boot gaps and a character line (`car_paint.gdshader`); five-spoke rims); without the
  models trucks and buses are boxes with cabs. The lane map overlay (every lane's edges, also those of the connectors crossing
  the junctions) is off over a world, which paints its own markings; `[M]` toggles it. The chase camera
  moves in front of buildings and of buses and trucks (not of cars and people passing between).
* **Time of day and weather** (`simulation.environment`: `time_of_day` day / evening / night,
  `weather` clear / cloudy / rain / fog; GUI and camera only, the physics and the traffic are unchanged):
  a low warm sun in the evening; at night moonlight, lit windows (each its own light: warm or cool
  white, dimmer or brighter, some behind a curtain), glowing street lights that light the street
  down to the middle of the junctions, low beams that light the road ahead (the ego's two with
  shadows, one per traffic vehicle without, fading out beyond 90 m from the camera; the cameras
  see them too); overcast skies and soft shadows when cloudy; rain adds haze, wet
  glossy roads and sidewalks (with reflections), streaks around the viewing camera and umbrellas
  over 8 in 10 pedestrians (half of them clear vinyl ones, ビニール傘); fog hides
  the sky and the distance (contrast half at about 25 m, gone by about 100 m; the camera only).
  `doraware drive town --set simulation.environment.time_of_day=night simulation.environment.weather=rain`
* **LiDAR** (`--set simulation.sensors.lidar.enabled=true`; `[L]` shows the points in the GUI) sees
  what the physics has: the ground (sidewalks and blocks are raised for display only, so their
  points are at road level), building walls, tree trunks and poles to 3 m (no crowns), the
  traffic's boxes and the vehicles' boxes.
* **Radar** (`--set simulation.sensors.radar.enabled=true`; `[V]` shows the detections, red closing,
  blue opening) on the front bumper: a 90 x 10 degree fan of rays against the same bodies but the
  ground, each hit a detection with range, azimuth, elevation and the range rate from the hit body's
  velocity (the traffic's, a scripted actor's; walls stand) minus the sensor's; seeded noise (0.15 m,
  0.3 / 0.5 degrees, 0.1 m/s by default) and 5 % dropout. No radar cross section, multipath or ghosts.
* **Limits**: vehicles keep to lane centre lines (no swerving, no passing on two-lane roads: they
  wait behind a stopped ego vehicle there); a vehicle already turning through a junction when the
  ego vehicle comes does not stop for it (as on a real road, the ego has to wait); signals are fixed-time (no actuation); pedestrians cross
  only at crosswalks; traffic needs a level world (it does not follow a ground yet), so the PLATEAU
  worlds have none; the traffic sees the ego vehicle, the ego's planners see the traffic only as
  ground truth objects (no signal states are published yet).

### Compared with CARLA

The town aims at the street content of CARLA's towns (Town10HD and the like); it does not have
their rendering assets. A feature by feature comparison against CARLA's documented features
(0.9.x), as of this version:

| | CARLA towns | doraware Town |
|---|---|---|
| Road network | OpenDRIVE maps, curved roads, highways, roundabouts | a generated grid with a ring road curved at the corners and a roundabout: two- and four-lane streets, signalised junctions, curves, a parking lot (no free-form curves, multi-lane roundabouts or highways yet) |
| Traffic rules | right-hand traffic (most towns) | left-hand traffic, Japanese markings (道路標示), signal heads and cycles |
| Markings | lanes, stop lines, crosswalks, arrows | lanes, stop lines, zebra crosswalks, diamond marks, arrows, parking bays, tactile paving, blue bicycle navigation marks at the kerb of the two-lane streets |
| Street furniture | detailed props: lights, signals, benches, bins, bus stops, hydrants, hedges, ... | street trees in pits, hedges between them, street lights (Blender models) with banners on the arterials, bollards at the crosswalks, signal heads, utility poles with wires, guard fences, bus stops with shelters, park benches, litter and recycling bins, fire hydrants, air conditioner units, awnings, signboards, vending machines (hydrants, units and bins as CC0 scanned models when downloaded) |
| Buildings | hand-modelled, photo-textured meshes | procedural boxes in eleven urban colours and towers in six forms (setbacks, chamfered and rounded corners, crowns with spires, twisting glass towers), photo-textured walls (plaster, brick, concrete, tiles; optional download) with a facade shader (storeys; weathering (rain streaks under the windows, grime near the ground, soft blotches); windows recessed by parallax (the reveals show at an angle) with frames, sills, mullions and blinds, one glass tone per pane with a smooth reflection; shop fronts with fascias lettered with a glyph-like shop name and, behind the glass, a room per shop by interior mapping (the view ray meets its back wall 4.5 m deep, its side walls, its floor or its ceiling, darker deeper in and in the corners: shelves of goods, a café with tables, pendant lamps, a wainscot and pictures, clothes on rails, a bright konbini; floor tiles or boards, ceiling light panels); tile or panel joints), cornices, parapets with a metal coping, podiums (terraces round the tower with a parapet, most of them roof gardens: planted beds and shrubs between paved paths), gables, parapets, balconies, steel outside stairs on rear walls, rain pipes down the street wall's corners, dentils under the cornice of the classic facades (and of a tenth of the others), lawns with trees on the open ground behind and between the urban buildings, rooftop equipment (a stair penthouse at the back of the mid-rise roofs, rows of air conditioner units along the parapet, water tanks on stands, billboards on steel frames) on weathered paver roofs; window surrounds, sills, hoods, bands, fins, per building one of their variants (balconies with a railing or a solid parapet, a fifth of them with washing hung out on a pole, deep window frames, sunshade louvers, deep fins), shop front pilasters and classic stone facades (pediments or arched heads with keystones, balustrades, pilasters, arcades, quoins) modelled in Blender (no modelled ornaments beyond those, no photo-textured facades) |
| Surroundings | a few towns with terrain and distant scenery | generated outskirts (streets and blocks of buildings 420 m deep), fields and two rings of hills; not drivable |
| Road surface | photo-textured asphalt with cracks, patches, manholes, tyre marks | photo asphalt and pavers (optional download) or procedural, with tone variation, patches, cracks, stains, manholes, wheel paths along the lanes; sidewalks in 2 m squares of darker blocks and weathered |
| Vehicles | ~30 scanned / modelled cars, trucks, vans, motorbikes, bicycles | sedans, kei cars, minivans, crossover SUVs, one-box vans, taxis, box trucks, kei trucks and city buses modelled in Blender, an ambulance (one van, white with a red stripe and red beacons flashing in turn; it keeps to the rules like the others) (with Blender; else lofted procedural bodies and boxes); scooters with riders; cyclists on the sidewalks and on the kerb lanes of the four-lane roads, parked bicycles |
| Pedestrians | rigged, animated human meshes | a skinned body generated in code (`gui/human.gd`: one mesh, a skeleton per person; continuous tubes with rounded sections from the pelvis to the shoulders and down each limb, hands, rounded shoes on a flat sole; hips, knees, shoulders and elbows bend without seams, the hips dropping with the stride so the standing foot stays on the ground, walking with bent knees at their speed; posed within 50 m of the viewing camera), a head modelled in code (narrowing to the jaw and chin, flatter at the back towards the neck) with eyes set into the face, lids, brows, a nose ridge, mouth and ears, four hairstyles or a cap, clothes, bags and backpacks by look, children (8 in 100 on foot, 1.1-1.4 m, a little slower) with a school satchel (ランドセル), pairs walking side by side (15 in 100 walk beside the one before them: friends, a parent and a child; at the slower one's pace, crossing, boarding and going in together; a child and a grown-up hand in hand), people standing (at a light, a bus stop) looking about now and then and shifting their weight, a phone held up in front of the chest by those stopped alone on the sidewalk and a parcel in a courier's arms (the traffic's pedestrian rows carry what each one does), umbrellas in the rain (no scanned or sculpted meshes) |
| NPC behaviour | Traffic Manager (autopilot) and AI walkers | a deterministic model in Python: IDM, signals, junction priority, yielding to pedestrians and the ego, lane changes, buses serving their stops with passengers waiting, boarding and getting off, people going in and out of the buildings, taxis stopping at the kerb with their hazards on, cyclists at the kerb that the traffic passes; walkers that cross on the walk signal and stop for vehicles; invariants tested |
| Weather / time | sun angle, clouds, rain, puddles, fog, wetness, wind | day / evening / night, clear / cloudy / rain (wet roads, reflections) / fog (the camera; the LiDAR's beams are attenuated and scattered in fog and rain; radar unaffected) |
| Sensors | RGB, depth, segmentation cameras, LiDAR, semantic LiDAR, radar, GNSS, IMU, DVS, optical flow | RGB camera (GUI; lens distortion, motion blur, auto exposure, read and shot noise with the gain at night, lens dirt, rain drops on the glass, flare) with its depth, segmentation (20 classes), instance and optical flow images, LiDAR with range noise, dropout and weather (fog/rain attenuation, near false returns, wet ground), radar (range, angles, range rate; noise, dropout), an event camera (DVS, from the camera's frames), IMU (bias, noise), GNSS (in the world's geodetic frame; noise), ground truth objects and signal states |
| Determinism | synchronous mode; the Traffic Manager is deterministic with a seed | lockstep simulation, a seeded traffic model and sensors: a run repeats exactly |
| Footprint | Unreal Engine: a GPU with several GB of memory, tens of GB on disk | Godot 4 (a 140 MB binary) and Python; the town is generated in seconds |

Same cameras, side by side (CARLA 0.9.15 run locally on Town10HD with 100 autopilot vehicles and 200
walkers, a front camera at the town's mount (1.8 m ahead of the rear axle, 1.45 m up, 75 degrees,
1280 x 720) and the town's chase camera (8 m behind, 4.4 m up, 55 degrees); the town with its
photo textures and models; images kept locally, CARLA's assets are not ours to publish): the road
layout, markings, signals, sidewalks, street trees and hedges, fences, props and the density of
traffic and people are of the same kind (Japanese where CARLA's are American); CARLA is ahead in
its vehicle and building models (modelled, photo-textured cars and ornate facades against the
town's lofted bodies and boxes with a facade shader), its trees (palms and broadleaf trees with
leaves against shaded crowns) and its lighting. Since then the town's crowns have leaf cards (leaves
cut out by a shader), its lighting global illumination (SDFGI) and its cars panel gaps and spoked
rims: the gaps are narrower, not closed. A side-by-side of CARLA's published images showed
the same: the layout, markings, signals, furniture and traffic are
there; CARLA's photo-textured facades and asphalt, its detailed foliage and its lighting are
ahead. Since then the urban windows have modelled trims (surrounds, sills, hoods, bands, fins) and
the cars are Blender models. What is left to reach CARLA's level, in order: richer facades
(photo-textured or ornate, varied storeys and entrances); sculpted
people; more camera types (depth and segmentation are there; pedestrians segmented in their rest pose) and
lens effects (distortion, motion blur along the optical flow and auto exposure are there); optical flow of rigid bodies only (limbs, leaves); free-form curved roads, multi-lane roundabouts and
other junction types.

## Data and licences (read before using a world)

* **The data is not part of doraware.** The repository holds only *references*:
  the dataset URL, mesh codes, an origin and spawn points (`data/worlds/*.yaml`).
  `doraware world prepare` downloads the data and converts it on your machine into
  the cache (`$DORAWARE_CACHE_DIR`, default `$XDG_CACHE_HOME/doraware` or `~/.cache/doraware`: `downloads/` and
  `worlds/<name>/`). Do not commit downloaded or converted data, or screenshots of
  it, without checking the terms below.
* **PLATEAU** (国土交通省 / MLIT Japan, [Project PLATEAU](https://www.mlit.go.jp/plateau/)):
  the datasets on [G空間情報センター](https://www.geospatial.jp/ckan/dataset/plateau)
  are open data under the [PLATEAU site policy](https://www.mlit.go.jp/plateau/site-policy/):
  the 公共データ利用規約 (第1.0版, PDL1.0), which is compatible with CC BY 4.0
  (MLIT also permits use under CC BY 4.0, ODC-BY or ODbL). The copyright of the 3D
  city model open data belongs to the local governments. The terms ask you to:
  * **state the source**, e.g. 出典：「3D都市モデル（Project PLATEAU）大田区（2023年度）」（国土交通省）（URL）;
  * **state that you modified it** when you did: 「…」（国土交通省）（URL）を加工して作成.
    A converted world *is* modified (triangulated, re-packed textures, the terrain
    resampled, road heights placed and partly estimated), so the attribution of the
    built-in worlds says so;
  * not present modified data as if MLIT had made it;
  * note that some content can be restricted by other laws; the site policy names
    the Survey Act (測量法) for public survey results and points to the survey manual
    (3D都市モデル整備のための測量マニュアル,
    [handbooks](https://www.mlit.go.jp/plateau/libraries/handbooks/)), whose table 1 lists
    the features that are 公共測量成果 when made by it. For such results the Act itself
    ([e-Gov](https://laws.e-gov.go.jp/law/324AC0000000188)) requires the approval of the
    survey's planning body (測量計画機関, e.g. the city) before copying its figures (図表等)
    to publish them or make them available to the public (第43条), and any publication made
    with them must state that (第44条第4項). Neither the site policy nor the FAQ says
    whether rendered images or converted models of the open data fall under this. doraware
    therefore publishes **no** images or derived data of a world (not even in the README);
    check with the planning body before you do.
* Every world carries its **attribution** in its definition and manifest. The GUI
  shows it whenever the world is loaded (top centre), `doraware world prepare` and
  `info` print it, and each run's `scenario.json` records it. Keep it with anything
  you publish from a world (screenshots, videos, recordings).
* doraware's converter is its own code (Apache-2.0) and uses only Python packages
  from PyPI: numpy, scipy, shapely, Pillow and PyYAML (see
  [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)). The PLATEAU
  SDK library (libplateau, MIT) and its Godot binding
  ([godot-plateau](https://github.com/shiena/godot-plateau), MIT) were evaluated as
  references but are not used: they need a native build, libplateau links libcitygml
  (LGPL-2.1), and its FBX export needs the proprietary FBX SDK. A pure-Python
  converter keeps doraware free of native extensions of its own and of statically
  linked LGPL code (shapely's wheels ship GEOS, LGPL-2.1, as a separate shared
  library: see the notices).

Repository check (2026-11-05): every git object of every branch, unreachable ones included (1,081
files at the time of the check), was scanned by type and content. No PLATEAU data and no prebuilt native binaries are in the
history; the only CityGML-like content is the hand-written test fixture, and the only binary files
are the two documentation screenshots of the parking and road scenes (`docs/images/`), which the
maintainer confirmed are not the binaries this rule is about.

## How a PLATEAU world is made

`worlds/plugins/plateau/`: `source.py` runs the steps below (parameters in `params.py`; see
`data/worlds/kamata.yaml`), the other modules each do one part of them, named in the step:

1. **Fetch.** PLATEAU publishes a city as one ZIP (Ota City: 527 MB). Only the
   needed members are downloaded with HTTP range requests (`fetch.py`): for each
   3rd-order mesh code (標準地域メッシュ 3次, about 1.1 km x 0.9 km) the building
   (`udx/bldg`) and road (`udx/tran`) files and the textures (about 29 MB for
   `kamata`, extracted to about 200 MB of CityGML in the cache; the converted world
   is about 60 MB), and the terrain (`udx/dem`, one file per 2nd-order mesh: 5-32 MB
   compressed, 0.1-0.7 GB of XML). Members are CRC-checked and cached, so a rebuild
   works offline; the terrain files are not stored but read straight from the
   archive, and only the TIN of the world's mesh codes is cached (a few MB each).
   `citygml_url` may also be a local ZIP.
2. **Read** (`citygml.py`, `terrain.py`, streaming): buildings with LOD2 thematic
   surfaces (wall, roof, ground, ...) and their `rgbTexture` coordinates, else LOD1
   solids; roads with LOD2/3 traffic areas by `function` (carriageway, sidewalk,
   median, parking, track), else LOD1 surfaces, with the road's `function`
   (Road_function) and `uro:sectionType` (通常, 高架橋, 橋梁, 交差部, アンダーパス,
   トンネル; road surface polygons: `roads.py`); the terrain's `dem:TINRelief` of each mesh code. The CRS must be
   EPSG:6697 (JGD2011 latitude, longitude + height, T.P.); other CRSs are refused.
3. **Project** (`worlds/geo.py`): a Transverse Mercator projection of GRS80 with
   its origin at the world's `origin` and scale 1 there (the Japanese plane
   rectangular system with the origin moved), accurate to well below a millimetre;
   distances are true to 1e-4 within the few kilometres of a world. x east, y north.
4. **Heights** (see [Heights](#heights-terrain-bridges-and-elevated-roads)): the terrain
   is resampled to a grid (`terrain.resolution`, 4 m), and everything is placed
   relative to the terrain height at the origin (`origin_height`: the DEM there, before the terrain is
   conditioned under roads): buildings at their
   surveyed heights, roads on the terrain, bridges and elevated roads above it.
   Structures without walls (building class 3003 / 3004 普通・堅ろう無壁舎: canopies,
   arcades, carports) are shown by their roofs only and are not walls, so the road
   under them stays drivable (239 of them in `kamata`).
5. **Mesh** (`worlds/mesh.py`, `atlas.py`, `gltf.py`, `ground.py`, `decks.py`; the layers in
   `buildings.py` and `layers.py`, their colours in `style.py`):
   constrained Delaunay triangulation in each polygon's plane (no new vertices, holes
   kept), facade textures packed into 4096 px atlases with padded edges. The terrain
   is a mesh textured with the road surfaces at grade painted onto it
   (`terrain.paint_resolution`, 0.5 m per pixel), so roads at grade *are* the terrain:
   no gaps or z-fighting on slopes. Sidewalks and islands are cut by the terrain
   triangles and raised on them (15 / 18 cm) with kerbs; decks get a 1 m slab,
   parapets and, under elevated roads, piers. One GLB per layer (buildings per tile,
   `terrain`, `roads`, `decks`), split into chunks (`chunk_size`) for culling.
6. **Write** `manifest.json` (worlds/manifest.py, format 3; a world prepared by an
   older doraware is not loaded and is prepared again), `ground.bin` (the drivable
   ground: terrain and deck tops as float32 triangles in the Godot frame),
   `collision.json` (building footprints: the union of the bottom faces of all LOD1
   solids of a building, all its parts, with courtyards as holes, or of its LOD2 ground
   surfaces without LOD1, with their base and top heights; buildings without either are
   counted in the notes; and the deck barriers; map frame) and `surfaces.json` (road
   surfaces by class and level: `ground`, `bridge`, `expressway`, `overpass`,
   `measured`, `unplaced`; map frame; both JSON files carry `"frame": "map"`), then check that every spawn point's vehicle footprint is on a
   drivable surface at grade (carriageway or parking) and at least 0.5 m from a building
   wall or a deck barrier (`worlds/check.py`). A world that fails the check is not marked as prepared, and
   the check runs again, with the run's vehicle, whenever a drive starts.

**Accuracy.** Buildings and roads come from the same dataset and the same projection,
so they line up as well as the data does (地図情報レベル2500). Checked on the built-in
worlds: building footprints cover 0.6 % (`kamata`) and 0.1 % (`heiwajima`) of the
carriageway area, mostly as slivers along road edges (a few decimetres); two buildings
per world lie partly on a carriageway in the source data itself. In the GUI, the building
footprints projected with the top camera's geometry match the rendered buildings best at a shift of
0 px (searched over ±12 px at about 0.4 px/m) for both `kamata` and `heiwajima`; with the
perspective overview camera, footprints projected on the ground match within 1 / 4 px (the residual
upward offset is the building bodies rising above their footprints). In the chase view the kerbs
of the data's sidewalks lie a median 1 px from edges in the rendered image (496 kerb points of
`kamata`; the best shift found is no better, the worst 10 px; region contrast is useless there because
of the shadows across the road). The metric was validated by displacing the data on purpose: 1 m
across the road gives 11 px, a 1 deg / 3 deg rotation 17 / 38 px (shifts along this east-west road
change little, 0.5 m / 2 m east give 2 / 3 px). Display and physics share the same frame; `tests/integration/test_prepared_worlds.py` checks the data side
(mesh vertices within 5 cm of 99 % of the wall corners, building bases on the ground, no barrier blocking a
road at grade). Building bases and the terrain come from different surveys and agree to a median
0.05 m (95th percentile 0.24 m) in `kamata`, 0.03 / 0.27 m in `heiwajima` and 0.20 / 1.87 m in
`nishishinjuku`, where buildings stand on plazas of the upper level (each world's notes give the
numbers; the terrain smoothing under roads reaches one grid step beyond them, under the edges of
buildings beside the road: before it, 0.04 / 0.21, 0.03 / 0.16 and 0.20 / 1.86 m).

With the terrain and real heights (code `5dbb5bc`; measured again with the conditioned terrain), the top camera's renders were checked again
against the data by region contrast: the building footprints (bright roofs) and the carriageways at
grade (dark paint), projected with the top camera's orthographic geometry, give the highest contrast
at a shift of 0 px (searched over ±12 px at 1.8-2.5 m/px) in all three worlds, and about half that
contrast 3 px off (`kamata` 63.5 / 25.7 and 59.4 / 22.9, `heiwajima` 78.4 / 51.0 and 44.2 / 22.7,
`nishishinjuku` 39.7 / 22.1 and 43.2 / 22.8). The metric was validated by moving the data on purpose: with the
footprints and carriageways moved 4 m east and 4 m north, the best shift is (-2, +2) px in all three
worlds, i.e. it finds the 4 m offset (1.6-2.2 px at these scales). The perspective cameras were checked the same way with the
vehicle parked at its spawn point (the cameras of `camera_rig.gd` reproduced, the data projected at its
heights): in the overview the carriageways at grade give the highest contrast at 0 px in all three
worlds (20.8 / 36.9 / 26.5 against 13.7 / 22.3 / 17.3 at 3 px) and the roofs (footprints at their top,
partly hidden behind taller neighbours) at 0-2 px; moving the data 4 m east and 4 m north halves the
contrast at 0 px and moves the best shift by 3-4 px. In the chase view the outline of the carriageways
within 30 m lies a mean 1.1 / 0.0 / 0.1 px (`kamata` / `heiwajima` / `nishishinjuku`) from edges in the
image (top 4 % gradients, capped at 10 px); moving the data 1 m across the road raises that to
9.3 / 2.7 / 3.0 px (1 m along the road changes it little, as expected for edges along the road). The vehicle starts on the spawn points' carriageways
(checked by `worlds/check.py`) and follows the same ground (`ground.bin`) that is displayed.

## Known limitations

Maintainer decisions (2026-11-04): no world images are published, README included, until the Survey
Act question is settled; the estimated heights below (expressway, bridges, crossings, piers) are
accepted as labelled estimates; the unreachable `heiwajima` expressway is accepted as a known
limitation. The steep terrain of the 4 m grid and the deck surfaces steeper than 12 % were first
accepted too, then fixed on the maintainer's request: the terrain under roads is conditioned and
bridge decks are grade-limited (see "Heights"); what is left is given there. On 2026-11-05 the maintainer,
shown screenshots of each, accepted the limitations below (the sunken underpass in `kamata` raised towards
the roads crossing over it, the bridges with less than 5.5 m clearance, embankments partly levelled by the smoothing) and the
rule that measured roads rising more than 1 m above the DEM keep their heights as decks.


* No road markings, traffic lights, signs or street furniture are drawn: the road data of these
  datasets (LOD1-3 `tran`) has no markings (LOD3 TrafficArea functions are carriageway,
  intersection, sidewalk and island only), and city furniture (`frn`) is not read yet. Markings
  would come from a lane map ("Towards autonomous driving in a world"), not be invented. The ground
  outside the roads is painted a neutral paving grey (the data does not say what it is).
* Scripted actors and the scenario's static obstacles do not follow a world's ground yet, so a scene
  with a world ground and any of them is refused at reset (instead of simulating them at height 0);
  the city scenarios use none of them today. The traffic does. Pedestrians: a city model with
  sidewalk surfaces takes `simulation.traffic.pedestrians`: `simulation/traffic/city.py` walks each
  sidewalk as a loop 0.8 m inside its outline, 1.6 m off the carriageways (where the data's
  sidewalk and carriageway areas overlap, and people walk beside the line), not round traffic
  islands (sidewalk areas with most of their edge along carriageways), with NPC vehicles also off
  the lane graph's lanes (1.2 m each side of a lane, then 1.6 m: where the data's carriageways do not
  meet, the estimated lanes cross areas it has as sidewalk), at the ground's height
  (`ground.bin`) plus 0.15 m; no crosswalks (the data has none), so they keep to their sidewalk.
* **NPC vehicles in a city model (experimental, off by default)**: `prepare` estimates a lane graph
  from the at-grade and bridge carriageways (`worlds/plugins/plateau/lanes.py`, `traffic.json`,
  an `ESTIMATED` note): the carriageway's medial axis gives roads and junctions; roads of 5 m or
  more get 1, 2 or 3 lanes each way by width (30, 40 or 50 km/h), kept 1.3 m inside the
  carriageway's edge; at each junction the two widest arms are the priority road and the others
  have a stop sign (一時停止: the traffic model stands there 1 s, then gives way); dead ends (where
  the extent clips a road) turn round on a loop beyond the end; a junction takes 2 vehicles at a
  time (3 with more than 8 connectors), as a roundabout does, so that crossing and turning traffic
  does not lock up inside it; connectors keep 1.5 m from the carriageway's edge (straight on too:
  long ones crossed the sidewalks where the data's carriageways do not meet), turns 3 m from buildings
  (a turning front swings out), their ends on the lanes they join; buildings over the carriageway
  (the data's footprints overlap the road areas) are cut out of it first, so that lanes keep off
  their walls as off a kerb (lanes whose 1.8 m body would touch a building, away from the extent's
  edge: 23 instead of 84); every lane gets a point every 0.5 m (as the town's) before the conflicts
  are found from them (turns moved in off the kerb had straight chords of up to 13 m without
  points, and a vehicle waiting on one stood in the crossing traffic's way); roads steeper than 15 % somewhere
  (the data's steps) get no lanes; heights from the roads' own. Real
  lane counts, one-way streets, signals and turn rules are not in the data. Narrow streets get
  2.2 m lanes and some roads bends of a few metres: a bus or a truck turns into a lane only if it has
  no other way when the lane is not 0.4 m wider than itself, or as much as its body swings out on the
  lane's tightest bend (length^2 / 8 radius; it and the oncoming traffic would not pass). `kamata`: 299 roads,
  752 lanes (43 km), 333 stop signs, 1 steep road left out (prepared in about 35 s). Turn it on with
  `doraware drive kamata --set simulation.traffic.vehicles=100`. Narrow streets are pinches
  (`TrafficModel._pinch_zones`): where the bodies of two vehicles on the oncoming lanes would touch
  (lane centres 2.2-3 m apart; on bends a long body's corners swing over), found per size class (cars,
  trucks, buses) when the model starts, the one that reaches the pinch later waits before it (one
  already in a junction first, then one that cannot stop before it, then the sooner one), before a
  pinch at a road's start at the stop line of the junction before (and is then not counted as coming
  for that junction's conflicts; standing at that line with its front just over it counts as before
  it); one standing in it is waited for only if its body is in the way, also by one already in the
  pinch, and also where waiting for it would leave the waiting one's rear in the junction (then it
  waits at the stop line). A dead end's turning loop (a connector from a lane back into a lane of the
  same road the other way) and the lanes it leaves and joins are pinches too, and the loop takes one
  vehicle at a time: the next waits at its stop line, clear of the loop's end; where the street to
  the loop is narrow (its two lanes a pinch) whatever goes in comes back along it, so the next waits
  before that pinch (at the stop line of the junction before if the pinch starts at its exit) while
  another is ahead in it, in the loop or on its way back out. So is a junction's
  movement passing the end of a road it does not come from or lead to (a mouth: a turn sweeping over
  that road's stop line): one coming along that road waits before it for one coming on the movement
  (not for one held at its own red light), and one before the junction waits at its own stop line,
  not in the junction, for one standing at that road's end in its way, or about to stand at its
  stop line in its way (within `PINCH_T` of it, or within `PINCH_NEAR` = 10 m however slowly it
  comes; then not counted as coming). A vehicle waiting in a junction for a conflict zone further on stops before an earlier
  zone rather than in it (except a far turn waiting for the oncoming traffic). `kamata`: 168 pairs of
  road lanes, 2388 mouths, 44 loops and 190 pairs of close connectors (the town: 56 mouths, 50 pairs).
  **Not up to the town's standard**: ten-minute runs on `kamata` (100 vehicles, 300 pedestrians;
  seeds 0-23) show no sampled frame (every 0.2 s) with two vehicles touching and no vehicle within
  0.25 m of a pedestrian, but standstills of 253 and 254 s on two seeds (7, 18; the others at most
  192 s; 3-23 `deadlock_breaks` per run; 244-268 km driven): two buses swapping between two narrow
  streets, each standing in the street the other is about to enter (no way out without backing up),
  and a bus that pulled out from a stop sign into a mouth while a taxi without a stop line came to
  the road's end, standing a little past it, not where the stop line would be. Waiting also for one
  about to stand at a mouth (above) removed the locks on seeds 2, 5 and 20 (a far-turning truck
  going into its junction while a bus slowed to its stop line on the narrow street it turns into);
  predicting that stand also up to 1.5 m past a road's end without a stop line removed seed 18's but
  locked seeds 6 and 14 (382 s; the same with it only on roads without a stop line or stop sign:
  three vehicles and a scooter in one junction, each standing in another's way), and was not kept.
  Seed 7's lock is a chain of two narrow streets: a bus enters a 12 m narrow street whose way out
  is the far end of a 118 m narrow street another bus is already driving along towards it. Not
  kept, each on seeds 0-23: one waiting before a pinch also stopping short of a pinch its way out
  shares with the one it waits for (seed 7 unchanged; 251 and 353 s on seeds 1 and 11), and the one
  at the stop line before a junction counted as coming into the narrow street after it (seed 7
  unchanged: the bus on the long street sees the other only once it is in the short one and stops
  just inside its pinch). It needs a reservation of both streets at once; tried as one waiting before
  the first of two narrow streets in a row (through one junction) while one coming the other way is
  in or reaches the second first, it made things much worse (standstills over 200 s on 22 seeds,
  up to 592 s, and overlaps on two): a vehicle held back before a narrow street blocks the junction
  behind it, and Kamata has such pairs at many junctions. Tried after these rules, each on seeds 0-23, and not kept: a vehicle on the
  movement in a junction yielded to at a mouth however long it stands (locks over 200 s on 17
  seeds); a vehicle locked for 60 s backing up slowly by up to 4 m where its lane behind is free
  (one seed over 200 s instead of four, but the one that backed up and the one it let by met in a
  narrow street, and once it waited for that, other seeds locked again); pinch zones sampled also
  where the data's lane line turns (a 15° kink within 0.5 m lets a bus body touch the oncoming
  truck between the 1 m steps: it is real, but the new zones moved the traffic to other contacts
  on other seeds); and a last check before each step that stops a vehicle whose next pose would
  touch a body (overlaps on six seeds where it missed an overtaking vehicle's offset, standstills
  over 200 s on 13). Each rule change moves this graph's traffic to other places, so these runs
  measure it rather than prove it. Before these rules seeds 0-11 showed 2, 0, 0, 0, 0, 0, 1, 0, 0, 3, 0 and 0
  frames (two vehicles on one turning loop, a bus and a minivan on two turns into lanes side by side),
  a truck swinging over a sidewalk's edge by a pedestrian, and gridlocks of 474 and 447 s (a truck
  turning into a narrow street a bus stood in; a car stopped in a junction across another's
  path). Tried for the loop before: the loop's end as a pinch with its own start locked traffic
  (standstills of up to 543 s), and a loop taken one at a time with the next waiting at the line
  inside the loop end's pinch locked it too (both waiting for each other); trucks and buses kept off
  dead ends whose loop is tighter than their width (other spawns: standstills of 338-474 s on four
  seeds). Before the mouths: 10 frames in 3 events (the mouths' first version,
  which let a vehicle enter the junction and stop in it for one standing in its way, locked traffic
  for 538 s; a stop line set back before such turns left 9 frames); 26 in 11 events
  before the pinches, 8 of them on narrow streets), none with a vehicle within 0.25 m of a pedestrian (2 before
  the walkways kept the kerb gap from lanes running just beside a sidewalk, not only from lanes over it; 167 before the
  walkways kept off the lanes, 337 before the straight connectors were kept on the carriageway: car bodies over the edge of a sidewalk at junctions, where
  the data's kerbs and the estimated lanes disagree; people on a sidewalk wait for a body over its
  edge in their way, but one sweeping in from the side still reaches them; turns kept off the
  buildings come nearer the sidewalks; a kerb lane is only as wide as the room to the
  carriageway's edge, so that road cyclists and taxis at its edge stay off the sidewalk); 245-268 km
  driven. No vehicle touched an ego vehicle parked at
  either spawn point (5 minutes, 80 vehicles). The town's invariant tests do not cover this graph.
* **Autonomous routes in a city model (experimental)**: the town's random routes (`TR-<n>`) in a
  world with a lane graph, `configs/city_routes.yaml` (scenario source `routes`,
  `evaluation.routes.world`, default `kamata`; lane_follow, no NPC vehicles by default: it does not
  know the graph's stop signs, the NPCs do). Routes do not use the turning loops at dead ends.
  `kamata` TR-000..TR-059: 53 reached the goal (within 0.02 m, also on grades: the
  controller's grade feed-forward, docs/mpc.md §8a; without it some stopped 0.14-0.33 m short);
  6 touched a building in the last 1-2 m of a turn, where the lane it joins starts 1.2-2.5 m from a
  building's corner and the body is still turned (a turn's shift off buildings fades out over its
  last 4 m so that it meets that lane; moving lanes off buildings locally was tried: it made other
  routes touch buildings and the NPC traffic worse; a junction grown where its exits pass a
  building's corner would be the fix),
  1 stopped on the lockstep's control command timeout (load). Before the buildings were cut out
  of the carriageway: 46 of 60, 11 touching a building. A route set depends on the graph: lane ids change with it, so compare on many routes.
  `doraware run --config configs/city_routes.yaml --suite random --random 60 --workers 3`.
* The converter leaves 1.7 m under decks over roads (the default vehicle's 1.55 m collision box +
  0.15 m) and records it (`deck_room` in the manifest); a drive with a taller vehicle is refused at
  start (`worlds/check.py`).
* The expressway in `heiwajima` cannot be reached (its ramps cannot be identified in the data).
* Overlaps narrower than a car (footpaths under a deck) are not checked for clearance.
* Some road at grade is still steeper than 12 % and a few deck patches are steeper than `max_grade`
  (figures in "Heights" and in the notes): where a bridge must meet its joints and clear a road
  below, and in the measured Shinjuku data itself. The terrain conditioning partly levels
  embankments and sunken streets beside a road with it.
* Tunnels are open cuts: a passage under a road at grade (1 in `kamata`) is not cut there and runs
  over that road's terrain; bridges with less than 5.5 m clearance are noted (8 in `heiwajima`).
* A passage counts as having two ends when it meets roads at grade on opposite sides of its centre:
  a hairpin (both ends on one side) counts as a dead end and is not carved, and a dead-end stub much
  wider than it is long, with carriageways far apart at its end, is carved to their height. Neither
  occurs in the built-in worlds; both are noted in the notes' carving counts.
* The joint self-check looks 0.6 m past a deck edge; where the data leaves a gap of about 0.65-1 m
  between a deck and the road it joins, a barrier on that joint is not counted.
* A road crossed right at a bridge's abutment, with a step of the terrain inside it, can leave a
  barrier on the joint (the abutment and the road differ by more than the joint slack). The
  joint self-check reports it as `CHECK:`; none of the built-in worlds has one.

## Heights: terrain, bridges and elevated roads

PLATEAU road surfaces of LOD1/2 are 2D: by the survey manual their height is 0, and
bridges (`brid`) are modelled only in some areas (none in the built-in worlds' tiles). So
the converter (`elevation.py`, `decks.py`) places the roads:

| Road | Height | Source |
|---|---|---|
| at grade (most) | the terrain, conditioned under roads (below) | DEM (measured) + **estimate** |
| measured (LOD3 with heights, e.g. Shinjuku) | per road: if any of its surfaces rises more than `measured_deck` (1 m) above the DEM (decided before the terrain is conditioned below; measured polygons steeper than 45° are kerb or wall faces, not surfaces, and are left out, counted in the notes), the whole road keeps its measured heights (also its parts at grade, which are then decks: not painted on the terrain, not spawn surfaces), blended into the terrain only where it joins a road at grade end-on and their heights already agree within 1.5 m (over at least 10 m, at most `max_grade`; counted, **estimate**); never along a road beside it at another level (the lower street beside an upper deck); a joint with a larger difference is a drop between levels and keeps its barrier (counted); else the terrain. Per surface does not work: the measured heights and the DEM differ by more than 0.5 m on thousands of Shinjuku surfaces | data (+ **estimate** at the joints) |
| bridge (`sectionType` 3; touching bridge roads are one bridge, PLATEAU splits roads) | the heights of the roads it joins at its ends (abutments: the terrain 1.5 m inside the joined road, or at the nearest point of the road where it is narrower; a long joint parallel to both the bridge and the road it joins counts only if that road is within 1.5 m of the height the bridge's ends give it there (interpolated between them), not a road alongside at another level; where its other joints are shorter in total than the bridge is wide, nothing is dropped: a wide, short bridge keeps its ends, a narrow one still drops a road alongside), **interpolated** between them (inverse distance), not the river bed, then limited to `max_grade` on a 1 m grid (steps along the grid axes at most `max_grade` x (cos φ, sin φ) per metre: the deck is interpolated on two triangles per cell with their legs along the axes, so no point of it is steeper than `max_grade`. φ = 45° first (8.5 % along each axis, 12 % on a diagonal); where that leaves the bounds in conflict, φ is tilted towards the bridge's long axis (a bridge along a grid axis can then rise at up to 11.8 %). The abutments are kept within 0.1 m (`JOINT_SLACK`) of the joined roads' heights 1.5 m inside them (at the joint itself the approach's grade over those 1.5 m adds to that, about 0.1-0.2 m on a 6-12 % approach, below the 0.5 m step that closes a joint), and the deck takes exactly the heights of a road it overlaps at its level (level junctions, junctions; at the 1 m grid nodes; between them, at the edges of a sloping road, up to about 0.1 m off), the lift over crossed roads is a floor; the deck is the mean of the largest and smallest grade-limited fields around the interpolation, clipped between the lowest and highest grade-limited decks those bounds allow (exact); where the bounds leave no such deck for either φ the steepest grade left is noted, a `CHECK:` above 30 %; up to 1.5 m beyond the bridge's outline its heights are the grade-limited deck's, the nearest one where the grid ends); where it overlaps a road (at least a car wide) at that road's level (a junction) it takes that road's height, blended out at most at `max_grade`; a bridge that reaches no road at grade is not placed as one (drawn on the terrain, level `unplaced`, counted) | DEM + **estimate** |
| bridge over a road at grade (overlap in plan, deck more than `crossing_step` above it) | lifted towards `crossing_clearance` (5.5 m: 4.5 m 建築限界 of 道路構造令 第12条 + deck) above that road, the lift zero at the abutments and junctions and its ramps planned at `max_grade` / √2 (8.5 %, what the grade limit allows in every direction, so the deck keeps them); less clearance where that is all such a ramp reaches (counted). If even then a car would not fit below (`CLEARANCE`, see below), the road is a junction: the deck comes down to its height at 8.5 %, steeper if an abutment is closer than that allows (the grade is noted), and is met at its height like a level junction where even that would be steeper than 30 % (a road that close to its end; counted); the deck between it and the abutment then keeps the abutment within 0.1 m and the road's own heights and is as steep as that needs (noted, a `CHECK:` above 30 %) | **estimate** (the DEM smooths embankments) |
| urban expressway (Road_function 5) | `expressway_height` (12 m) above the terrain smoothed over 40 m (it follows the lie of the land, not each bank) over its whole length | **estimate** |
| viaduct (`sectionType` 2, not an expressway) | up to `overpass_height` (7 m), `grade` (6 %) ramps to the roads it joins end-on, steeper where it must clear a road it crosses near its end (up to `max_grade`, less clearance if that is all it reaches; if a car would not fit below even so, that road is one of its ends; counted) | **estimate** |

Road_function 5 is 都市高速道路 in the PLATEAU codelist (checked in the Shinjuku City 2023
archive's `codelists/Road_function.xml`; Ota City's 2023 archive uses the code, but its codelist
file omits the entry). In `heiwajima` the roads at grade end at the expressway's edges (no road
surface under it in the data), so the ground under expressways and viaducts is painted as paved
(part of the estimate).
Expressway on/off ramps cannot be told apart in the data, so they stay at
grade and the expressway is not reachable by car (a barrier runs along its edges). Piers are
drawn only under roads with estimated heights, at assumed positions (every 25 m) and never on a
road below; bridges and measured decks get none (the data does not say where their supports are).
Estimated heights are listed in the manifest notes (`ESTIMATED: ...`; written by `notes.py`), the manifest says
`estimated_heights: true`, and the GUI then shows "一部の地形・高架・橋の高さと橋脚は推定 /
Some terrain, elevated road and bridge heights and the piers are estimated (not in the data)"
with the credits. The parameters are in each definition's `plateau.elevation` (`expressway_functions`,
`viaduct_sections`, `bridge_sections`, `passage_sections`, `expressway_height`, `overpass_height`, `grade`, `max_grade`,
`end_contact`, `measured_deck`, `crossing_step`, `crossing_clearance`) and `plateau.terrain`
(`enabled`, `resolution`, `paint_resolution`, `road_smoothing`: 0 switches the smoothing and the lowering under bridges off, the measured burn-in and the tunnel carving stay). The section lists must not overlap. Without any DEM the ground is level (and not conditioned); a mesh code
without a DEM relief takes the nearest height of its neighbours (`ESTIMATED` in the notes); the
notes also give the share of the terrain grid outside the DEM (filled with the nearest height,
mostly the margin around the world).

A deck edge gets a **barrier** (a collision wall and a parapet) wherever the other side is not
a road surface at the same height (within 0.5 m): along the sides of a bridge or an
overpass, not where it joins a road. Decks have a 1 m slab, thinned down to 0.3 m where a car
needs the room below (1.7 m: the vehicle's 1.55 m collision box + 0.15 m, + 0.1 m for the terrain
between barrier points): the data's roads pass under decks that a 1 m slab would close. Where a
deck is less than `CLEARANCE` (2.1 m) above the terrain the barrier reaches down to the ground (a
car would not fit below); higher up, roads below pass under it. The converter checks itself
and writes `CHECK:` notes (the prepared-world test fails on any): barriers on a joint where a deck is
meant to meet a road at grade (its ends, level junctions, junctions), measured surfaces
moved more than 1.5 m from the data, bridge decks sagging below every road they join, estimated decks lying wholly below the terrain (their heights went wrong), decks less
than `CLEARANCE` above another road surface they overlap (at grade or a deck; overlaps at least 1.5 m
wide: the data's polygon edges overlap by slivers), and bridge decks the grade limit leaves steeper
than 30 % (not drivable). The joint check looks across the deck edge into the roads the deck is
meant to meet there (the whole road of a level junction or junction, not only its overlap). Barriers are cut where they would stand, low, inside a road the deck meets at its height (a
level junction or a junction; deck edges are judged in 2 m pieces, which would otherwise reach up
to 1 m into it), nowhere else; overlaps narrower than a car (slivers where the data's polygon
edges meet) are neither crossings nor junctions, and the
test measures any low barrier length inside the roads at grade.

The terrain is the DEM on a 4 m grid: kerbs, retaining walls and banks become slopes across a
road, and the DEM is the surface above a tunnel. Under the roads at grade the converter conditions
it (`conditioning.py`, all noted):

* measured (LOD3) road surfaces at grade set the terrain under them, each from its own vertices
  (a footway beside a carriageway keeps its height; 12,979 grid points in `nishishinjuku`; data);
* roads through underpasses and tunnels (`passage_sections`; touching ones are one passage) are
  carved to the heights of the roads at their ends (an open cut, only lowered, linear between two
  ends before the smoothing below; one that does not meet roads at grade at both of its ends (two joints on opposite sides of
  its centre; lanes or carriageways side by side at one end count as one end; bridges, viaducts and
  expressways are not ends: they are not at the terrain under them) is not carved, nor is an
  expressway section in a tunnel (its own estimated height), both noted; 2 roads in `kamata`;
  **estimate**). A road at grade crossing over the passage is kept; the passage then runs over the
  terrain there (no tunnel geometry; 1 of the 2 in `kamata`, noted);
* under the other roads the terrain is smoothed over `road_smoothing` (12 m, a Gaussian over the
  grid points on roads only, so a bank beside the road does not pull it; **estimate**). Carved
  passages are smoothed too: their cut stays where no road crosses over them, but a sunken underpass
  that roads at grade cross over is raised towards those roads (in `kamata` by up to 4.3 m above the
  DEM, nearly to the crossing roads' level, at grades of at most 3.5 %): it is driven at about their
  level, not under them. 99 % of the
  points move by less than 1.6 / 2.5 / 2.9 m in `kamata` / `heiwajima` / `nishishinjuku` (up to
  4.9 / 4.4 / 6.7 m where an embankment or a sunken street lies beside a road: those are partly
  levelled with it). The surfaces of measured decks that leave the terrain (an upper deck, the
  underpass below it) are not part of it (the cells within a grid step of another road may still
  be smoothed);
* under bridges the terrain is lowered (never raised: a river bed stays) towards the smoothed roads,
  so that it does not stand above a deck near its ends (108 / 351 / 154 grid points, by up to
  1.1 / 1.8 / 3.6 m; **estimate**, hidden under the deck).

Roads at grade then run over terrain steeper than 12 % / 25 % / 50 % on 188 / 0 / 0 m² in
`kamata` (from 8,892 / 4,816 / 1,812 m² on the plain DEM), 776 / 64 / 0 m² in `heiwajima` (from
10,692 / 4,072 / 1,192) and 256 / 116 / 12 m² in `nishishinjuku` (from 3,936 / 1,524 / 340); the
car feels those grades.
`max_grade` limits the ramps the converter makes (lifts, descents) and bridge decks; the deck
surface left steeper is 0 m² in `kamata`, 5 m² in `heiwajima` (thin triangles of the deck mesh, about 0.1-0.2 m wide and 3 m long, whose planes through three points of the grade-limited deck are steeper than it) and 967 m² in `nishishinjuku`
(908 m² of it as steep in the measured data; from 158 / 1,312 / 977 m² before; 45 measured roads
there rise more than 1 m above the DEM and keep their heights). In `heiwajima` 8 bridge roads clear
a road they cross by less than 5.5 m (noted; as many as before the grade limit). A measured deck takes the heights of each of its
surfaces (a road's surfaces lie at different levels); surfaces listed twice in the data (23,743 in
`nishishinjuku`) are read once. Deck parts more than 0.5 m below the terrain (measured underpasses and tunnels
that the DEM does not show, decks beside embankments: 3,893 m² in `nishishinjuku`, 9 m² in
`heiwajima`) are left out, so the car stays on the
terrain above them. Where a deck **rests on the terrain** (within `decks.REST` = 0.15 m of it, above or
below: the parts at grade of measured roads, bridge abutments) the terrain is cut away under it, in
the display and in the ground alike, so the deck's surface is the one seen and driven on. Before, both
were drawn there and crossed each other on the 4 m grid: in `nishishinjuku` 46,000 m² of measured deck
surface lay within 5 cm of the terrain and 12,000 m² crossed it, which showed as flickering patches
(z-fighting). The cut is exact (the deck parts are clipped at -`REST` and +`REST` on each terrain
triangle), so its edges step by at most `REST` (drivable) and it never opens a trench where a deck
dips under the terrain (a tunnel portal: the car stays on the terrain there, as before); where the
terrain stands above the deck at the cut, vertical skirts close the step (display), and where the
deck is above it the deck slab (at least 0.3 m) closes it. The cut covers 61,431 m² in
`nishishinjuku`, 2,033 m² in `kamata` and 6,022 m² in `heiwajima`
(noted); `tests/integration/test_prepared_worlds.py` checks that no terrain lies on a deck.


## In the simulator

* `SimulationScene.world` names the world. The Godot backend resolves it
  (`require_world`: a clear error if it was not prepared) and sends the layers,
  footprints and attribution with the reset request.
* **Physics** (`simulator/godot/scripts/sim/world_walls.gd`, `world_ground.gd`): every
  footprint edge is a static wall from 1 m below the building's base to its top (at
  least 3 m), and every barrier a wall along its deck edge, in one concave shape.
  Contacts count as collisions (`collision_objects: building`). The ground
  (`ground.bin`) is a concave shape on its own collision layer that nothing collides
  with: the vehicle casts rays at it under its rear and front axles every step,
  follows the rear axle's height and feels the grade (`-m g sin(pitch)` along the
  vehicle; the parking lock and the brakes hold against it). The dynamics stay
  planar otherwise (no roll, no suspension, no airborne vehicle); steps up to 1 m
  above or 4 m below the axle are followed (decks are at least 2.1 m above a road below). A step on which an axle finds no ground
  keeps the last height and is counted (`SimulationStatus.ground_misses`); any such
  step fails the run ("lost the world's ground"). A drive starts on the lowest ground
  under the start pose (at grade, never on a deck above it); a ground file that cannot
  be read, or no ground under the start, fails the reset. The state reports the height
  and the pitch (`VehicleState.pose`).
* **Display** (`scripts/gui/world_view.gd`, GUI only): the GLB layers are loaded at
  runtime (Godot's glTF importer), facade textures get mipmaps and anisotropic
  filtering. Walls without a photo get generated storeys and windows
  (`scripts/gui/facade.gdshader`), the painted terrain and road surfaces a fine grain
  (a detail layer), the car model is pitched on grades and the driven path follows
  the ground. City worlds use filmic (AgX) tone mapping, screen-space ambient
  occlusion and indirect light, a brighter sun, 260 m shadows and distance haze, exposed a little
  under the default with more contrast (deep shade, haze on distant buildings: closer to CARLA's
  Town10HD through the same cameras);
  parking and road scenes keep linear tone mapping so the overlay colours match the
  legend. Headless runs never load the meshes.

## Driving a world

The app (`doraware`) lists the worlds: drive a prepared one, or prepare one from there (its data
and terms are shown first). `doraware drive <world> [--spawn <name>]` starts the app with that
drive. In a drive, Esc opens the menu (another world or spawn point, a scenario); the keyboard
operator is not in control while it is open, so the car brakes to a stop. Each drive runs
`configs/drive.yaml`:
`dataflows/manual.yml` (the `teleop` node instead of planning and control), the
`city` scenario source (a free drive from the spawn point, vehicle in PARK), the GUI
keyboard as the operator and real-time pacing.

| Key | Control |
|---|---|
| Up / Down | accelerator / brake (pressure builds while held) |
| Space | full brake |
| Left / Right | steering wheel (returns to the centre when released) |
| P R N D | gear selector (a shift needs a standstill) |
| Z / C | left / right indicator (press again to cancel) |
| X | hazard lights |
| 1-4, G, H | cameras, grid, help (as in every run) |
| Esc | the app's menu: another world or spawn point, a scenario (the car brakes to a stop meanwhile) |

The cameras follow the mouse as in every run (README, "The simulator GUI"): drag to orbit around
the vehicle or the city, middle drag to pan, the wheel to zoom; the camera's key again
resets its view.

The keyboard is a device that reports `OperatorInput` (the positions of the
controls); the teleop node turns it into the same `ControlCommand` and
`VehicleSignalCommand` the controller and the signal decider send, so the vehicle,
the recording and the evaluation are those of any run. The run ends when the window
is closed and passes if the drive was collision-free, stayed inside the world and the command
path worked (no command timeouts, commands within the vehicle limits, controller rate and
compute budget, no gear change while moving).
For a reproducible drive without a keyboard, use a scripted operator
(`dataflows/manual_scripted.yml`, `teleop.script`; see `tests/e2e`).

## Adding a world or a world source

* **Another area of a PLATEAU city:** copy `data/worlds/kamata.yaml`, set the
  dataset's CityGML URL (from its G空間情報センター page), the mesh codes (from the
  dataset's index map, 索引図), an origin, an extent, the attribution of that
  dataset, and spawn points on carriageways (`prepare` checks them). Definitions can
  also live outside the repository: `$DORAWARE_WORLDS_PATH`.
* **Another format** (3D Tiles, OpenStreetMap, ...): a world source plugin
  (`worlds/registry.py`, entry point `doraware.world_sources`) with
  `prepare(out_dir, log) -> WorldManifest`. Write layers as GLB in the Godot / glTF
  axes (`worlds.mesh.map_to_godot`), footprints and surfaces in the map frame, and
  a non-empty attribution (the JSON files with `"frame": "map"`), and optionally a ground file (Godot frame) for terrain and
  decks, a lane graph for traffic (`traffic`, the format of `worlds/plugins/town/network.py`
  `to_json`) and street furniture (`furniture`). Nothing in the simulator changes.

## Autonomous driving in a world

**The town** (`configs/town.yaml`, scenario source `town`): the planner's `LaneMap` is the town's
lane graph (map loader `traffic`: road lanes and junction connectors with the same ids, boundaries,
successors and same-direction neighbours), the route is a list of its lanes, the traffic comes as
ground truth objects and the lights as `TrafficLights` (`sim_bridge/traffic_lights`: per lane ending
at a stop line). The lane_follow reference planner stops its front 0.5 m before a red or (when it
comfortably could when it turned yellow; decided once) yellow light, queues behind vehicles waiting at a
red or yellow light instead of passing them, yields to traffic crossing its path (its footprint against
their extrapolated motion over 7 s, unless it is clear of the crossing 2 s before they get there; a
vehicle waiting at a green light counts as moving off, so a far turn waits for the oncoming traffic,
and so does one standing in the junction (its front over its stop line, or on a lane through the
junction) when its light is red, which clears the junction, along each of its lane's movements; a
vehicle moving on a curved lane (a turn) is predicted along that lane, not straight on (and both
where its lane splits at the stop line); one moving off counts at least 4 m/s; one
approaching a red light that it can stop at with at most 3 m/s² does not count as crossing, nor one
following it; crept slowly up to its stop point for a crossing, it stays there unless it is
already in the crossing's way),
keeps a junction clear (it waits at its stop line while a vehicle standing in its way would leave it
standing inside the junction),
and passes a stopped vehicle only where no faster vehicle comes up behind in the other lane; about to
move back into its own lane, it checks that lane again (behind, beside and ahead) and moves back
later, or where the lane beside ends waits before moving back, until it is clear. Its corridor
widens on the outside of curves by the front's swing (the sharpest curve the rear axle drives while the front passes an object: not a turn already done),
it stops for a vehicle that cuts in closer than its standstill margin instead of following it, and
it measures objects past its look-ahead or the route's end where they are (not clamped to the end).

```bash
doraware run --config configs/town.yaml --scenario T1 --gui    # T1-T4: straight, near turn, far turn, local street
doraware run --config configs/town.yaml --suite fixed            # all four, headless
doraware run --config configs/town.yaml --suite random --random 50   # TR-000 ...: seeded random routes
```

**Sensors in a city model** (a digital twin of a real place): the same sensors run in the PLATEAU
worlds. A scripted drive in `kamata` (`--config configs/drive.yaml --scenario kamata --gui --set
dataflow=dataflows/manual_scripted.yml simulation.keyboard_operator=false "teleop.script=[{t: 0.0, gear:
DRIVE}, {t: 1.0, accelerator: 0.3}, {t: 12.0, accelerator: 0.0, brake: 0.4}]"` with the sensors enabled)
drove 44 m without a collision: the GNSS fixes are in the real latitude and longitude (35.5627 N,
139.7172 E at the start, 0.9 m from the true position with its 0.5 m noise), the IMU reads the
acceleration, and the camera's segmentation classes the PLATEAU roads (painted on the terrain),
sidewalks and buildings, its flow follows the drive. With `simulation.traffic.vehicles=0
simulation.traffic.pedestrians=400` people walk its sidewalks (below); vehicle traffic needs a lane graph.

**Data for learning** (E2E driving, perception, prediction): run random routes with the sensors on
(the camera needs `--gui`) and export the recordings with `doraware dataset export <run dirs> --out
<dir>` (`recording/dataset.py`): per sensor tick a camera frame (and its depth image), a LiDAR scan (`.npz`: points in the
sensor frame, labels, rings, sensor pose), the ego state and control command, the ground truth
objects in the ego frame, the route's light states and the ego's actual next 3 s (the planning
label). LiDAR noise: `simulation.sensors.lidar.range_noise` / `dropout` (seeded by the run's seed); in `simulation.environment.weather` fog or rain its beams are attenuated both ways (fog: 100 m visibility), a few scatter into near false returns (label `UNKNOWN`, 1–12 m) and rain loses grazing returns from the wet ground.

**A physically based LiDAR, offline**: `doraware dataset helios <run dirs> --out <dir> --helios-python
<python of a HELIOS++ environment>` (`recording/helios.py`; `--scanner vlp16` or `hdl64`, `--start` /
`--end`) simulates a recorded run's LiDAR with [HELIOS++](https://github.com/3dgeo-heidelberg/helios)
(install it apart: `conda create -n helios -c conda-forge helios`; GPL / LGPL, run as a separate
process): beam divergence, up to two returns, intensity, and each return taken while the sensor moves
(a rotating LiDAR's motion distortion; the ray-cast LiDAR scans at an instant). The scene is the world's
meshes (its GLB layers, converted once to OBJ under `$DORAWARE_CACHE_DIR/helios/`), its street
furniture (the collision footprints as prisms: trunks, fences, block walls, hedges, benches; the poles
at their real heights with the street lights' arms and lamps and the signal heads as boxes), its
trees' crowns (leaves scattered in an ellipsoid of the GUI's crown size: beams pass through the gaps,
some come back from inside; about 25,400 returns per revolution with them) and, per revolution
(10 Hz, each a HELIOS++ survey of its own), the recorded ground truth objects as boxes at their poses;
out: `lidar_helios/<t>.npz` (points in the sensor frame, ring, `PointLabel`, object id, intensity,
return number, time in the revolution, sensor pose). On a town run (T1, a VLP-16): about 24,750
returns per revolution, 95 % of the points on moving and standing vehicles, cyclists and pedestrians
within 5 cm of their ground truth box (the rest: the scanner's 3 cm range noise); 1 s of driving in
about 11 s on 4 workers. HELIOS++'s own moving objects (`dmotion`) were tried and not used: their
motion started about 2 s ahead of the scan, and that scene was ten times slower. Not in its scene yet:
sign boards (the ego's own body is there, a box of its size: its returns have object id -1).

All four reach their goal among 100 vehicles and 500 pedestrians without a collision, never crossing a
stop line on red (T1 waited about 50 s at red lights, T4 25 s; `tests/e2e` runs T2 and T4 and checks
the lights). The planner is slow on purpose (2.5 m/s: the kinematic MPC's domain), so the town's
traffic queues behind it or passes it on the avenue. Not yet: yielding to oncoming traffic on a far
turn by the planner itself (the traffic yields to the ego), pedestrians on crosswalks beyond the
corridor check, routing (the routes are given), learned planners.

**Parking in the town** (`configs/town_parking.yaml`, scenario source `town_parking`): the parking
pipeline (path planner, trajectory generation, MPC) reverses into a free bay of the town's lot among
parked cars (stationary actors: car models, ground truth, collisions; occupied cells of the planner's
grid, as is everything outside the lot), with the town's traffic and pedestrians around the lot.
P1 and P2 take a bay in either row, P3 a tight gap between two parked cars; all three reach the bay
(position errors 3 to 30 mm, yaw errors 0.03 to 0.21 deg; `tests/e2e` runs P3). The random suite
(`--suite random --random <n>`, `TP-000` ...) seeds a bay of either row of any aisle among 30-100 % of
the bays taken: the first 20 all reach the bay (position errors 1 to 30 mm, yaw errors 0.02 to
0.23 deg; 2026-11-12).

```bash
doraware run --config configs/town_parking.yaml --scenario P3 --gui
```

**The PLATEAU worlds** have no lane graph. Candidates for building one:

* **PLATEAU road LOD3** (`tran:TrafficArea` with function 1010 車線, lanes as
  surfaces): where a dataset has LOD3, lane polygons can be turned into centrelines
  and neighbours. Caveats: LOD3 exists only in parts of some cities, and not every
  LOD3 dataset has lanes (`kamata` / `heiwajima` have LOD2 carriageways and LOD1 roads;
  `nishishinjuku` has LOD3 road surfaces with the functions 1000 / 1020 / 2000 / 3000 only,
  i.e. carriageway, intersection, sidewalk, island, and no 1010 lane polygons), lane
  direction and connectivity at
  intersections are not encoded and must be inferred, and the surfaces are 2D except where
  the dataset measured them (`nishishinjuku`); the lane map would also need the levels
  (`surfaces.json` `level`) to keep the two levels of a crossing apart.
* **PLATEAU road LOD2** (`surfaces.json`, carriageway polygons): enough for a
  drivable-area check or a costmap, not for lanes.
* **Lanelet2 / OpenDRIVE maps** of the same area aligned to the world's origin
  (both loaders exist, `maps/`); or OpenStreetMap roads (lane counts only, ODbL).

Whatever the source, the lane map must be in the world's map frame (same origin and
projection) and must come with its own licence and attribution.
