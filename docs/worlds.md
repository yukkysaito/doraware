# Worlds: city models in the simulator

A **world** is the static 3D environment of a scene beyond the scenario's own
obstacles: a city model with buildings and roads. You can drive a world with the
keyboard (`doraware drive`), and any scenario can be set in one through
`SimulationScene.world`.

```bash
doraware world list                 # defined worlds and whether they are prepared
doraware world prepare kamata       # download (cached) + convert, ~30 s
doraware drive kamata               # drive it (GUI, keyboard)
doraware world info kamata          # layers, notes, attribution
```

Built-in worlds, from the PLATEAU 3D city models of Ota City and Shinjuku City, Tokyo (FY2023):

| World | Area | Mesh codes | Spawn points |
|---|---|---|---|
| `kamata` | JR Kamata station, 1.3 km x 1.0 km | 53392576, 53392577 (buildings LOD2 with textures) | `east_exit`, `west_exit` |
| `heiwajima` | Tokyo Ryutsu Center (TRC), Heiwajima, 1.2 km x 1.0 km | 53392599, 53393509, 53392690, 53393600 (the data has LOD1 buildings only here) | `trc_north` |
| `nishishinjuku` | Nishi-Shinjuku, around the Tokyo Metropolitan Government Building, 1.4 km x 0.8 km (PLATEAU Shinjuku City FY2023) | 53394525, 53394526 (densely textured LOD2 buildings, LOD3 roads) | `tocho_west` |

How realistic a world looks depends first on its data: `heiwajima` has only LOD1 buildings
(boxes, shown with generated windows), `kamata` has photo-textured LOD2 for about a third of its
buildings, and `nishishinjuku` has photo-textured LOD2 almost everywhere plus LOD3 road surfaces
(carriageway, sidewalks, islands; no lane markings in the data).

## Data and licences (read before using a world)

* **The data is not part of doraware.** The repository holds only *references*:
  the dataset URL, mesh codes, an origin and spawn points (`data/worlds/*.yaml`).
  `doraware world prepare` downloads the data and converts it on your machine into
  the cache (`$DORAWARE_CACHE_DIR`, default `~/.cache/doraware`: `downloads/` and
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
    A converted world *is* modified (flattened, triangulated, re-packed textures), so
    the attribution of the built-in worlds says so;
  * not present modified data as if MLIT had made it;
  * note that some content can be restricted by other laws; the site policy names
    the Survey Act (測量法) for public survey results
    ([handbooks](https://www.mlit.go.jp/plateau/libraries/handbooks/)). Check this
    for your use, in particular before redistributing derived data.
* Every world carries its **attribution** in its definition and manifest. The GUI
  shows it whenever the world is loaded (top centre), `doraware world prepare` and
  `info` print it, and each run's `scenario.json` records it. Keep it with anything
  you publish from a world (screenshots, videos, recordings).
* doraware's converter is its own code (Apache-2.0) and uses only numpy, shapely
  and Pillow (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)). The PLATEAU
  SDK library (libplateau, MIT) and its Godot binding
  ([godot-plateau](https://github.com/shiena/godot-plateau), MIT) were evaluated as
  references but are not used: they need a native build, libplateau links libcitygml
  (LGPL-2.1), and its FBX export needs the proprietary FBX SDK. A pure-Python
  converter keeps doraware free of native extensions and of LGPL code.

## How a PLATEAU world is made

`worlds/plugins/plateau/source.py`, parameters in `data/worlds/kamata.yaml`:

1. **Fetch.** PLATEAU publishes a city as one ZIP (Ota City: 527 MB). Only the
   needed members are downloaded with HTTP range requests (`fetch.py`): for each
   3rd-order mesh code (標準地域メッシュ 3次, about 1.1 km x 0.9 km) the building
   (`udx/bldg`) and road (`udx/tran`) files and the textures (about 29 MB for
   `kamata`, extracted to about 200 MB of CityGML in the cache; the converted world
   is about 45 MB). Members are CRC-checked and cached, so a rebuild works offline.
   `citygml_url` may also be a local ZIP.
2. **Read** (`citygml.py`, streaming): buildings with LOD2 thematic surfaces
   (wall, roof, ground, ...) and their `rgbTexture` coordinates, else LOD1 solids;
   roads with LOD2/3 traffic areas by `function` (carriageway, sidewalk, median,
   parking, track), else LOD1 surfaces. The CRS must be EPSG:6697 (JGD2011
   latitude, longitude + height); other CRSs are refused.
3. **Project** (`worlds/geo.py`): a Transverse Mercator projection of GRS80 with
   its origin at the world's `origin` and scale 1 there (the Japanese plane
   rectangular system with the origin moved), accurate to well below a millimetre;
   distances are true to 1e-4 within the few kilometres of a world. x east, y north.
4. **Flatten.** The simulator's vehicle dynamics are planar (architecture §8), so
   the world is brought onto the ground plane: each building is lowered by its own
   lowest point (its height above its base is kept), road surfaces are put on z = 0
   (they are 2D in PLATEAU anyway). Terrain relief and bridges are not converted: on
   a flat world an elevated deck would hang over the roads it should carry. Ota City
   is flat (a few metres of relief), so the error is small, but slopes, embankments
   and overpasses are not represented.
   Structures without walls (building class 3003 / 3004 普通・堅ろう無壁舎: canopies,
   arcades, carports) are shown by their roofs only and are not walls, so the road
   under them stays drivable (239 of them in `kamata`).
5. **Mesh** (`worlds/mesh.py`, `atlas.py`, `gltf.py`): constrained Delaunay
   triangulation in each polygon's plane (no new vertices, holes kept), facade
   textures packed into 4096 px atlases with padded edges, one GLB per layer and
   tile, split into chunks (`chunk_size`) for culling.
6. **Write** `manifest.json` (worlds/manifest.py, format 2; a world prepared by an
   older doraware is not loaded and is prepared again), `collision.json` (building
   footprints: the union of the bottom faces of all LOD1 solids of a building, all
   its parts, with courtyards as holes, or of its LOD2 ground surfaces without LOD1;
   buildings without either are counted in the notes; map frame) and `surfaces.json` (road surfaces by
   class, map frame), then check that every spawn point's vehicle footprint is on a
   drivable surface (carriageway or parking) and at least 0.5 m from a building wall
   (`worlds/check.py`). A world that fails the check is not marked as prepared, and the
   check runs again, with the run's vehicle, whenever a drive starts.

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
(mesh vertices within 5 cm of every wall corner).

## In the simulator

* `SimulationScene.world` names the world. The Godot backend resolves it
  (`require_world`: a clear error if it was not prepared) and sends the layers,
  footprints and attribution with the reset request.
* **Physics** (`simulator/godot/scripts/sim/world_walls.gd`): every footprint edge
  is a 3 m static wall in one concave shape. Contacts count as collisions
  (`collision_objects: building`). Nothing else of the world is physical: the
  ground is the flat plane.
* **Display** (`scripts/gui/world_view.gd`, GUI only): the GLB layers are loaded at
  runtime (Godot's glTF importer), facade textures get mipmaps and anisotropic
  filtering. Walls without a photo get generated storeys and windows
  (`scripts/gui/facade.gdshader`), road surfaces a fine grain, and sidewalks and
  islands are raised with kerbs (15 / 18 cm, display only: the physics stays planar).
  City worlds use filmic (AgX) tone mapping, screen-space ambient occlusion and
  indirect light, a brighter sun, 260 m shadows and distance haze; parking and road
  scenes keep linear tone mapping so the overlay colours match the legend. Headless
  runs never load the meshes.

## Driving a world

`doraware drive <world> [--spawn <name>]` runs `configs/drive.yaml`:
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
  a non-empty attribution. Nothing in the simulator changes.

## Towards autonomous driving in a world (not implemented)

The planners need a `LaneMap` and a route. Candidates for building one in a world:

* **PLATEAU road LOD3** (`tran:TrafficArea` with function 1010 車線, lanes as
  surfaces): where a dataset has LOD3, lane polygons can be turned into centrelines
  and neighbours. Caveats: LOD3 exists only in parts of some cities, and not every
  LOD3 dataset has lanes (`kamata` / `heiwajima` have LOD2 carriageways and LOD1 roads;
  `nishishinjuku` has LOD3 road surfaces with the functions 1000 / 1020 / 2000 / 3000 only,
  i.e. carriageway, intersection, sidewalk, island, and no 1010 lane polygons), lane
  direction and connectivity at
  intersections are not encoded and must be inferred, and the surfaces are 2D.
* **PLATEAU road LOD2** (`surfaces.json`, carriageway polygons): enough for a
  drivable-area check or a costmap, not for lanes.
* **Lanelet2 / OpenDRIVE maps** of the same area aligned to the world's origin
  (both loaders exist, `maps/`); or OpenStreetMap roads (lane counts only, ODbL).

Whatever the source, the lane map must be in the world's map frame (same origin and
projection) and must come with its own licence and attribution.
