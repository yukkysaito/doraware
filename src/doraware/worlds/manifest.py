"""World manifest: what a prepared world consists of (``<world dir>/manifest.json``).

A *world* is the static 3D environment of a scene beyond the scenario's own
obstacles (a city model). It is prepared offline by a world source plugin
(``doraware world prepare <name>``) into a directory of files that the
simulator loads; the manifest is the contract between the two:

* ``layers``: display meshes (glTF binary), in the **Godot frame** (X = map x,
  Y = up, Z = -map y; docs/architecture.md §5), metres. GUI only.
* ``collision``: JSON file of obstacle footprints in the **map frame**
  (``{"frame": "map", "polygons": [{"id", "kind", "points": [[x, y], ...], "holes": [...]}]}``,
  counter-clockwise outer rings, holes such as courtyards). The simulator turns them into static walls
  (contacts count as collisions); other components may read them too.
* ``surfaces``: JSON file of the ground surfaces in the **map frame**
  (``{"frame": "map", "polygons": [{"id", "class", "level", "points", "holes"}]}``;
  classes ``carriageway``, ``sidewalk``, ``median``, ``parking``, ``track``; levels
  ``ground``, ``bridge``, ``expressway``, ``overpass``, ``measured``, ``unplaced``;
  no ``level`` = ``ground``): where a
  vehicle may start, and the raw material for lane maps later.
  Polygons may give ``base`` / ``top`` heights (map z, metres; walls span
  them); ``barriers`` are open wall polylines ``{"id", "points", "bottom",
  "top"}`` with heights per point (the edges of bridge and elevated decks).
* ``ground``: the drivable ground for the simulator, little-endian float32
  triangles ``(n, 3 vertices, 3)`` in the **Godot frame** (terrain and deck
  tops); the vehicle follows its height. "" = level ground at z = 0.
* ``origin_*``: the geodetic origin of the map frame (local Transverse
  Mercator, ``worlds/geo.py``) and the height datum subtracted from heights
  (``origin_height``, e.g. the terrain height at the origin, T.P.).
* ``flattened``: true if the world was brought onto the ground plane: every
  object stands on z = 0. ``estimated_heights``: some heights are estimates, not
  data (the GUI says so; the notes say which). ``deck_room``: the least room
  the converter left under decks over roads; a taller vehicle is refused.
* ``traffic``: JSON of the lane graph the simulator's traffic runs on (map frame):
  lanes and junction connectors, crosswalks, conflicts, signal plans and the
  pedestrians' walkways (``worlds/plugins/town/network.py`` ``to_json``); "" = no traffic.
* ``furniture``: JSON of street furniture the GUI builds (trees, street lights,
  signal heads with their signal groups; ``worlds/plugins/town/furniture.py``); "" = none.
* ``attribution``: credit lines that must be shown with the world (README,
  GUI). ``sources``: where the data came from and under which terms.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

FORMAT = 3     # 2: footprints with all parts and holes; 3: terrain, real heights, ground, barriers


class OutdatedWorld(ValueError):
    """The world was prepared by an older doraware (manifest format): prepare it again."""
MANIFEST = "manifest.json"
LAYER_KINDS = ("buildings", "roads", "bridges", "terrain", "other")


@dataclass
class WorldLayer:
    name: str                       # e.g. "buildings_53392577"
    kind: str                       # one of LAYER_KINDS
    file: str                       # GLB, relative to the world directory
    triangles: int = 0


@dataclass
class WorldManifest:
    name: str
    title: str
    origin_lat: float
    origin_lon: float
    origin_height: float = 0.0      # [m] subtracted from source heights
    bounds: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)   # map xmin, xmax, ymin, ymax [m]
    layers: List[WorldLayer] = field(default_factory=list)
    collision: str = ""             # JSON of footprints (map frame), relative; "" = none
    surfaces: str = ""              # JSON of road / ground surfaces (map frame), relative; "" = none
    ground: str = ""                # float32 ground triangles (Godot frame), relative; "" = level ground
    flattened: bool = True
    estimated_heights: bool = False
    deck_room: float = 0.0          # [m] least room left under decks over roads (0 = no decks); vehicles must fit
    attribution: List[str] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    traffic: str = ""               # JSON of the lane graph, signals and walkways (map frame), relative; "" = none
    furniture: str = ""             # JSON of street furniture for the GUI (map frame), relative; "" = none
    format: int = FORMAT

    def validate(self, directory: Path) -> None:
        if self.format != FORMAT:
            raise OutdatedWorld(f"world {self.name!r} was prepared with manifest format {self.format}, this "
                                f"doraware needs {FORMAT}: doraware world prepare {self.name} --force")
        if not self.attribution:
            raise ValueError(f"world {self.name!r}: attribution is required")
        xmin, xmax, ymin, ymax = self.bounds
        if not (xmin < xmax and ymin < ymax):
            raise ValueError(f"world {self.name!r}: empty bounds {self.bounds}")
        for layer in self.layers:
            if layer.kind not in LAYER_KINDS:
                raise ValueError(f"world {self.name!r}: layer {layer.name!r} has unknown kind {layer.kind!r}")
            if not (directory / layer.file).is_file():
                raise ValueError(f"world {self.name!r}: missing layer file {layer.file}")
        for f in (self.collision, self.surfaces, self.ground, self.traffic, self.furniture):
            if f and not (directory / f).is_file():
                raise ValueError(f"world {self.name!r}: missing file {f}")
        if self.ground and (directory / self.ground).stat().st_size % 36:
            raise ValueError(f"world {self.name!r}: {self.ground} is not a whole number of float32 triangles")

    def save(self, directory: Path) -> Path:
        directory = Path(directory)
        self.validate(directory)
        path = directory / MANIFEST
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return path


def load_manifest(directory: Path) -> WorldManifest:
    """Read and validate ``<directory>/manifest.json``."""
    directory = Path(directory)
    path = directory / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: prepare the world first (doraware world prepare <name>)")
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("format") != FORMAT:
        raise OutdatedWorld(f"world {d.get('name')!r} was prepared with manifest format {d.get('format')}, this "
                            f"doraware needs {FORMAT}: doraware world prepare {d.get('name')} --force")
    d["layers"] = [WorldLayer(**x) for x in d.get("layers", [])]
    d["bounds"] = tuple(d.get("bounds", (0.0, 0.0, 0.0, 0.0)))
    m = WorldManifest(**d)
    m.validate(directory)
    return m
