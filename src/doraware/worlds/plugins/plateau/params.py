"""Parameters of a ``plateau`` world (its definition's ``plateau`` section, validated) and
its map frame: the projection around the origin, the height datum, the extent that
selects the objects, and the chunk grid of the meshes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from doraware.worlds.geo import LocalProjection
from doraware.worlds.plugins.plateau.elevation import ElevationParams


def mesh_code_latlon(code: str) -> Tuple[float, float, float, float]:
    """South-west and north-east corners (lat0, lon0, lat1, lon1) [deg] of a
    3rd-order mesh code (標準地域メッシュ: 40' x 1 deg, / 8 x 8, / 10 x 10)."""
    c = str(code)
    lat0 = int(c[0:2]) / 1.5 + int(c[4]) * (5.0 / 60.0) + int(c[6]) * (30.0 / 3600.0)
    lon0 = int(c[2:4]) + 100 + int(c[5]) * (7.5 / 60.0) + int(c[7]) * (45.0 / 3600.0)
    return lat0, lon0, lat0 + 30.0 / 3600.0, lon0 + 45.0 / 3600.0


@dataclass
class PlateauParams:
    citygml_url: str
    mesh_codes: List[str]
    origin: Tuple[float, float]
    extent: Optional[Tuple[float, float, float, float]]
    building_lod: int
    textures: bool
    texture_scale: float
    road_lod: int
    chunk_size: float
    attribution: List[str]
    dataset: Dict[str, Any]
    terrain: bool = True
    terrain_resolution: float = 4.0
    paint_resolution: float = 0.5
    road_smoothing: float = 12.0
    elevation: ElevationParams = field(default_factory=ElevationParams)

    @staticmethod
    def parse(p: Dict[str, Any]) -> "PlateauParams":
        known = {"citygml_url", "mesh_codes", "origin", "extent", "buildings", "roads", "chunk_size",
                 "attribution", "dataset", "terrain", "elevation"}
        unknown = set(p) - known
        if unknown:
            raise ValueError(f"plateau world: unknown parameters {sorted(unknown)}")
        for key in ("citygml_url", "mesh_codes", "origin", "attribution", "dataset"):
            if not p.get(key):
                raise ValueError(f"plateau world: {key!r} is required")
        codes = [str(c) for c in p["mesh_codes"]]
        bad = [c for c in codes if not (len(c) == 8 and c.isdigit())]
        if bad:
            raise ValueError(f"plateau world: mesh codes must be 8-digit 3rd-order mesh codes: {bad}")
        b, r, t = dict(p.get("buildings") or {}), dict(p.get("roads") or {}), dict(p.get("terrain") or {})
        terrain_keys = {"enabled", "resolution", "paint_resolution", "road_smoothing"}
        if set(t) - terrain_keys:
            raise ValueError(f"plateau world: unknown terrain parameters {sorted(set(t) - terrain_keys)}")
        ext = p.get("extent")
        out = PlateauParams(str(p["citygml_url"]), codes, (float(p["origin"]["lat"]), float(p["origin"]["lon"])),
                            None if ext is None else (float(ext["xmin"]), float(ext["xmax"]), float(ext["ymin"]),
                                                      float(ext["ymax"])),
                            int(b.get("lod", 2)), bool(b.get("textures", True)), float(b.get("texture_scale", 1.0)),
                            int(r.get("lod", 2)), float(p.get("chunk_size", 200.0)), list(p["attribution"]),
                            dict(p["dataset"]), bool(t.get("enabled", True)), float(t.get("resolution", 4.0)),
                            float(t.get("paint_resolution", 0.5)), float(t.get("road_smoothing", 12.0)),
                            ElevationParams.parse(p.get("elevation")))
        if not (0.5 <= out.terrain_resolution <= 20.0):
            raise ValueError("plateau world: terrain.resolution must be in [0.5, 20] m")
        if not (0.05 <= out.paint_resolution <= 2.0):
            raise ValueError("plateau world: terrain.paint_resolution must be in [0.05, 2] m")
        if not (out.road_smoothing == 0.0 or 1.0 <= out.road_smoothing <= 50.0):
            raise ValueError("plateau world: terrain.road_smoothing must be 0 (off) or in [1, 50] m")
        return out


@dataclass
class MapFrame:
    """The world's map frame: ``proj`` around the origin, the height ``datum`` (T.P. of the
    terrain at the origin, set once the terrain is read), the ``extent`` whose objects are
    kept (by their centre; None: all) and the ``chunk_size`` grid of the meshes."""
    proj: LocalProjection
    extent: Optional[Tuple[float, float, float, float]]
    chunk_size: float
    datum: float = 0.0

    def project(self, ring: np.ndarray) -> np.ndarray:
        """(lat, lon, T.P. height) vertices -> map (x, y, z above the datum)."""
        x, y = self.proj.to_map(ring[:, 0], ring[:, 1])
        return np.stack([x, y, ring[:, 2] - self.datum], axis=1)

    def inside(self, xy: np.ndarray) -> bool:
        """Whether an object (its map vertices) is kept: its centre lies in the extent."""
        if self.extent is None:
            return True
        cx, cy = xy.mean(axis=0)
        xmin, xmax, ymin, ymax = self.extent
        return xmin <= cx <= xmax and ymin <= cy <= ymax

    def chunk(self, xy: np.ndarray) -> Tuple[int, int]:
        """Chunk (index pair) of an object: the cell of its vertices' mean."""
        c = xy[:, :2].mean(axis=0) / self.chunk_size
        return int(np.floor(c[0])), int(np.floor(c[1]))
