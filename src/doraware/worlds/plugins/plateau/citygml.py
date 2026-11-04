"""Reader for PLATEAU CityGML 2.0 files (buildings, roads, bridges).

Streams a file (``iterparse``, one city object at a time) and returns plain
data: polygons in geodetic coordinates (EPSG:6697 = JGD2011 latitude,
longitude [deg] + height [m, T.P.]; the axis order of PLATEAU files is
latitude, longitude, height) grouped by city object and LOD, and the texture
coordinates of the selected appearance theme. No geometry processing here
(``mesh.py``).

Handled, per the PLATEAU product specification (3D都市モデル標準製品仕様書):

* ``bldg:Building`` (and its ``BuildingPart`` s): LOD2/3 thematic surfaces
  (``bldg:boundedBy`` Wall / Roof / Ground / OuterCeiling / OuterFloor /
  Closure surfaces), LOD1 ``lod1Solid``;
* ``tran:Road`` (and other transportation objects): LOD2/3 ``TrafficArea`` /
  ``AuxiliaryTrafficArea`` with their ``function`` code, LOD1
  ``lod1MultiSurface``;
* ``brid:Bridge``: LOD2 thematic surfaces, LOD1 ``lod1Solid``;
* ``app:ParameterizedTexture`` targets with ``TexCoordList`` (per ring).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

NS = {
    "gml": "http://www.opengis.net/gml",
    "core": "http://www.opengis.net/citygml/2.0",
    "bldg": "http://www.opengis.net/citygml/building/2.0",
    "tran": "http://www.opengis.net/citygml/transportation/2.0",
    "brid": "http://www.opengis.net/citygml/bridge/2.0",
    "app": "http://www.opengis.net/citygml/appearance/2.0",
    "dem": "http://www.opengis.net/citygml/relief/2.0",
    "uro": "https://www.geospatial.jp/iur/uro/3.1",
}
GML_ID = f"{{{NS['gml']}}}id"
CRS_EPSG = "6697"           # the only CRS of PLATEAU CityGML (checked per file)

_SURFACES = {"WallSurface": "wall", "RoofSurface": "roof", "GroundSurface": "ground",
             "OuterCeilingSurface": "ceiling", "OuterFloorSurface": "floor", "ClosureSurface": "closure"}
_OBJECTS = {"Building": "building", "Road": "road", "Track": "road", "Square": "road", "Railway": "railway",
            "Bridge": "bridge"}


def _q(prefix: str, tag: str) -> str:
    return f"{{{NS[prefix]}}}{tag}"


@dataclass
class Polygon:
    rings: List[np.ndarray]           # exterior first, then holes; (n, 3) lat, lon, h, closing point removed
    ring_ids: List[str]
    kind: str                         # wall / roof / ground / ... / lod1 / traffic / auxiliary
    function: str = ""                # transportation function code (codelists/*_function.xml)


@dataclass
class CityObject:
    gml_id: str
    type: str                         # building / road / railway / bridge
    name: str = ""
    usage: str = ""                   # bldg:usage / tran:usage code (tran: function if no usage; legacy)
    function: str = ""                # bldg:function / tran:function code (roads: codelists/Road_function.xml)
    cls: str = ""                     # bldg:class / tran:class code (codelists/*_class.xml)
    section: str = ""                 # roads: uro:sectionType (1 normal, 2 viaduct, 3 bridge, 4 intersection,
                                      # 5 underpass, 6 tunnel; codelists/RoadStructureAttribute_sectionType.xml)
    lods: Dict[int, List[Polygon]] = field(default_factory=dict)

    def best_lod(self, max_lod: int) -> Optional[int]:
        have = [lod for lod, polys in self.lods.items() if polys and lod <= max_lod]
        return max(have) if have else None


@dataclass
class TextureCoords:
    image: str                        # path relative to the GML file
    uv: np.ndarray                    # (n, 2) per ring vertex, closing point removed (CityGML: v up)


def _ring(el: ET.Element) -> Tuple[np.ndarray, str]:
    pos = el.find(_q("gml", "posList"))
    if pos is None or not (pos.text or "").strip():
        raise ValueError(f"LinearRing {el.get(GML_ID)}: no gml:posList (only posList rings are supported)")
    v = np.array(pos.text.split(), dtype=float)
    if len(v) % 3:
        raise ValueError(f"LinearRing {el.get(GML_ID)}: posList is not 3D")
    v = v.reshape(-1, 3)
    if len(v) > 1 and np.array_equal(v[0], v[-1]):
        v = v[:-1]
    return v, el.get(GML_ID, "")


def _polygons(el: ET.Element, kind: str, function: str = "") -> List[Polygon]:
    out = []
    for poly in el.iter(_q("gml", "Polygon")):
        rings, ids = [], []
        for part in ("exterior", "interior"):
            for holder in poly.findall(_q("gml", part)):
                lr = holder.find(_q("gml", "LinearRing"))
                if lr is not None:
                    r, rid = _ring(lr)
                    rings.append(r)
                    ids.append(rid)
        if rings and len(rings[0]) >= 3:
            out.append(Polygon(rings, ids, kind, function))
    return out


def _text(el: ET.Element, path: str) -> str:
    found = el.find(path, NS)
    return (found.text or "").strip() if found is not None else ""


def _city_object(el: ET.Element) -> Optional[CityObject]:
    local = el.tag.split("}")[-1]
    if local not in _OBJECTS:
        return None
    prefix = {"Building": "bldg", "Bridge": "brid"}.get(local, "tran")
    obj = CityObject(el.get(GML_ID, ""), _OBJECTS[local], name=_text(el, "gml:name"),
                     usage=_text(el, f"{prefix}:usage") or _text(el, f"{prefix}:function"),
                     function=_text(el, f"{prefix}:function"), cls=_text(el, f"{prefix}:class"),
                     section=next((x.text.strip() for x in el.iter(_q("uro", "sectionType")) if x.text), ""))
    lods: Dict[int, List[Polygon]] = {}
    if prefix in ("bldg", "brid"):
        for lod in (2, 3):
            tag = _q(prefix, f"lod{lod}MultiSurface")
            for b in el.iter(_q(prefix, "boundedBy")):
                for surf in b:
                    kind = _SURFACES.get(surf.tag.split("}")[-1])
                    if kind is None:
                        continue
                    for ms in surf.iter(tag):
                        lods.setdefault(lod, []).extend(_polygons(ms, kind))
        for solid in el.iter(_q(prefix, "lod1Solid")):
            lods.setdefault(1, []).extend(_polygons(solid, "lod1"))
    else:
        for lod in (2, 3):
            tag = _q("tran", f"lod{lod}MultiSurface")
            for area_tag, kind in (("TrafficArea", "traffic"), ("AuxiliaryTrafficArea", "auxiliary")):
                for area in el.iter(_q("tran", area_tag)):
                    fn = _text(area, "tran:function")
                    for ms in area.iter(tag):
                        lods.setdefault(lod, []).extend(_polygons(ms, kind, fn))
        for ms in el.findall(_q("tran", "lod1MultiSurface")):
            lods.setdefault(1, []).extend(_polygons(ms, "lod1", obj.usage))
    obj.lods = lods
    return obj


def _appearance(el: ET.Element, theme: str, textures: Dict[str, TextureCoords]) -> None:
    for app in el.iter(_q("app", "Appearance")):
        if _text(app, "app:theme") != theme:
            continue
        for tex in app.iter(_q("app", "ParameterizedTexture")):
            image = _text(tex, "app:imageURI")
            for coords in tex.iter(_q("app", "textureCoordinates")):
                uv = np.array((coords.text or "").split(), dtype=float).reshape(-1, 2)
                if len(uv) > 1 and np.array_equal(uv[0], uv[-1]):
                    uv = uv[:-1]
                textures[coords.get("ring", "").lstrip("#")] = TextureCoords(image, uv)


def read_citygml(path: Path, theme: str = "rgbTexture") -> Tuple[List[CityObject], Dict[str, TextureCoords]]:
    """All supported city objects of ``path`` and the texture coordinates of
    ``theme`` (keyed by LinearRing gml:id)."""
    objects: List[CityObject] = []
    textures: Dict[str, TextureCoords] = {}
    member, appearance = _q("core", "cityObjectMember"), _q("app", "appearanceMember")
    crs_checked = False
    for event, el in ET.iterparse(str(path), events=("start", "end")):
        if event == "start":
            if not crs_checked and el.tag == _q("gml", "Envelope"):
                srs = el.get("srsName", "")
                if not srs.endswith("/" + CRS_EPSG) and not srs.endswith(":" + CRS_EPSG):
                    raise ValueError(f"{path}: CRS {srs!r} is not EPSG:{CRS_EPSG} (JGD2011 geographic)")
                crs_checked = True
            continue
        if el.tag == member:
            for child in el:
                obj = _city_object(child)
                if obj is not None and obj.lods:
                    objects.append(obj)
            el.clear()
        elif el.tag == appearance:
            _appearance(el, theme, textures)
            el.clear()
    if not crs_checked:
        raise ValueError(f"{path}: no gml:Envelope with a CRS")
    return objects, textures


def iter_files(directory: Path, pattern: str) -> Iterator[Path]:
    yield from sorted(Path(directory).glob(pattern))
