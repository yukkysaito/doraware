"""A tiny, hand-written PLATEAU-style CityGML archive for tests (no PLATEAU data).

One 3rd-order mesh tile with a 10 m x 8 m building (LOD1 solid; LOD2 walls,
roof and ground, one wall textured), a building of two parts (LOD1 per
BuildingPart), a canopy over the road (a structure
without walls, building class 3003, LOD1 only) and a road along them (LOD1
surface; LOD2 carriageway and sidewalk traffic areas), around ORIGIN.
East of the road a bridge (sectionType 3) spans a canal to a road beyond;
north an urban expressway (function 5, no heights in the data, like PLATEAU's
LOD1/2 roads) crosses over a side road. The terrain (DEM, a TIN like
PLATEAU's) rises 2 cm per metre eastwards, with the canal at x = 50.
"""
from __future__ import annotations

import io
import math
import zipfile
from pathlib import Path
from typing import List, Tuple

from PIL import Image

ORIGIN = (35.0005, 139.0005)            # inside mesh 52394000
MESH = "52394000"
_M_LAT = 110946.0                       # metres per degree of latitude at 35 deg (approx.)
_M_LON = 111319.49 * math.cos(math.radians(35.0005))

BUILDING = [(5.0, 5.0), (15.0, 5.0), (15.0, 13.0), (5.0, 13.0)]   # map x, y [m], CCW from above
HEIGHT = 9.0
BASE = 2.7                              # [m] T.P. height of the building's base: the terrain there
PARTS = [[(20.0, 8.0), (24.0, 8.0), (24.0, 12.0), (20.0, 12.0)],     # a building of two parts
         [(24.0, 8.0), (28.0, 8.0), (28.0, 12.0), (24.0, 12.0)]]
CANOPY = [(25.0, -3.0), (30.0, -3.0), (30.0, 3.0), (25.0, 3.0)]   # over the road, 4 m high
CANOPY_Z = (3.0, 7.0)                   # [m] T.P. bottom and roof of the canopy
ROAD = [(-20.0, -4.0), (40.0, -4.0), (40.0, 4.0), (-20.0, 4.0)]
SIDEWALK = [(-20.0, 4.0), (40.0, 4.0), (40.0, 6.0), (-20.0, 6.0)]
BRIDGE = [(40.0, -4.0), (60.0, -4.0), (60.0, 4.0), (40.0, 4.0)]     # over the canal at x = 50
BEYOND = [(60.0, -4.0), (80.0, -4.0), (80.0, 4.0), (60.0, 4.0)]     # the road beyond the bridge
EXPRESSWAY = [(-40.0, 30.0), (60.0, 30.0), (60.0, 40.0), (-40.0, 40.0)]
SIDE_ROAD = [(0.0, 6.0), (8.0, 6.0), (8.0, 60.0), (0.0, 60.0)]      # passes under the expressway
EXTENT = (-60.0, 90.0, -60.0, 70.0)


def terrain(x: float, y: float) -> float:
    """T.P. height of the test terrain: 2.5 m at the origin, +2 cm/m east, a 6 m deep canal at x = 50."""
    return 2.5 + 0.02 * x - 6.0 * math.exp(-((x - 50.0) / 4.0) ** 2)


def _ll(x: float, y: float) -> Tuple[float, float]:
    return ORIGIN[0] + y / _M_LAT, ORIGIN[1] + x / _M_LON


def _pos(pts: List[Tuple[float, float, float]]) -> str:
    out = []
    for x, y, z in pts + [pts[0]]:
        lat, lon = _ll(x, y)
        out.append(f"{lat:.10f} {lon:.10f} {z:.3f}")
    return " ".join(out)


def _poly(pid: str, pts) -> str:
    return (f'<gml:Polygon gml:id="{pid}"><gml:exterior><gml:LinearRing gml:id="{pid}_r">'
            f"<gml:posList>{_pos(pts)}</gml:posList></gml:LinearRing></gml:exterior></gml:Polygon>")


def _member(poly: str) -> str:
    return f"<gml:surfaceMember>{poly}</gml:surfaceMember>"


def _header(envelope: bool = True) -> str:
    ns = ('xmlns:core="http://www.opengis.net/citygml/2.0" xmlns:gml="http://www.opengis.net/gml" '
          'xmlns:bldg="http://www.opengis.net/citygml/building/2.0" '
          'xmlns:tran="http://www.opengis.net/citygml/transportation/2.0" '
          'xmlns:app="http://www.opengis.net/citygml/appearance/2.0" '
          'xmlns:dem="http://www.opengis.net/citygml/relief/2.0" xmlns:uro="https://www.geospatial.jp/iur/uro/3.1"')
    env = ('<gml:boundedBy><gml:Envelope srsName="http://www.opengis.net/def/crs/EPSG/0/6697" srsDimension="3">'
           '<gml:lowerCorner>35 139 0</gml:lowerCorner><gml:upperCorner>35.01 139.01 0</gml:upperCorner>'
           '</gml:Envelope></gml:boundedBy>') if envelope else ""
    return f'<?xml version="1.0" encoding="UTF-8"?><core:CityModel {ns}>{env}'


def building_gml() -> str:
    b = [(x, y, BASE) for x, y in BUILDING]
    t = [(x, y, BASE + HEIGHT) for x, y in BUILDING]
    walls = [[b[i], b[(i + 1) % 4], t[(i + 1) % 4], t[i]] for i in range(4)]
    lod1 = [b[::-1], t] + walls
    solid = "".join(_member(_poly(f"s{i}", p)) for i, p in enumerate(lod1))
    lod2 = "".join(f'<bldg:boundedBy><bldg:WallSurface><bldg:lod2MultiSurface><gml:MultiSurface>'
                   f'{_member(_poly(f"w{i}", w))}</gml:MultiSurface></bldg:lod2MultiSurface></bldg:WallSurface>'
                   f'</bldg:boundedBy>' for i, w in enumerate(walls))
    lod2 += (f'<bldg:boundedBy><bldg:RoofSurface><bldg:lod2MultiSurface><gml:MultiSurface>{_member(_poly("roof", t))}'
             f'</gml:MultiSurface></bldg:lod2MultiSurface></bldg:RoofSurface></bldg:boundedBy>')
    lod2 += (f'<bldg:boundedBy><bldg:GroundSurface><bldg:lod2MultiSurface><gml:MultiSurface>'
             f'{_member(_poly("ground", b[::-1]))}</gml:MultiSurface></bldg:lod2MultiSurface></bldg:GroundSurface>'
             f'</bldg:boundedBy>')
    app = ('<app:appearanceMember><app:Appearance><app:theme>rgbTexture</app:theme><app:surfaceDataMember>'
           f'<app:ParameterizedTexture><app:imageURI>{MESH}_bldg_6697_appearance/wall.jpg</app:imageURI>'
           '<app:target uri="#w0"><app:TexCoordList><app:textureCoordinates ring="#w0_r">'
           '0 0 1 0 1 1 0 1 0 0</app:textureCoordinates></app:TexCoordList></app:target>'
           '</app:ParameterizedTexture></app:surfaceDataMember></app:Appearance></app:appearanceMember>')
    cb = [(x, y, CANOPY_Z[0]) for x, y in CANOPY]
    ct = [(x, y, CANOPY_Z[1]) for x, y in CANOPY]
    canopy = "".join(_member(_poly(f"c{i}", p)) for i, p in enumerate(
        [cb[::-1], ct] + [[cb[i], cb[(i + 1) % 4], ct[(i + 1) % 4], ct[i]] for i in range(4)]))
    parts = ""
    for k, part in enumerate(PARTS):
        pb = [(x, y, BASE) for x, y in part]
        pt = [(x, y, BASE + 6.0) for x, y in part]
        faces = [pb[::-1], pt] + [[pb[i], pb[(i + 1) % 4], pt[(i + 1) % 4], pt[i]] for i in range(4)]
        parts += (f'<bldg:consistsOfBuildingPart><bldg:BuildingPart gml:id="part{k}"><bldg:lod1Solid><gml:Solid>'
                  '<gml:exterior><gml:CompositeSurface>'
                  + "".join(_member(_poly(f"p{k}_{i}", f)) for i, f in enumerate(faces))
                  + '</gml:CompositeSurface></gml:exterior></gml:Solid></bldg:lod1Solid></bldg:BuildingPart>'
                  '</bldg:consistsOfBuildingPart>')
    return (_header() + app + '<core:cityObjectMember><bldg:Building gml:id="bldg_test">'
            '<gml:name>test building</gml:name><bldg:class>3001</bldg:class><bldg:usage>411</bldg:usage>'
            f'<bldg:lod1Solid><gml:Solid><gml:exterior><gml:CompositeSurface>{solid}</gml:CompositeSurface>'
            f'</gml:exterior></gml:Solid></bldg:lod1Solid>{lod2}</bldg:Building></core:cityObjectMember>'
            f'<core:cityObjectMember><bldg:Building gml:id="bldg_parts">{parts}</bldg:Building></core:cityObjectMember>'
            '<core:cityObjectMember><bldg:Building gml:id="bldg_canopy"><bldg:class>3003</bldg:class>'
            f'<bldg:lod1Solid><gml:Solid><gml:exterior><gml:CompositeSurface>{canopy}</gml:CompositeSurface>'
            '</gml:exterior></gml:Solid></bldg:lod1Solid></bldg:Building></core:cityObjectMember>'
            '</core:CityModel>')


def road_gml() -> str:
    flat = lambda pts: [(x, y, 0.0) for x, y in pts]  # noqa: E731
    lod1 = lambda pid, pts: (  # noqa: E731
        f'<tran:lod1MultiSurface><gml:MultiSurface>{_member(_poly(pid, flat(pts)))}'
        f'</gml:MultiSurface></tran:lod1MultiSurface>')
    area = lambda fn, pid, pts: (  # noqa: E731
        f'<tran:trafficArea><tran:TrafficArea><tran:function>{fn}</tran:function><tran:lod2MultiSurface>'
        f'<gml:MultiSurface>{_member(_poly(pid, flat(pts)))}</gml:MultiSurface></tran:lod2MultiSurface>'
        f'</tran:TrafficArea></tran:trafficArea>')

    def road(gid: str, function: str, section: str, body: str) -> str:
        return (f'<core:cityObjectMember><tran:Road gml:id="{gid}"><tran:function>{function}</tran:function>'
                f'<tran:usage>9</tran:usage>{body}<uro:roadStructureAttribute><uro:RoadStructureAttribute>'
                f'<uro:sectionType>{section}</uro:sectionType></uro:RoadStructureAttribute>'
                '</uro:roadStructureAttribute></tran:Road></core:cityObjectMember>')

    return (_header()
            + road("tran_test", "1", "1", lod1("r1", ROAD) + area("1000", "c1", ROAD) + area("2000", "s1", SIDEWALK))
            + road("tran_bridge", "3", "3", lod1("r2", BRIDGE))
            + road("tran_beyond", "3", "1", lod1("r3", BEYOND))
            + road("tran_expressway", "5", "1", lod1("r4", EXPRESSWAY))
            + road("tran_side", "9020", "1", lod1("r5", SIDE_ROAD))
            + '</core:CityModel>')


def dem_gml() -> str:
    """The terrain as a TIN relief of mesh MESH (a 10 m grid, two triangles per cell)."""
    xs, ys = range(-100, 141, 10), range(-100, 121, 10)
    tris = []
    for x in xs[:-1]:
        for y in ys[:-1]:
            a, b, c, d = (x, y), (x + 10, y), (x + 10, y + 10), (x, y + 10)
            tris += [[a, b, c], [a, c, d]]
    patches = "".join(f"<gml:Triangle><gml:exterior><gml:LinearRing><gml:posList>"
                      f"{_pos([(px, py, terrain(px, py)) for px, py in t])}</gml:posList></gml:LinearRing>"
                      f"</gml:exterior></gml:Triangle>" for t in tris)
    return (_header() + '<core:cityObjectMember><dem:ReliefFeature gml:id="dem_test"><dem:lod>1</dem:lod>'
            f'<dem:reliefComponent><dem:TINRelief gml:id="tin_test"><gml:name>{MESH}</gml:name><dem:lod>1</dem:lod>'
            f'<dem:tin><gml:TriangulatedSurface><gml:trianglePatches>{patches}</gml:trianglePatches>'
            '</gml:TriangulatedSurface></dem:tin></dem:TINRelief></dem:reliefComponent></dem:ReliefFeature>'
            '</core:cityObjectMember></core:CityModel>')


def make_archive(directory: Path) -> Path:
    """The archive, laid out like PLATEAU's (udx/bldg, udx/tran, textures)."""
    path = Path(directory) / "13999_test_citygml.zip"
    img = io.BytesIO()
    Image.new("RGB", (16, 16), (200, 60, 40)).save(img, format="JPEG")
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(f"udx/bldg/{MESH}_bldg_6697_op.gml", building_gml())
        z.writestr(f"udx/bldg/{MESH}_bldg_6697_appearance/wall.jpg", img.getvalue())
        z.writestr(f"udx/tran/{MESH}_tran_6697_op.gml", road_gml())
        z.writestr(f"udx/dem/{MESH[:6]}_dem_6697_op.gml", dem_gml())
    return path


def definition(archive: Path, name: str = "testworld") -> dict:
    return {"name": name, "title": "test world", "source": "plateau",
            "plateau": {"dataset": {"title": "hand-written test data"}, "citygml_url": str(archive),
                        "mesh_codes": [MESH], "origin": {"lat": ORIGIN[0], "lon": ORIGIN[1]},
                        "extent": dict(zip(("xmin", "xmax", "ymin", "ymax"), EXTENT)),
                        "attribution": ["test data, no attribution needed"]},
            "spawn_points": [{"name": "road", "x": 0.0, "y": 0.0, "yaw": 0.0}]}
