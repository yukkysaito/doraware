"""The ``town`` world source: a generated city's network, land use, markings,
buildings, furniture and prepared files (no simulator)."""
import json
import math

import numpy as np
import pytest
import shapely
import shapely.affinity
import yaml
from shapely.ops import unary_union

from doraware.core.config import REPO_ROOT, load_config
from doraware.evaluation.scenarios.city import CityScenarios
from doraware.worlds.cli import prepare
from doraware.worlds.plugins.town.buildings import plan_buildings
from doraware.worlds.plugins.town.furniture import plan_furniture
from doraware.worlds.plugins.town.layout import build_layout
from doraware.worlds.plugins.town.markings import markings
from doraware.worlds.plugins.town.network import RANK, build_network, to_json
from doraware.worlds.plugins.town.params import TownParams
from doraware.worlds.registry import require_world

SMALL = {"grid_x": [-90, 0, 90], "grid_y": [-90, 0, 90], "arterial_x": [1], "arterial_y": [],
         "attribution": ["test town"]}


@pytest.fixture(scope="module")
def town():
    p = TownParams.parse(SMALL)
    net = build_network(p)
    return p, net, build_layout(net)


def test_params_are_validated():
    with pytest.raises(ValueError, match="unknown parameters"):
        TownParams.parse({"attribution": ["x"], "lanes": 3})
    with pytest.raises(ValueError, match="attribution"):
        TownParams.parse({})
    with pytest.raises(ValueError, match="drive_side"):
        TownParams.parse({"attribution": ["x"], "drive_side": "middle"})
    with pytest.raises(ValueError, match="60 m apart"):
        TownParams.parse({"attribution": ["x"], "grid_x": [0, 30]})
    with pytest.raises(ValueError, match="corner_radius"):
        TownParams.parse({"attribution": ["x"], "corner_radius": 5.0})


def test_the_lane_graph_is_closed_and_continuous(town):
    _, net, _ = town
    for ln in net.lanes:
        assert ln.successors, f"lane {ln.id} is a dead end"
        for s in ln.successors:
            assert np.allclose(ln.points[-1], net.lanes[s].points[0], atol=1e-6)
            assert ln.id in net.lanes[s].predecessors
        if ln.kind == "connector":
            assert len(ln.predecessors) == 1 and len(ln.successors) == 1
            assert all(net.lanes[q].kind == "road" for q in ln.predecessors + ln.successors)


def test_the_corners_are_curves_followed_by_arcs_and_paved_and_marked(town):
    """The grid's two-arm corners are curves: their connectors are arcs about the corner's
    centre at the lane's offset (both directions), on the carriageway, with the centre and
    edge lines marked along them; square corners with corner_radius 0."""
    p, net, layout = town
    corners = [jn for jn in net.junctions if len(jn.arms) == 2]
    assert len(corners) == 4 and all(jn.corner is not None and jn.radius == p.corner_radius for jn in corners)
    paint = markings(net)["white"]
    for jn in corners:
        c = np.array(jn.corner)
        conns = [ln for ln in net.lanes if ln.kind == "connector" and ln.junction == jn.id]
        assert len(conns) == 2
        radii = sorted(float(np.mean(np.linalg.norm(ln.points - c, axis=1))) for ln in conns)
        for ln in conns:
            d = np.linalg.norm(ln.points - c, axis=1)
            assert d.max() - d.min() < 0.05                     # a circular arc, no straight pieces
        offset = net.roads[next(iter(jn.arms.values()))].cls.centre / 2 + \
            net.roads[next(iter(jn.arms.values()))].cls.lane_width / 2
        assert np.allclose(radii, [jn.radius - offset, jn.radius + offset], atol=0.05)
        mid = jn.corner_arc(jn.radius)[len(jn.corner_arc(jn.radius)) // 2]
        assert layout.carriageway.contains(shapely.Point(mid))
        hw = net.roads[next(iter(jn.arms.values()))].half_width
        edge = jn.corner_arc(jn.radius + hw - 0.5 + 0.075 + 0.1)
        assert paint.distance(shapely.Point(edge[len(edge) // 2])) < 0.05   # the edge line along the curve
    square = build_network(TownParams.parse({**SMALL, "corner_radius": 0}))
    assert all(jn.corner is None for jn in square.junctions)


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_roundabout_has_an_island_a_ring_and_a_connector_per_movement(side):
    """A roundabout junction: unsignalised, an island in a ring of carriageway, a connector
    from each arm to each other arm round the ring in the direction of circulation
    (clockwise driving on the left), every connector point on the carriageway, the
    diverging movements of an arm conflicting (they share the ring)."""
    p = TownParams.parse({**SMALL, "arterial_x": [], "roundabouts": [[1, 1]], "drive_side": side})
    net = build_network(p)
    layout = build_layout(net)
    jn = next(j for j in net.junctions if j.roundabout)
    assert not jn.signalised and not [s for s in net.signals if s.junction == jn.id]
    conns = [ln for ln in net.lanes if ln.kind == "connector" and ln.junction == jn.id]
    assert len(conns) == 12 and {c.turn for c in conns} == {"near", "straight", "far"}
    assert len(layout.islands) == 1 and layout.islands[0].distance(shapely.Point(jn.x, jn.y)) == 0.0
    car = layout.carriageway.buffer(0.05)
    for c in conns:
        assert all(car.contains(shapely.Point(q)) for q in c.points[::4])
        assert not any(layout.islands[0].contains(shapely.Point(q)) for q in c.points)
        mid = c.points[len(c.points) // 2] - np.array([jn.x, jn.y])   # round the ring: clockwise on the left
        d = c.points[len(c.points) // 2 + 1] - c.points[len(c.points) // 2]
        assert np.sign(mid[0] * d[1] - mid[1] * d[0]) == (-1.0 if side == "left" else 1.0)
    pairs = {(c.a, c.b) for c in net.conflicts} | {(c.b, c.a) for c in net.conflicts}
    for x in conns:
        for y in conns:
            if x.id < y.id and x.predecessors == y.predecessors:
                assert (x.id, y.id) in pairs, "diverging movements of a roundabout share the ring"
    with pytest.raises(ValueError, match="roundabouts"):
        TownParams.parse({**SMALL, "roundabouts": [[1, 1]]})          # an arterial crosses there



@pytest.mark.parametrize("side", ["left", "right"])
def test_lanes_keep_to_the_drive_side_and_turns_leave_the_right_lanes(side):
    net = build_network(TownParams.parse(dict(SMALL, drive_side=side)))
    sign = 1.0 if side == "left" else -1.0
    for ln in net.lanes:
        if ln.kind != "road" or ln.index < 0:
            continue
        r = net.roads[ln.road]
        a, b = net.junctions[r.a], net.junctions[r.b]
        d = ln.points[-1] - ln.points[0]
        rel = ln.points[0] - np.array([a.x, a.y])
        assert sign * (d[0] * rel[1] - d[1] * rel[0]) > 0, "a lane on the wrong side of its road"
        del b
    for c in net.lanes:
        if c.kind != "connector":
            continue
        src = net.lanes[c.predecessors[0]]
        n = net.roads[src.road].cls.lanes
        if c.turn == "near":
            assert src.index == n - 1          # from the kerb lane
        elif c.turn == "far":                  # from its right-turn pocket if it has one, else lane 0
            assert src.index == (-1 if any(net.lanes[q].index < 0 for q in net.lanes[src.predecessors[0]].successors)
                                 else 0)
        # the near turn bends to the drive side
        if c.turn in ("near", "far"):
            h0, h1 = c.points[1] - c.points[0], c.points[-1] - c.points[-2]
            cz = h0[0] * h1[1] - h0[1] * h1[0]
            assert (cz > 0) == ((c.turn == "near") == (side == "left"))


@pytest.mark.parametrize("side", ["left", "right"])
def test_arterials_have_right_turn_pockets_in_their_median(side):
    net = build_network(TownParams.parse(dict(SMALL, drive_side=side)))
    pockets = [ln for ln in net.lanes if ln.kind == "road" and ln.index < 0]
    assert pockets, "no right-turn pockets"
    for pk in pockets:
        r = net.roads[pk.road]
        assert r.arterial and pk.turn == "far" and pk.group
        a = net.lanes[pk.predecessors[0]]
        assert a.index == 0 and len(a.successors) == 2         # lane 0 splits: on, or into the pocket
        through = next(net.lanes[q] for q in a.successors if q != pk.id)
        assert {net.lanes[q].turn for q in through.successors} == {"straight"}   # lane 0 then goes straight only
        assert {net.lanes[q].turn for q in pk.successors} == {"far"}
        ja = net.junctions[r.a]
        ax = (1.0, 0.0) if r.axis == "x" else (0.0, 1.0)

        def lat(p):                                           # left of the road's axis
            return ax[0] * (p[1] - ja.y) - ax[1] * (p[0] - ja.x)
        assert abs(lat(pk.points[-1])) <= r.cls.centre / 2 - pk.width / 2 + 1e-6     # it ends inside the median
        assert abs(lat(pk.points[0]) - lat(a.points[-1])) < 1e-6                      # out of lane 0
        gap = pk.points[-1] - through.points[-1]               # its stop line beside lane 0's
        assert abs(ax[0] * gap[0] + ax[1] * gap[1]) < 1e-6 and abs(lat(gap + [ja.x, ja.y])) > 0.0
    for r in net.roads:                                       # the two directions' pockets do not overlap
        mine = [pk for pk in pockets if pk.road == r.id]
        if len(mine) == 2:
            a, b = (shapely.LineString(pk.points).buffer(pk.width / 2 - 0.05, cap_style="flat") for pk in mine)
            assert a.intersection(b).area < 1e-6


def test_crossing_connectors_conflict_and_ranks_order_the_movements(town):
    _, net, _ = town
    pairs = {(c.a, c.b) for c in net.conflicts} | {(c.b, c.a) for c in net.conflicts}
    cons = [ln for ln in net.lanes if ln.kind == "connector"]
    for x in cons:
        for y in cons:
            if x.id < y.id and x.junction == y.junction and x.predecessors != y.predecessors:
                if shapely.LineString(x.points).intersects(shapely.LineString(y.points)):
                    assert (x.id, y.id) in pairs, "crossing connectors without a conflict"
    assert RANK["straight"] > RANK["near"] > RANK["far"]


def test_signal_plans_separate_the_groups_and_pedestrians_clear_before_red(town):
    _, net, _ = town
    by_junction = {}
    for s in net.signals:
        by_junction.setdefault(s.junction, []).append(s)
        assert s.walk[0] == s.green[0] and s.walk[1] < s.flash[1] <= s.green[1]
        assert s.yellow[0] == s.green[1]
    for plans in by_junction.values():
        x, y = sorted(plans, key=lambda q: q.axis)
        assert x.cycle == y.cycle
        assert x.yellow[1] < y.green[0] or y.yellow[1] < x.green[0]      # all red between them
    signalised = [j for j in net.junctions if j.signalised]
    assert len(by_junction) == len(signalised) and all(len(j.arms) >= 3 for j in signalised)


def test_land_use_lanes_on_the_road_and_walkways_on_the_sidewalks(town):
    _, net, lay = town
    road = lay.carriageway.buffer(0.05)
    for ln in net.lanes:
        assert road.contains(shapely.LineString(ln.points)), f"lane {ln.id} leaves the carriageway"
    assert lay.sidewalks.intersection(lay.carriageway).area < 1e-3
    for b in lay.blocks:
        assert b.lot.intersection(lay.carriageway).area < 1e-3
    walk = unary_union([lay.sidewalks, lay.driveways]).buffer(0.3)     # people walk across the driveway
    for e in lay.walk_edges:
        pts = np.asarray(e["points"])
        if e["kind"] == "sidewalk":
            assert walk.contains(shapely.LineString(pts))
        else:   # landing (sidewalk), kerb, kerb, landing: the middle crosses the carriageway
            assert walk.contains(shapely.Point(pts[0])) and walk.contains(shapely.Point(pts[-1]))
    # every walkway node is reachable from every other
    adj = {}
    for e in lay.walk_edges:
        adj.setdefault(e["a"], set()).add(e["b"])
        adj.setdefault(e["b"], set()).add(e["a"])
    seen, todo = set(), [0]
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo.extend(adj.get(n, ()))
    assert seen == set(range(len(lay.walk_nodes)))


def test_bicycle_marks_lie_at_the_kerb_of_the_two_lane_streets_clear_of_other_markings(town):
    from doraware.worlds.plugins.town.markings import BIKE_NAV
    p, net, lay = town
    paint = markings(net)
    blue = list(getattr(paint["blue"], "geoms", []))
    assert blue
    road = [ln for ln in net.lanes if ln.kind == "road" and ln.index >= 0 and net.roads[ln.road].cls.lanes == 1]
    for g in blue:
        assert lay.carriageway.contains(g) and not g.intersects(paint["white"])
        c = np.array(g.centroid.coords[0])
        ln = min(road, key=lambda q: np.min(np.hypot(*(q.points - c).T)))
        assert np.min(np.hypot(*(ln.points - c).T)) == pytest.approx(ln.width / 2 - BIKE_NAV[3] - BIKE_NAV[2] / 2,
                                                                       abs=0.3)   # in its lane, near the kerb
        nearest = ln.points[int(np.argmin(np.hypot(*(ln.points - c).T)))]       # nearer the kerb than its lane's
        assert lay.sidewalks.distance(g.centroid) < lay.sidewalks.distance(shapely.Point(*nearest))   # centre


def test_markings_stay_on_the_road_and_mark_every_signalised_approach(town):
    _, net, lay = town
    paint = markings(net)
    road = unary_union([lay.carriageway, lay.driveways]).buffer(0.05)
    assert paint["white"].difference(road).area < 0.5      # (the parking lot's bays are added by the source)
    approaches = sum(1 for j in net.junctions if j.signalised for _ in j.arms)
    stop_lines = 0
    for ln in net.lanes:
        if ln.kind == "road" and ln.group and ln.index == 0:
            p = shapely.Point(ln.points[-1])
            stop_lines += paint["white"].distance(p) < 1.0
    assert stop_lines == approaches


def test_buildings_stand_on_their_lots_apart_and_furniture_off_the_road(town):
    p, net, lay = town
    bs = plan_buildings(lay.blocks, p.seed)
    assert bs
    lots = unary_union([b.lot for b in lay.blocks])
    for i, b in enumerate(bs):
        assert lots.buffer(0.01).contains(b.footprint) and 3.0 < b.height < 130.0
        for c in bs[i + 1:]:
            assert b.footprint.intersection(c.footprint).area < 1e-6
    f = plan_furniture(net, lay, p.seed)
    for t in f["trees"] + f["lights"]:
        assert not lay.carriageway.contains(shapely.Point(t[0], t[1]))
    assert f["bollards"] and {int(lt[3]) for lt in f["lights"]} <= {0, 1}
    ends = np.concatenate([np.asarray(cw.points) for cw in net.crosswalks])
    for b in f["bollards"]:                               # on the sidewalk, at a crosswalk's end
        assert not lay.carriageway.contains(shapely.Point(b[0], b[1]))
        assert np.min(np.hypot(*(ends - np.asarray(b)).T)) < 4.0
    from doraware.worlds.plugins.town.furniture import furniture_footprints
    assert sum(fp["kind"] == "bollard" for fp in furniture_footprints(f)) == len(f["bollards"])
    vehicle_heads = [s for s in f["signals"] if s["kind"] == "vehicle"]
    assert len(vehicle_heads) == sum(len(j.arms) for j in net.junctions if j.signalised)
    assert len([s for s in f["signals"] if s["kind"] == "pedestrian"]) == 2 * len(net.crosswalks)


def test_residential_blocks_fill_with_back_rows_along_paved_alleys():
    # houses behind the street's row (rings inwards), apart from each other; the alleys stay off
    # the houses and on the blocks (the built-in town: it has residential blocks)
    from doraware.worlds.plugins.town.buildings import alleys
    p = TownParams.parse(yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())["town"])
    lay = build_layout(build_network(p))
    assert any(b.kind == "residential" for b in lay.blocks)
    bs = plan_buildings(lay.blocks, p.seed)
    for b in lay.blocks:
        if b.kind != "residential":
            continue
        houses = [bd for bd in bs if bd.kind == "residential" and bd.footprint.intersects(b.lot)]
        back = [bd for bd in houses if bd.footprint.distance(b.lot.exterior) > 12.0]
        assert back, b.id
        for i, h in enumerate(houses):
            for g in houses[i + 1:]:
                assert h.footprint.distance(g.footprint) > 1.9
    paved = alleys(lay.blocks, bs)
    assert paved
    built = unary_union([bd.footprint for bd in bs])
    lots = unary_union([b.lot for b in lay.blocks if b.kind == "residential"])
    for g in paved:
        assert g.intersection(built).area < 1e-6 and lots.buffer(0.01).contains(g)
    from doraware.worlds.plugins.town.source import garden_trees
    trees = garden_trees(lay.blocks, bs, p.seed)                 # garden trees: on the lots, off the
    assert len(trees) > 50                                       # houses and the alleys
    lanes = unary_union(paved)
    for t in trees:
        pt = shapely.Point(t[0], t[1])
        assert lots.contains(pt) and pt.distance(built) > 1.2 and pt.distance(lanes) > 0.7 and t[5] == 1


def test_road_signs_stand_on_the_sidewalk_facing_their_traffic():
    # speed limits on every road, crosswalk signs at the signalised junctions and roundabout signs,
    # on the sidewalks (off the road) clear of the other posts, the face towards the traffic they are for
    p = TownParams.parse(yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())["town"])
    net = build_network(p)
    lay = build_layout(net)
    f = plan_furniture(net, lay, p.seed)
    signs = f["road_signs"]
    kinds = {s[3] for s in signs}
    assert {"crosswalk", "roundabout"} <= kinds and any(k.startswith("speed_") for k in kinds)
    others = np.array([q[:2] for q in f["trees"] + f["lights"] + f["hydrants"] + f["poles"] + f["bollards"]])
    lanes = [ln for ln in net.lanes if ln.kind == "road"]
    for x, y, yaw, _ in signs:
        pt = shapely.Point(x, y)
        assert lay.sidewalks.buffer(0.05).contains(pt) and not lay.carriageway.contains(pt)
        assert np.min(np.hypot(*(others - [x, y]).T)) >= 0.99
        near = min(lanes, key=lambda ln: np.min(np.hypot(*(ln.points - [x, y]).T)))   # the lane beside it
        k = int(np.argmin(np.hypot(*(near.points - [x, y]).T)))
        heading = near.points[min(k + 1, len(near.points) - 1)] - near.points[max(k - 1, 0)]
        assert np.dot([math.cos(yaw), math.sin(yaw)], heading) < 0                     # faces the oncoming drivers
    from doraware.worlds.plugins.town.furniture import furniture_footprints
    assert sum(fp["kind"] == "road_sign" for fp in furniture_footprints(f)) == len(signs)
    boxes = f["post_boxes"]                                     # post boxes: on the sidewalks, apart from
    assert boxes                                                # the other posts, facing the sidewalk
    for x, y, yaw in boxes:
        assert lay.sidewalks.buffer(0.05).contains(shapely.Point(x, y))
        assert np.min(np.hypot(*(others - [x, y]).T)) >= 1.19
        front = shapely.Point(x + 2.0 * math.cos(yaw), y + 2.0 * math.sin(yaw))
        assert not lay.carriageway.contains(front)
    assert sum(fp["kind"] == "post_box" for fp in furniture_footprints(f)) == len(boxes)


def test_guide_signs_name_the_places_each_way_over_the_arterial_approaches():
    # an overhead guide sign on each arterial approach to a signalised junction: its post on the
    # sidewalk, its board over the approach's lanes, the places of the junction's exits (keep left:
    # the left turn first) and none where there is no exit
    from doraware.worlds.plugins.town.furniture import GUIDE_PLACES
    from doraware.worlds.plugins.town.network import ARMS
    p = TownParams.parse(yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())["town"])
    net = build_network(p)
    lay = build_layout(net)
    signs = plan_furniture(net, lay, p.seed)["guide_signs"]
    assert signs
    for x, y, yaw, arm, left, straight, right in signs:
        assert lay.sidewalks.buffer(0.05).contains(shapely.Point(x, y))
        face = np.array([math.cos(yaw), math.sin(yaw)])
        board = np.array([x, y]) + np.array([-face[1], face[0]]) * arm
        assert lay.carriageway.contains(shapely.Point(*board))                 # over the lanes
        travel = -face
        ahead = [j for j in net.junctions if j.signalised and abs(travel[0] * (j.y - y) - travel[1] * (j.x - x)) < 15.0
                 and np.dot(travel, [j.x - x, j.y - y]) > 0]               # the junction it is before
        jn = min(ahead, key=lambda j: math.hypot(j.x - x, j.y - y))
        want = []
        for turn in (np.array([-travel[1], travel[0]]), travel, np.array([travel[1], -travel[0]])):
            exit_arm = next((a for a, v in ARMS.items() if np.allclose(v, turn, atol=1e-3)), None)
            want.append(GUIDE_PLACES[exit_arm] if exit_arm in jn.arms else "")
        assert [left, straight, right] == want and any(want)


def test_wheel_paths_lie_on_the_lanes_under_the_markings(town):
    # two strips per road lane on the carriageway, below the markings, faded across by their UV
    from doraware.worlds.plugins.town.meshkit import Builder
    from doraware.worlds.plugins.town.source import MARK_Z, WEAR, wheel_paths
    p, net, lay = town
    mesh = Builder()
    wheel_paths(net, mesh)
    parts = mesh.parts["road_surface_wear"]
    assert len(parts) == 2 * sum(ln.kind == "road" and len(ln.points) >= 2 for ln in net.lanes)
    road = lay.carriageway.buffer(0.05)
    for pos, tris, normals, uv in parts:
        assert np.all(pos[:, 2] == WEAR[2]) and WEAR[2] < MARK_Z and np.all(normals[:, 2] == 1.0)
        assert road.contains(shapely.MultiPoint(pos[:, :2]))
        assert set(np.unique(uv[:, 1])) == {0.0, 1.0}
        a, b, c = pos[tris[:, 0], :2], pos[tris[:, 1], :2], pos[tris[:, 2], :2]
        cross = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
        assert np.all(cross > 0)                                   # facing up (counter-clockwise)


def test_a_shrine_stands_in_the_park_off_its_paths_and_trees():
    from doraware.worlds.plugins.town.furniture import SHRINE, furniture_footprints, park_paths
    p = TownParams.parse(yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())["town"])
    net = build_network(p)
    lay = build_layout(net)
    f = plan_furniture(net, lay, p.seed)
    parks = [b.lot for b in lay.blocks if b.kind == "park"]
    assert len(f["shrines"]) == len(parks) >= 1
    feet = [fp for fp in furniture_footprints(f) if fp["kind"] in ("torii", "shrine")]
    assert len(feet) == 3 * len(parks)
    paths = unary_union([park_paths(lot) for lot in parks])
    trees = unary_union([shapely.Point(t[0], t[1]).buffer(0.2) for t in f["trees"]])
    for fp in feet:
        g = shapely.Polygon(fp["points"])
        assert any(lot.contains(g) for lot in parks)
        assert not g.intersects(paths) and not g.intersects(trees)
    for x, y, yaw in f["shrines"]:                       # facing into the park (its plaza)
        c = next(lot for lot in parks if lot.contains(shapely.Point(x, y))).centroid
        assert np.dot([math.cos(yaw), math.sin(yaw)], [c.x - x, c.y - y]) > 0
    assert SHRINE[2] > SHRINE[1]


def test_urban_facades_lay_out_whole_bays_per_wall(town):
    # each urban wall's u encodes its row of bays (centred, whole bays only) for the facade
    # shader, and the GUI gets the same rows for the trims
    from doraware.worlds.plugins.town.buildings import BAY, building_meshes
    from doraware.worlds.plugins.town.meshkit import FACADE_ROW, Builder, facade_u
    u0, n, margin = facade_u(10.0, 3.0)
    assert n == 3 and margin == pytest.approx(0.5) and u0 == pytest.approx(FACADE_ROW * 3 + 3.0 - 0.5)
    assert facade_u(2.0, 3.0)[1] == 0                          # shorter than a bay: none
    p, net, lay = town
    mesh = Builder()
    buildings = plan_buildings(lay.blocks, p.seed)
    _, _, facades, doors, walls = building_meshes(buildings, mesh, p.seed)
    houses = [b for b in buildings if b.kind == "residential"]
    assert "entrance" in {d[4] for d in doors} and len(walls) == 2 * sum(d[4] == "house" for d in doors)
    for x, y, ux, uy, _ in doors:                       # on a building's wall, along it
        assert min(b.footprint.exterior.distance(shapely.Point(x, y)) for b in buildings
                   if b.podium is None) < 0.05 or any(b.podium[0].exterior.distance(shapely.Point(x, y)) < 0.05
                                                       for b in buildings if b.podium)
        assert abs(np.hypot(ux, uy) - 1.0) < 1e-9
    for x0, y0, x1, y1 in walls:                        # the block walls stand off the houses
        run = shapely.LineString([(x0, y0), (x1, y1)])
        assert all(run.distance(h.footprint) > 1.0 for h in houses)
    assert facades and all(r[8] >= 1 and 0 <= r[6] <= 3 and r[5] > r[4] for r in facades)
    assert any(r[6] == 3 for r in facades)                     # some classic facades
    for r in facades:
        ln = float(np.hypot(r[2] - r[0], r[3] - r[1]))
        assert r[8] * BAY + 2 * r[7] == pytest.approx(ln)
    walls = [k for k in mesh.parts if k.startswith("urban_")]
    assert walls
    for k in walls:
        for pos, _, nrm, uv in mesh.parts[k]:
            if np.any(np.abs(nrm[:, 2]) > 0.5):
                continue                                         # a parapet's top: not a wall
            nb = np.floor(uv[:, 0] / FACADE_ROW + 1e-6)
            x = uv[:, 0] - FACADE_ROW * nb - BAY                 # as facade.gdshader decodes it
            ok = nb > 0
            assert np.all(x[ok] > -BAY) and np.all(x[ok] < nb[ok] * BAY + BAY)
            assert np.allclose(uv[:, 1], pos[:, 2])               # v: the height


def test_downtown_towers_take_varied_forms_within_their_footprints():
    # every form's tiers stand within the tower's footprint and stack without gaps; a twisting
    # tower's slabs turn about its middle (the built-in town: it has a downtown)
    import random

    from doraware.worlds.plugins.town.buildings import FORMS, tower_form
    p = TownParams.parse(yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())["town"])
    lay = build_layout(build_network(p))
    towers = [b for b in plan_buildings(lay.blocks, p.seed) if b.kind == "downtown"]
    assert towers
    seen = set()
    for k in range(40):
        rng = random.Random(k)
        for bd in towers:
            form, tiers = tower_form(bd, 10.0, 10.0 + max(bd.height, 60.0), rng)
            seen.add(form)
            assert tiers[0][1] == 10.0 and tiers[-1][2] == pytest.approx(10.0 + max(bd.height, 60.0), abs=4.0)
            for (_, _, top), (_, bottom, _) in zip(tiers, tiers[1:]):
                assert bottom == pytest.approx(top)
            for poly, _, _ in tiers:
                assert bd.footprint.buffer(0.05).contains(poly)
            if form == "twist":
                yaws = [np.arctan2(*np.diff(np.asarray(t[0].exterior.coords)[:2], axis=0)[0][::-1]) for t in tiers]
                assert abs(yaws[-1] - yaws[0]) > np.radians(30)
    assert seen == set(FORMS)


def test_a_podium_terrace_has_a_parapet_and_beds_clear_of_the_tower():
    # the parapet runs only where the terrace is open; the roof garden's beds keep back from the
    # parapet and the tower's walls and stand on the terrace
    import shapely

    from doraware.worlds.plugins.town.buildings import TERRACE_EDGE, _terrace
    from doraware.worlds.plugins.town.meshkit import Builder
    lower, upper = shapely.box(0, 0, 40, 30), shapely.box(10, 8, 30, 22)
    mesh = Builder()
    _terrace(mesh, lower, upper, 10.0, "wall_x", True)
    for mat in ("wall_x", "planter", "ground_grass", "ground_hedge"):
        assert mat in mesh.parts
    for pos, *_ in mesh.parts["wall_x"]:
        xy = shapely.MultiPoint(pos[:, :2])
        assert lower.buffer(1e-6).contains(xy) and not upper.buffer(-1e-6).intersects(xy)
    zs = np.concatenate([pos[:, 2] for pos, *_ in mesh.parts["wall_x"]])
    assert zs.min() == pytest.approx(10.0) and zs.max() == pytest.approx(11.0)
    for pos, *_ in mesh.parts["planter"]:
        xy = shapely.MultiPoint(pos[:, :2])
        assert lower.buffer(-TERRACE_EDGE + 1e-6).contains(xy)
        assert xy.distance(upper) >= TERRACE_EDGE - 1e-6
    bare = Builder()
    _terrace(bare, lower, upper, 10.0, "wall_x", False)
    assert set(bare.parts) == {"wall_x"}


def test_solar_panels_and_aerials_on_some_gable_roofs():
    # a quarter of the gable roofs carry a grid of panels just over their south slope
    import shapely

    from doraware.worlds.plugins.town.buildings import SOLAR_GRID, _gable
    from doraware.worlds.plugins.town.meshkit import Builder
    with_panels = 0
    for k in range(40):
        mesh = Builder()
        fp = shapely.box(k * 37.0, 0.0, k * 37.0 + 10.0, 7.0)
        assert _gable(mesh, fp, 0.15, 6.15, "wall_x")
        if "solar_panel" in mesh.parts:
            with_panels += 1
            parts = mesh.parts["solar_panel"]
            assert len(parts) == SOLAR_GRID[0] * SOLAR_GRID[1]
            for pos, _, normals, _ in parts:
                assert normals[0][1] < 0.0 and normals[0][2] > 0.5         # south, upwards
                assert fp.buffer(-0.3).contains(shapely.MultiPoint(pos[:, :2]))
    assert 4 <= with_panels <= 20
    aerials = 0                                           # TV aerials on the ridge of some
    for k in range(40):
        mesh = Builder()
        fp = shapely.box(k * 37.0, 0.0, k * 37.0 + 10.0, 7.0)
        _gable(mesh, fp, 0.15, 6.15, "wall_x")
        if "roof_steel" in mesh.parts:
            aerials += 1
            zs = np.concatenate([pos[:, 2] for pos, *_ in mesh.parts["roof_steel"]])
            xy = shapely.MultiPoint(np.concatenate([pos[:, :2] for pos, *_ in mesh.parts["roof_steel"]]))
            ridge = 6.15 + 0.29 * 7.0 / 2                           # (the gable's ridge: rise 0.29 x span)
            assert fp.contains(xy) and zs.min() == pytest.approx(ridge) and zs.max() < ridge + 1.7   # on the ridge
    assert 8 <= aerials <= 28
    mesh = Builder()                                      # gutters along both eaves, a rain pipe down the wall
    fp = shapely.box(0.0, 0.0, 10.0, 7.0)
    _gable(mesh, fp, 0.15, 6.15, "wall_x")
    gut = mesh.parts["roof_gutter"]                       # (a box: its sides and its top as parts)
    pipes = [pos for pos, *_ in gut if np.ptp(pos[:, 2]) > 2.0]
    assert len(pipes) == 2
    for pos in pipes:
        assert pos[:, 2].min() == pytest.approx(0.15)
        assert shapely.MultiPoint(pos[:, :2]).distance(fp) < 0.2      # against the wall, not out at the eave


def test_plant_pots_stand_beside_the_door_and_clear_of_the_doorway():
    # pots by the front door, on the lot outside the walls, never in front of the door itself
    import random

    from doraware.worlds.plugins.town.buildings import Building, _doors, _pots
    from doraware.worlds.plugins.town.meshkit import Builder
    lot_edge = shapely.LineString([(-20, 12), (20, 12)])
    for kind in ("residential", "mixed"):
        fp = shapely.box(0.0, 0.0, 10.0, 8.0)
        bd = Building(fp, 6.0, "white", kind=kind)
        from doraware.worlds.plugins.town.buildings import _street_edge
        bd.street = _street_edge(fp, lot_edge)
        x, y = _doors(bd)[0][0][:2]
        doorway = shapely.box(x - 0.5, y, x + 0.5, y + 1.5)
        seen = 0
        for k in range(30):
            mesh = Builder()
            _pots(mesh, bd, 0.15, random.Random(k))
            for pos, *_ in mesh.parts.get("planter", []):
                seen += 1
                xy = shapely.MultiPoint(pos[:, :2])
                assert not fp.intersects(xy) and not doorway.intersects(xy) and xy.distance(fp) < 1.0
        assert seen


def test_a_frame_signs_stand_out_front_and_clear_of_the_entrance():
    import random

    from doraware.worlds.plugins.town.buildings import Building, _aframe, _doors, _street_edge
    from doraware.worlds.plugins.town.meshkit import Builder
    fp = shapely.box(0.0, 0.0, 20.0, 15.0)
    bd = Building(fp, 20.0, "white", kind="mixed")
    bd.street = _street_edge(fp, shapely.LineString([(-30, 16), (30, 16)]))
    x, y = _doors(bd)[0][0][:2]
    seen = 0
    for k in range(40):
        mesh = Builder()
        _aframe(mesh, bd, 0.15, random.Random(k))
        for mat, parts in mesh.parts.items():
            assert mat.startswith("sign_")
            for pos, *_ in parts:
                seen += 1
                xy = shapely.MultiPoint(pos[:, :2])
                assert not fp.intersects(xy) and xy.distance(fp) < 1.1          # out front, on the setback
                assert xy.distance(shapely.Point(x, y)) > 1.5                   # clear of the entrance
    assert seen


def test_parked_bicycles_and_vending_machines_leave_the_doors_clear():
    from doraware.worlds.plugins.town.buildings import building_meshes
    from doraware.worlds.plugins.town.meshkit import Builder
    p = TownParams.parse(yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())["town"])
    lay = build_layout(build_network(p))
    bikes, _, _, doors, _ = building_meshes(plan_buildings(lay.blocks, p.seed), Builder(), p.seed)
    assert bikes and doors
    at = np.array([d[:2] for d in doors])
    for x, y, _ in bikes:
        assert np.min(np.hypot(*(at - [x, y]).T)) > 1.0
    from shapely.ops import unary_union as union
    mesh = Builder()                                       # vending machines and their bins too
    building_meshes(plan_buildings(lay.blocks, p.seed), mesh, p.seed)
    stands = union([shapely.MultiPoint(pos[:, :2]).convex_hull for mat in ("vending_0", "vending_1", "vending_2",
                                                                          "recycle_bin")
                    for pos, *_ in mesh.parts.get(mat, [])])
    assert not stands.is_empty
    for x, y in at:
        assert stands.distance(shapely.Point(x, y)) > 0.8


def test_downspouts_run_down_the_street_wall_corners():
    from doraware.worlds.plugins.town.buildings import Building, _downspouts, _street_edge
    from doraware.worlds.plugins.town.meshkit import Builder
    for k in range(6):                                    # (one or both corners, by the place)
        fp = shapely.box(k * 31.0, 0.0, k * 31.0 + 20.0, 15.0)
        bd = Building(fp, 20.0, "white", kind="mixed")
        bd.street = _street_edge(fp, shapely.LineString([(-50, 16), (300, 16)]))
        mesh = Builder()
        _downspouts(mesh, bd, 0.15, 20.15)
        parts = mesh.parts.get("roof_steel", [])
        assert 3 <= len(parts) <= 6                       # pipe, foot (and its top) per corner
        for pos, *_ in parts:
            xy = shapely.MultiPoint(pos[:, :2])
            assert not fp.buffer(-0.01).intersects(xy) and xy.distance(fp) < 0.4      # against the wall
            assert pos[:, 2].min() >= 0.15 and pos[:, 2].max() <= 20.15
    bd = Building(shapely.box(0, 0, 10, 8), 6.0, "house_white", kind="residential")
    mesh = Builder()
    _downspouts(mesh, bd, 0.15, 6.15)
    assert not mesh.parts                                 # (houses: none)


def test_dentils_line_the_street_wall_under_the_cornice():
    from doraware.worlds.plugins.town.buildings import DENTIL, Building, _dentils, _street_edge
    from doraware.worlds.plugins.town.meshkit import Builder
    fp = shapely.box(0.0, 0.0, 20.0, 15.0)
    bd = Building(fp, 20.0, "stone", kind="mixed")
    bd.street = _street_edge(fp, shapely.LineString([(-50, 16), (60, 16)]))
    mesh = Builder()
    _dentils(mesh, bd, 0.7, 19.25)
    parts = mesh.parts["cornice"]
    assert len(parts) >= int(19.6 // DENTIL[2]) - 1
    zs = np.concatenate([pos[:, 2] for pos, *_ in parts])
    ys = np.concatenate([pos[:, 1] for pos, *_ in parts])
    assert ys.min() >= 15.0 - 1e-6 and ys.max() <= 15.7 + 1e-6                     # out to the cornice's depth
    assert zs.min() == pytest.approx(19.25 - DENTIL[1]) and zs.max() == pytest.approx(19.25)


def test_shop_flags_stand_beside_the_door_away_from_the_a_frame_sign():
    import random

    from doraware.worlds.plugins.town.buildings import Building, _aframe, _doors, _nobori, _street_edge
    from doraware.worlds.plugins.town.meshkit import Builder
    fp = shapely.box(0.0, 0.0, 20.0, 15.0)
    bd = Building(fp, 20.0, "white", kind="mixed")
    bd.street = _street_edge(fp, shapely.LineString([(-30, 16), (30, 16)]))
    x, y = _doors(bd)[0][0][:2]
    seen = 0
    for k in range(60):
        mesh = Builder()
        board = _aframe(mesh, bd, 0.15, random.Random(k))
        boards = {m for m in mesh.parts}
        _nobori(mesh, bd, 0.15, random.Random(k + 1000), board)
        poles = mesh.parts.get("roof_steel", [])
        for pos, *_ in poles:
            seen += 1
            px = float(pos[:, 0].mean())
            assert not fp.intersects(shapely.MultiPoint(pos[:, :2])) and abs(px - x) > 1.3   # clear of the door
            if board is not None:                                    # the other side of it from the A-frame
                a0, b0 = bd.street
                bx = float((a0 + (b0 - a0) / np.linalg.norm(b0 - a0) * board)[0])
                assert (px - x) * (bx - x) < 0
        assert boards <= set(mesh.parts)
    assert seen


def test_letterboxes_hang_on_the_gate_posts_street_side():
    from doraware.worlds.plugins.town.buildings import Building, _doors, _letterbox, _street_edge
    from doraware.worlds.plugins.town.meshkit import Builder
    fp = shapely.box(0.0, 0.0, 10.0, 8.0)
    bd = Building(fp, 6.0, "house_white", kind="residential")
    bd.street = _street_edge(fp, shapely.LineString([(-20, 12), (30, 12)]))
    _, wl = _doors(bd)
    mesh = Builder()
    _letterbox(mesh, np.array(wl[0][2:4]), np.array(wl[0][:2]), 0.15)
    wall_y = wl[0][1]
    for mat in ("roof_steel", "sign_3"):
        ys = np.concatenate([pos[:, 1] for pos, *_ in mesh.parts[mat]])
        assert ys.min() > wall_y and ys.max() < wall_y + 0.3          # on the street side of the wall


def test_glass_towers_stand_on_stone_podiums_with_shop_fronts():
    from doraware.worlds.plugins.town.buildings import PODIUM_STYLES, building_meshes
    from doraware.worlds.plugins.town.meshkit import Builder
    p = TownParams.parse(yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())["town"])
    lay = build_layout(build_network(p))
    bs = plan_buildings(lay.blocks, p.seed)
    glass = [bd for bd in bs if bd.podium is not None and bd.style.startswith("glass")]
    assert glass
    _, _, facades, _, _ = building_meshes(bs, Builder(), p.seed)
    for bd in glass:                                      # its podium's walls carry rows of bays (shops below)
        pod, ph = bd.podium
        rows = [r for r in facades if pod.exterior.distance(shapely.Point((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)) < 0.2
                and r[5] <= 0.15 + ph + 1e-6]
        assert rows, bd.style
        assert all(r[13] in (0, 1) for r in rows) and any(r[13] == 1 for r in rows)    # street walls: shop fronts
    assert set(PODIUM_STYLES) <= {"granite", "stone", "dark", "slate"}


def test_a_crown_sign_hangs_on_the_top_storey_facing_the_street():
    from doraware.worlds.plugins.town.buildings import CROWN_SIGN, Building, _crown_sign, _street_edge
    from doraware.worlds.plugins.town.meshkit import Builder
    hung = 0
    for k in range(30):
        fp = shapely.box(k * 61.0, 0.0, k * 61.0 + 30.0, 24.0)
        bd = Building(fp, 80.0, "glass", kind="downtown")
        bd.street = _street_edge(fp, shapely.LineString([(-50, 26), (2000, 26)]))   # the street to the north
        mesh = Builder()
        _crown_sign(mesh, bd, fp, 80.15)
        for mat, parts in mesh.parts.items():
            hung += 1
            assert mat.startswith("sign_")
            pos = parts[0][0]
            assert pos[:, 1].min() >= 24.0 - 1e-6 and pos[:, 1].max() <= 24.3          # on the north wall, out of it
            assert pos[:, 2].max() == pytest.approx(80.15 - CROWN_SIGN[1])
    assert 5 <= hung <= 25


def test_house_balconies_stand_out_from_the_street_wall_on_the_second_floor():
    from doraware.worlds.plugins.town.buildings import HOUSE_BALCONY, Building, _house_balcony, _street_edge
    from doraware.worlds.plugins.town.meshkit import Builder
    built = 0
    for k in range(30):
        fp = shapely.box(k * 23.0, 0.0, k * 23.0 + 10.0, 8.0)
        bd = Building(fp, 6.0, "house_white", kind="residential")
        bd.street = _street_edge(fp, shapely.LineString([(-50, 12), (800, 12)]))
        mesh = Builder()
        _house_balcony(mesh, bd, 0.15)
        if not mesh.parts:
            continue
        built += 1
        pos = np.concatenate([p for p, *_ in mesh.parts["balcony"]])
        assert pos[:, 1].min() >= 8.0 - 1e-6 and pos[:, 1].max() <= 8.0 + HOUSE_BALCONY[0] + 1e-6   # out of the wall
        assert pos[:, 0].min() >= k * 23.0 - 1e-6 and pos[:, 0].max() <= k * 23.0 + 10.0 + 1e-6    # within its width
        assert pos[:, 2].min() == pytest.approx(0.15 + HOUSE_BALCONY[1] - 0.15)
    assert 5 <= built <= 25
    mesh = Builder()                                        # a one-storey house: none
    low = Building(shapely.box(0, 0, 10, 8), 4.0, "house_white", kind="residential")
    low.street = _street_edge(low.footprint, shapely.LineString([(-50, 12), (50, 12)]))
    _house_balcony(mesh, low, 0.15)
    assert not mesh.parts


def test_a_penthouse_stands_on_the_roof_clear_of_its_edge_away_from_the_street():
    from doraware.worlds.plugins.town.buildings import PENTHOUSE, Building, _penthouse, _street_edge
    from doraware.worlds.plugins.town.meshkit import Builder
    fp = shapely.box(0.0, 0.0, 20.0, 16.0)
    bd = Building(fp, 20.0, "white", kind="mixed")
    bd.street = _street_edge(fp, shapely.LineString([(-50, 18), (60, 18)]))      # the street to the north
    mesh = Builder()
    _penthouse(mesh, bd, fp, 20.15, "wall_x")
    pos = np.concatenate([p for p, *_ in mesh.parts["wall_x"]])
    xy = shapely.MultiPoint(pos[:, :2])
    assert fp.buffer(-PENTHOUSE[3] + 1e-6).contains(xy)                         # clear of the roof's edge
    assert pos[:, 1].mean() < 8.0                                                # at the back (south half)
    assert pos[:, 2].min() == pytest.approx(20.15) and pos[:, 2].max() == pytest.approx(20.15 + PENTHOUSE[2])


def test_houses_get_front_doors_and_block_walls_with_gates():
    # the built-in town (it has residential blocks): a door on each house's street side and a block
    # wall in front, open at the gate before the door; the walls are collision footprints
    from doraware.worlds.plugins.town.buildings import GATE, building_meshes
    from doraware.worlds.plugins.town.furniture import furniture_footprints
    from doraware.worlds.plugins.town.meshkit import Builder
    p = TownParams.parse(yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())["town"])
    buildings = plan_buildings(build_layout(build_network(p)).blocks, p.seed)
    _, _, _, doors, walls = building_meshes(buildings, Builder(), p.seed)
    houses = [d for d in doors if d[4] == "house"]
    assert len(houses) == sum(b.kind == "residential" and b.street is not None    # (a front of 4 m at least)
                              and np.linalg.norm(b.street[1] - b.street[0]) >= 4.0 for b in buildings) > 50
    for k, (x, y, ux, uy, _) in enumerate(houses):
        a, b = np.asarray(walls[2 * k][2:]), np.asarray(walls[2 * k + 1][:2])
        assert np.linalg.norm(b - a) == pytest.approx(GATE)            # the gate, in front of the door
        mid = (a + b) / 2 - np.array([x, y])
        assert abs(mid[0] * ux + mid[1] * uy) < 1e-6
    fps = furniture_footprints({"trees": [], "lights": [], "signals": [], "house_walls": walls})
    assert sum(fp["kind"] == "house_wall" for fp in fps) == len(walls)


def test_generation_is_deterministic():
    a = to_json(build_network(TownParams.parse(SMALL)), build_layout(build_network(TownParams.parse(SMALL)))
                .walkways_json())
    b = to_json(build_network(TownParams.parse(SMALL)), build_layout(build_network(TownParams.parse(SMALL)))
                .walkways_json())
    assert json.dumps(a) == json.dumps(b)


def test_the_town_world_is_prepared_and_drives_with_traffic(tmp_path, monkeypatch):
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    assert prepare("town") == 0
    directory, m = require_world("town")
    assert m.traffic == "traffic.json" and m.furniture == "furniture.json" and m.ground == ""
    assert {layer.kind for layer in m.layers} == {"roads", "other", "buildings"}
    t = json.loads((directory / m.traffic).read_text())
    assert t["frame"] == "map" and t["lanes"] and t["walkways"]["edges"]
    assert sum(len(ln.get("stops", [])) for ln in t["lanes"]) == len(json.loads((directory / m.furniture).read_text())
                                                                      ["bus_stops"])     # every stop on a lane
    definition = yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())
    cfg = load_config()
    b = CityScenarios().build("town", 0, cfg)
    assert b.scene.traffic_vehicles == definition["traffic"]["vehicles"]
    assert b.scene.traffic_pedestrians == definition["traffic"]["pedestrians"]
    cfg["simulation"]["traffic"]["vehicles"] = 0
    assert CityScenarios().build("town", 0, cfg).scene.traffic_vehicles == 0
    import doraware.simulation.plugins.godot.frame as gf                # the GUI's world request: trees
    trees = gf.world_request(directory, m)["furniture"]["trees"]         # on a lawn keep their flag
    assert any(len(t) == 6 and t[5] == 1 for t in trees) and any(len(t) == 5 for t in trees)


def test_cars_are_parked_in_the_lot_for_drives_and_routes(tmp_path, monkeypatch):
    """The town's drives and routes have parked cars in ``traffic.parked`` of the lot's bays:
    stationary car actors of the traffic's sizes, in the bays (none overlapping), seeded."""
    from doraware.evaluation.scenarios.town import TownScenarios
    from doraware.worlds.plugins.town.parked import CARS, lot_geometry, parked_cars
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    assert prepare("town") == 0
    definition = yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())
    lot, bays, (bw, bd) = lot_geometry(definition["town"])
    cfg = load_config()
    share = definition["traffic"]["parked"]
    n_lot = len(parked_cars(definition["town"], share, 0))
    for scene in (CityScenarios().build("town", 0, cfg).scene,
                  TownScenarios().build("T1", 0, load_config(path="configs/town.yaml")).scene):
        n = len(scene.actor_id)
        assert abs(n_lot / len(bays) - share) < 0.1 and n > n_lot and set(scene.actor_class) == {1}   # (+ carports)
        assert list(scene.waypoint_actor) == list(scene.actor_id) and not np.any(scene.waypoint_time)  # stationary
        boxes = []
        for x, y, yaw, L, W, H in list(zip(scene.waypoint_x, scene.waypoint_y, scene.waypoint_yaw, scene.actor_length,
                                           scene.actor_width, scene.actor_height))[:n_lot]:
            assert (L, W, H) in {c[:3] for c in CARS.values()} and L < bd and W < bw
            box = shapely.affinity.rotate(shapely.box(x - L / 2, y - W / 2, x + L / 2, y + W / 2), yaw, use_radians=True)
            assert lot.contains(box)
            assert min(np.hypot(x - bx, y - by) for bx, by, _ in bays) < 1e-6        # in the middle of a bay
            boxes.append(box)
        assert not any(a.intersects(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
    assert parked_cars(definition["town"], share, 3) == parked_cars(definition["town"], share, 3)
    assert parked_cars(definition["town"], share, 3) != parked_cars(definition["town"], share, 4)
    cfg["simulation"]["traffic"]["parked"] = 0.0
    assert len(CityScenarios().build("town", 0, cfg).scene.actor_id) == 0
    # cars parked at the kerb of the streets: in free drives (the definition's default), not in the
    # autonomous routes (lane_follow cannot pass in the oncoming lane yet)
    assert CityScenarios().build("town", 0, load_config()).scene.traffic_street_parked == \
        definition["traffic"]["street_parked"] > 0
    assert TownScenarios().build("T1", 0, load_config(path="configs/town.yaml")).scene.traffic_street_parked == 0


def test_some_houses_have_a_car_in_their_parking_space():
    """Some houses give a strip beside them to a parking space (buildings.CARPORT): its car
    stands nose in, clear of every building, of the block walls, the sidewalk and the street."""
    from doraware.worlds.plugins.town.buildings import plan_buildings
    from doraware.worlds.plugins.town.layout import build_layout
    from doraware.worlds.plugins.town.network import build_network
    from doraware.worlds.plugins.town.params import TownParams
    from doraware.worlds.plugins.town.parked import carport_cars
    definition = yaml.safe_load((REPO_ROOT / "data" / "worlds" / "town.yaml").read_text())
    tp = TownParams.parse(definition["town"])
    layout = build_layout(build_network(tp))
    buildings = plan_buildings(layout.blocks, tp.seed)
    houses = [bd for bd in buildings if bd.carport]
    assert len(houses) >= 10
    homes = shapely.unary_union([bd.footprint for bd in buildings])
    lots = shapely.unary_union([b.lot for b in layout.blocks if b.kind == "residential"])
    cars = carport_cars(definition["town"], 1.0, 0)
    assert len(cars) == len(houses) and carport_cars(definition["town"], 1.0, 0) == cars
    for _, x, y, yaw, L, W, _ in cars:
        box = shapely.affinity.rotate(shapely.box(x - L / 2, y - W / 2, x + L / 2, y + W / 2), yaw, use_radians=True)
        assert not box.intersects(homes) and lots.contains(box)             # off the houses, inside the block
        edge = lots.boundary
        near = np.asarray(shapely.ops.nearest_points(edge, shapely.Point(x, y))[0].coords[0])
        to_street = (near - np.array([x, y])) / np.linalg.norm(near - np.array([x, y]))
        assert np.dot(to_street, [math.cos(yaw), math.sin(yaw)]) < -0.99      # nose in, its rear to the street
        assert edge.distance(box) > 1.0                                       # inside its lot, off the sidewalk
    assert len(carport_cars(definition["town"], 0.5, 0)) < len(cars) and carport_cars(definition["town"], 0.0, 0) == []


def test_town_scenarios_route_through_the_lane_graph(tmp_path, monkeypatch):
    from doraware.evaluation.scenarios.town import TownScenarios
    from doraware.planning.trajectory_planning.plugins.lane_follow.route import route_centerline
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    assert prepare("town") == 0
    cfg = load_config(path="configs/town.yaml")
    src = TownScenarios()
    assert src.suite("fixed") == ["T1", "T2", "T3", "T4"]
    for sid in src.suite("fixed"):
        b = src.build(sid, 0, cfg)
        r = b.request
        lanes = [int(i) for i in r.route.lane_ids]
        for a, c in zip(lanes, lanes[1:]):                 # consecutive lanes are successors
            ia, ic = r.lanes.index_of(a), r.lanes.index_of(c)
            assert any(f == ia and t == ic and ty == 0
                       for f, t, ty in zip(r.lanes.relation_from, r.lanes.relation_to, r.lanes.relation_type))
        path = route_centerline(r.lanes, r.route, r.start, r.goal)
        assert path.s[-1] > 40.0 and b.scene.world == "town" and b.scene.traffic_vehicles > 0


def test_town_parking_scenes_have_a_free_goal_bay_among_parked_cars(tmp_path, monkeypatch):
    from doraware.evaluation.scenarios.town_parking import TownParkingScenarios
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    assert prepare("town") == 0
    cfg = load_config(path="configs/town_parking.yaml")
    src = TownParkingScenarios()
    assert src.suite("fixed") == ["P1", "P2", "P3"]
    assert src.suite("random", 3) == ["TP-000", "TP-001", "TP-002"] and src.suite("all", 1)[-1] == "TP-000"
    for sid in src.suite("fixed") + src.suite("random", 10):        # (random: seeded bays and neighbours)
        b = src.build(sid, 42, cfg)
        g = b.request.map
        occ = np.asarray(g.data).reshape(g.height, g.width) > 0

        def free(x, y):
            i, j = int((y - g.origin_y) / g.resolution), int((x - g.origin_x) / g.resolution)
            return not occ[i, j]
        s, goal = b.request.start, b.request.goal
        assert free(s.x, s.y) and free(goal.x, goal.y)
        assert len(b.scene.actor_id) > (10 if sid.startswith("P") else 0) and b.scene.world == "town"   # (TP: from 30 %)
        parked = np.stack([b.scene.waypoint_x, b.scene.waypoint_y], 1)
        assert np.min(np.hypot(*(parked - [goal.x, goal.y]).T)) > 2.0        # nobody in the goal bay
        assert (0.1 if sid.startswith("P") else 0.02) < occ.mean() < 0.5


def test_random_town_routes_are_seeded_and_drivable(tmp_path, monkeypatch):
    from doraware.evaluation.scenarios.town import TownScenarios
    from doraware.planning.trajectory_planning.plugins.lane_follow.route import route_centerline
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    assert prepare("town") == 0
    cfg = load_config(path="configs/town.yaml")
    src = TownScenarios()
    ids = src.suite("random", 12)
    assert ids == [f"TR-{k:03d}" for k in range(12)] and src.suite("all", 2)[-1] == "TR-001"
    for sid in ids + ["TR-021", "TR-064"]:      # these went round a block to their start lane (goal behind it)
        a, b = src.build(sid, 0, cfg), src.build(sid, 5, cfg)
        assert list(a.request.route.lane_ids) == list(b.request.route.lane_ids)     # the id fixes the route
        r = a.request
        assert route_centerline(r.lanes, r.route, r.start, r.goal).s[-1] > 100.0


def test_the_outskirts_surround_the_town_out_of_reach():
    """Past the bounds: blocks of buildings (none inside the bounds; those a LiDAR on the
    perimeter road can reach are collision footprints), streets, fields and hills."""
    from doraware.worlds.plugins.town.meshkit import Builder
    from doraware.worlds.plugins.town.outskirts import COLLIDE, HILLS, REACH, outskirts
    bounds = (-258.0, 258.0, -258.0, 258.0)
    town = shapely.box(-258.0, -258.0, 258.0, 258.0)
    ground, houses = Builder(), Builder()
    rows = outskirts(bounds, 1, ground, houses)
    assert len(rows) > 300 and all(r["kind"] == "building" and r["top"] > 5.0 for r in rows)
    for r in rows:
        fp = shapely.Polygon(r["points"])
        assert not fp.intersects(town) and town.distance(fp) < COLLIDE
    fps = [shapely.Polygon(r["points"]) for r in rows]                 # no two in each other (coplanar walls
    tree = shapely.STRtree(fps)                                         # and roofs flickered: z-fighting)
    assert not any(fps[i].intersection(fps[j]).area > 0.5 for i in range(len(fps)) for j in tree.query(fps[i]) if j > i)
    pts = np.concatenate([p for parts in houses.parts.values() for p, *_ in parts])
    assert np.all(np.maximum(np.abs(pts[:, 0]), np.abs(pts[:, 1])) > 258.0 - 1e-6)        # all out of the town
    assert np.all(np.maximum(np.abs(pts[:, 0]), np.abs(pts[:, 1])) < 258.0 + REACH + 1e-6)
    hills = np.concatenate([p for p, *_ in ground.parts["ground_hill"]])
    r = np.hypot(hills[:, 0], hills[:, 1])
    assert r.min() >= HILLS[0][0] - 1e-6 and hills[:, 2].max() <= HILLS[1][2][1] + 1e-6
    a, b = Builder(), Builder()
    assert outskirts(bounds, 1, a, b) == rows                                              # seeded


def test_the_routes_source_plans_the_same_random_routes_in_a_world_given_by_name(tmp_path, monkeypatch):
    """``evaluation.scenario_source: routes`` with ``routes.world``: the town's random routes in
    any world with a lane graph (here the town itself: the same routes; no fixed ones elsewhere)."""
    from doraware.evaluation.scenarios.registry import make_scenario_source
    from doraware.evaluation.scenarios.town import TownScenarios
    monkeypatch.setenv("DORAWARE_CACHE_DIR", str(tmp_path / "cache"))
    assert prepare("town") == 0
    cfg = load_config(path="configs/town.yaml")
    cfg["evaluation"]["scenario_source"] = "routes"
    cfg["evaluation"]["routes"] = {"world": "town"}
    src = make_scenario_source(cfg)
    assert isinstance(src, TownScenarios) and src.world == "town"
    a, b = src.build("TR-003", 0, cfg), TownScenarios().build("TR-003", 0, cfg)
    assert list(a.request.route.lane_ids) == list(b.request.route.lane_ids) and a.scene.world == "town"
    assert TownScenarios("kamata").suite("all", 2) == ["TR-000", "TR-001"]          # no fixed routes elsewhere
