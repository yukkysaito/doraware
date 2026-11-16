"""``traffic``: the lane graph of a generated world (``traffic.json``, worlds/manifest.py
``traffic``; worlds/plugins/town/network.py) as a ``LaneMap``.

Every road lane and junction connector becomes a lane with the same id (so traffic
light states, which name the lane ending at a stop line, refer to the map's lanes),
its centre line, boundaries half its width to either side, its speed limit, its
successors, its same-direction neighbours (lanes of one road side by side) and, for
the lanes next to the centre line, the lane beside it the other way (``OPPOSITE``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from doraware.interfaces import LaneMap, LaneRelation


class TrafficLaneLoader:
    def load(self, path: str) -> LaneMap:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("frame") != "map" or d.get("format") != 1:
            raise ValueError(f"{path}: not a traffic lane graph (format 1, map frame)")
        return lane_map_from_traffic(d)


def lane_map_from_traffic(d: dict) -> LaneMap:
    lanes = sorted(d["lanes"], key=lambda ln: int(ln["id"]))
    index = {int(ln["id"]): k for k, ln in enumerate(lanes)}
    cols = {k: [] for k in ("point_lane", "x", "y", "left_x", "left_y", "right_x", "right_y")}
    rel_from, rel_to, rel_type = [], [], []
    for k, ln in enumerate(lanes):
        c = np.asarray(ln["points"], float)
        d_ = np.gradient(c, axis=0)
        n = np.stack([-d_[:, 1], d_[:, 0]], axis=1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        half = float(ln["width"]) / 2.0
        cols["point_lane"].append(np.full(len(c), k))
        cols["x"].append(c[:, 0])
        cols["y"].append(c[:, 1])
        cols["left_x"].append(c[:, 0] + n[:, 0] * half)
        cols["left_y"].append(c[:, 1] + n[:, 1] * half)
        cols["right_x"].append(c[:, 0] - n[:, 0] * half)
        cols["right_y"].append(c[:, 1] - n[:, 1] * half)
        for s in ln["successors"]:
            rel_from.append(k)
            rel_to.append(index[int(s)])
            rel_type.append(int(LaneRelation.SUCCESSOR))
    by_road = {}
    for k, ln in enumerate(lanes):                   # neighbours: same road, same direction, index +-1
        if ln["kind"] == "road" and int(ln.get("road", -1)) >= 0:
            by_road.setdefault(int(ln["road"]), []).append(k)
    for ks in by_road.values():
        for a in ks:
            for b in ks:
                la, lb = lanes[a], lanes[b]
                if abs(int(la["index"]) - int(lb["index"])) != 1 or min(int(la["index"]), int(lb["index"])) < 0:
                    continue                         # (index -1: a right-turn pocket, not a neighbour)
                pa, pb = np.asarray(la["points"]), np.asarray(lb["points"])
                da = pa[-1] - pa[0]
                if float(np.dot(da, pb[-1] - pb[0])) <= 0.0:
                    continue
                if float(np.dot(pb[0] - pa[0], da)) ** 2 > 0.25 * float(np.dot(da, da)) or \
                        abs(float(np.linalg.norm(da)) - float(np.linalg.norm(pb[-1] - pb[0]))) > 0.5:
                    continue                         # side by side only (roads split where a pocket starts)
                cross = da[0] * (pb[0] - pa[0])[1] - da[1] * (pb[0] - pa[0])[0]
                rel_from.append(a)
                rel_to.append(b)
                rel_type.append(int(LaneRelation.LEFT_NEIGHBOR if cross > 0 else LaneRelation.RIGHT_NEIGHBOR))
    for ks in by_road.values():                      # the other way: lanes next to the centre line
        for a in ks:
            for b in ks:
                la, lb = lanes[a], lanes[b]
                if int(la["index"]) != 0 or int(lb["index"]) != 0:
                    continue
                pa, pb = np.asarray(la["points"]), np.asarray(lb["points"])
                da = pa[-1] - pa[0]
                if float(np.dot(da, pb[-1] - pb[0])) >= 0.0:
                    continue
                n = float(np.linalg.norm(da))
                b0, b1 = (float(np.dot(q - pa[0], da)) / n for q in (pb[0], pb[-1]))
                if min(n, b0) - max(0.0, b1) < 0.8 * min(n, b0 - b1):
                    continue                         # side by side only (stop lines may differ)
                if float(np.min(np.linalg.norm(pb - pa[len(pa) // 2], axis=1))) > \
                        0.6 * (float(la["width"]) + float(lb["width"])):
                    continue                         # not across a median
                rel_from.append(a)
                rel_to.append(b)
                rel_type.append(int(LaneRelation.OPPOSITE))
    m = LaneMap(lane_id=np.array([int(ln["id"]) for ln in lanes], dtype=np.int64),
                speed_limit=np.array([float(ln["speed_limit"]) for ln in lanes]),
                point_lane=np.concatenate(cols["point_lane"]).astype(np.int64),
                **{k: np.concatenate(v).astype(float) for k, v in cols.items() if k != "point_lane"},
                relation_from=np.array(rel_from, dtype=np.int64), relation_to=np.array(rel_to, dtype=np.int64),
                relation_type=np.array(rel_type, dtype=np.int8))
    m.validate()
    return m
