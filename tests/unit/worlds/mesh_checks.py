"""Mesh checks shared by the world tests (unit: the fixture world; integration: the
prepared real worlds): triangles of a GLB, and surfaces lying on each other."""
import struct

import numpy as np
import shapely

from doraware.worlds.gltf import read_glb_json

_TYPES = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def glb_triangles(path, keep=lambda mesh, material: True) -> np.ndarray:
    """Upward triangles (map frame, (n, 3, 3)) of the GLB's meshes for which
    ``keep(mesh name, material name)``."""
    data = path.read_bytes()
    doc = read_glb_json(path)
    binary = data[20 + struct.unpack_from("<I", data, 12)[0] + 8:]

    def acc(i):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        n = a["count"] * _WIDTH[a["type"]]
        off = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(binary, _TYPES[a["componentType"]], n, off).reshape(a["count"], -1)
    out = []
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            mat = doc["materials"][prim["material"]]["name"] if "material" in prim else ""
            if keep(mesh.get("name", ""), mat):
                out.append(acc(prim["attributes"]["POSITION"]).astype(float)[acc(prim["indices"]).reshape(-1, 3)])
    if not out:
        return np.zeros((0, 3, 3))
    g = np.concatenate(out)
    up = np.cross(g[:, 1] - g[:, 0], g[:, 2] - g[:, 0])[:, 1] > 1e-9        # upward in Godot (+Y)
    return g[up][:, :, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])                # Godot -> map (x, y, z)


def lying_on(lower: np.ndarray, upper: np.ndarray, limit: float) -> float:
    """Area [m2] where a triangle of ``upper`` overlaps one of ``lower`` in plan and comes
    within ``limit`` of it (above or below) somewhere there: surfaces that cross or flicker.
    (Both are planar on the overlap, so their height difference is linear on it.)"""
    if not len(lower) or not len(upper):
        return 0.0

    def planes(t):
        a = np.concatenate([t[:, :, :2], np.ones((len(t), 3, 1))], axis=2)
        return np.linalg.solve(a, t[:, :, 2:3])[:, :, 0]
    pl, pu = planes(lower), planes(upper)
    tl, tu = shapely.polygons(lower[:, :, :2]), shapely.polygons(upper[:, :, :2])
    iu, il = shapely.STRtree(tl).query(tu, predicate="intersects")
    inter = shapely.intersection(tu[iu], tl[il])
    area = shapely.area(inter)
    bad = 0.0
    for k in np.flatnonzero(area > 1e-6):
        c = shapely.get_coordinates(inter[k])
        gap = (c @ pu[iu[k], :2] + pu[iu[k], 2]) - (c @ pl[il[k], :2] + pl[il[k], 2])
        if gap.min() <= limit and gap.max() >= -limit:
            bad += area[k]
    return float(bad)
