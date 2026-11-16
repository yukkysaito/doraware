"""Minimal glTF 2.0 binary (GLB) writer for static, textured triangle meshes.

Only what world layers need: one node per mesh, triangle primitives with
POSITION / NORMAL / optional TEXCOORD_0 and uint32 indices, and metallic-
roughness materials with an optional embedded JPEG / PNG base colour texture.
Coordinates are written as given (glTF: +Y up, metres, right handed; the same
axes as Godot, so world layers are written in the Godot frame).
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

_FLOAT, _UINT = 5126, 5125
_ARRAY_BUFFER, _ELEMENT_ARRAY_BUFFER = 34962, 34963


@dataclass
class Material:
    name: str
    color: Tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0)
    roughness: float = 0.9
    metallic: float = 0.0
    image: Optional[bytes] = None            # encoded JPEG / PNG
    image_mime: str = "image/jpeg"
    double_sided: bool = False


@dataclass
class Primitive:
    positions: np.ndarray                    # (n, 3) float
    indices: np.ndarray                      # (m,) int, triangles
    material: int                            # index into GlbWriter.materials
    normals: Optional[np.ndarray] = None     # (n, 3); computed (flat per triangle) if None
    uvs: Optional[np.ndarray] = None         # (n, 2)


@dataclass
class Mesh:
    name: str
    primitives: List[Primitive] = field(default_factory=list)


def flat_normals(positions: np.ndarray, indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unshared vertices with per-triangle normals (crisp edges for buildings).
    Returns (positions, normals) of ``len(indices)`` vertices; indices become 0..n-1."""
    tri = positions[indices.reshape(-1, 3)]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(norm > 1e-12, n / np.maximum(norm, 1e-12), np.array([0.0, 1.0, 0.0]))
    return tri.reshape(-1, 3), np.repeat(n, 3, axis=0)


class GlbWriter:
    def __init__(self, generator: str = "doraware"):
        self.generator = generator
        self.materials: List[Material] = []
        self.meshes: List[Mesh] = []

    def add_material(self, material: Material) -> int:
        self.materials.append(material)
        return len(self.materials) - 1

    def add_mesh(self, mesh: Mesh) -> None:
        if mesh.primitives:
            self.meshes.append(mesh)

    def write(self, path: Path, extras: Optional[dict] = None) -> int:
        """Write the GLB; returns its size in bytes."""
        buf = bytearray()
        views, accessors = [], []

        def view(data: bytes, target: Optional[int] = None) -> int:
            while len(buf) % 4:
                buf.append(0)
            views.append({"buffer": 0, "byteOffset": len(buf), "byteLength": len(data),
                          **({"target": target} if target else {})})
            buf.extend(data)
            return len(views) - 1

        def accessor(arr: np.ndarray, kind: str, target: int, minmax: bool = False) -> int:
            comp = _UINT if arr.dtype == np.uint32 else _FLOAT
            acc = {"bufferView": view(arr.tobytes(), target), "componentType": comp, "count": int(len(arr)),
                   "type": kind}
            if minmax:
                acc["min"] = [float(v) for v in arr.min(axis=0)]
                acc["max"] = [float(v) for v in arr.max(axis=0)]
            accessors.append(acc)
            return len(accessors) - 1

        images, textures, materials = [], [], []
        for m in self.materials:
            pbr = {"baseColorFactor": list(m.color), "metallicFactor": m.metallic, "roughnessFactor": m.roughness}
            if m.image is not None:
                images.append({"bufferView": view(m.image), "mimeType": m.image_mime})
                textures.append({"source": len(images) - 1, "sampler": 0})
                pbr["baseColorTexture"] = {"index": len(textures) - 1}
            materials.append({"name": m.name, "pbrMetallicRoughness": pbr, "doubleSided": m.double_sided})

        meshes, nodes = [], []
        for mesh in self.meshes:
            prims = []
            for p in mesh.primitives:
                pos = np.ascontiguousarray(p.positions, dtype=np.float32)
                idx = np.ascontiguousarray(p.indices, dtype=np.uint32)
                if len(idx) == 0:
                    continue
                if len(idx) % 3 or idx.max() >= len(pos):
                    raise ValueError(f"mesh {mesh.name!r}: invalid triangle indices")
                nrm = p.normals
                if nrm is None:
                    raise ValueError(f"mesh {mesh.name!r}: normals are required (use flat_normals)")
                attrs = {"POSITION": accessor(pos, "VEC3", _ARRAY_BUFFER, minmax=True),
                         "NORMAL": accessor(np.ascontiguousarray(nrm, dtype=np.float32), "VEC3", _ARRAY_BUFFER)}
                if p.uvs is not None:
                    attrs["TEXCOORD_0"] = accessor(np.ascontiguousarray(p.uvs, dtype=np.float32), "VEC2",
                                                   _ARRAY_BUFFER)
                prims.append({"attributes": attrs, "indices": accessor(idx, "SCALAR", _ELEMENT_ARRAY_BUFFER),
                              "material": int(p.material)})
            if prims:
                meshes.append({"name": mesh.name, "primitives": prims})
                nodes.append({"name": mesh.name, "mesh": len(meshes) - 1})

        doc = {"asset": {"version": "2.0", "generator": self.generator, **({"extras": extras} if extras else {})},
               "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes, "meshes": meshes,
               "materials": materials, "accessors": accessors, "bufferViews": views,
               "buffers": [{"byteLength": len(buf)}]}
        if images:
            doc.update(images=images, textures=textures,
                       samplers=[{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}])
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        while len(buf) % 4:
            buf.append(0)
        total = 12 + 8 + len(js) + 8 + len(buf)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, total))
            f.write(struct.pack("<I4s", len(js), b"JSON") + js)
            f.write(struct.pack("<I4s", len(buf), b"BIN\x00") + bytes(buf))
        return total


def read_glb_json(path: Path) -> dict:
    """The JSON chunk of a GLB (tests, inspection)."""
    data = Path(path).read_bytes()
    magic, version, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"{path}: not a glTF 2.0 binary")
    length, kind = struct.unpack_from("<I4s", data, 12)
    if kind != b"JSON":
        raise ValueError(f"{path}: first chunk is not JSON")
    return json.loads(data[20:20 + length])


def read_glb_meshes(path: Path) -> List[Tuple[np.ndarray, np.ndarray]]:
    """The triangles of a GLB as (positions (n, 3), triangle indices (m, 3)) per primitive, each
    in the file's frame with its node's translation / matrix applied (for exporting a world's
    geometry, e.g. to a LiDAR simulator; not a general glTF reader: no node hierarchy)."""
    data = Path(path).read_bytes()
    js = read_glb_json(path)
    length, _ = struct.unpack_from("<I4s", data, 12)
    at = 20 + length
    blen, kind = struct.unpack_from("<I4s", data, at)
    if kind != b"BIN\x00":
        raise ValueError(f"{path}: second chunk is not BIN")
    binc = data[at + 8:at + 8 + blen]
    sizes = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    types = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}

    def accessor(i):
        a = js["accessors"][i]
        v = js["bufferViews"][a["bufferView"]]
        n = sizes[a["type"]]
        arr = np.frombuffer(binc, dtype=types[a["componentType"]], count=a["count"] * n,
                            offset=v.get("byteOffset", 0) + a.get("byteOffset", 0))
        return arr.reshape(a["count"], n) if n > 1 else arr

    out = []
    for node in js.get("nodes", []):
        if "mesh" not in node:
            continue
        m = np.eye(4)
        if "matrix" in node:
            m = np.array(node["matrix"], dtype=float).reshape(4, 4).T
        if "translation" in node:
            m[:3, 3] = node["translation"]
        for prim in js["meshes"][node["mesh"]]["primitives"]:
            p = accessor(prim["attributes"]["POSITION"]).astype(float)
            idx = accessor(prim["indices"]).astype(np.int64).reshape(-1, 3)
            out.append(((np.c_[p, np.ones(len(p))] @ m.T)[:, :3], idx))
    return out


def concat(prims: Sequence[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]):
    """Merge (positions, indices, normals, uvs) parts into one, offsetting indices."""
    pos, idx, nrm, uvs, off = [], [], [], [], 0
    for p, i, n, u in prims:
        pos.append(p)
        idx.append(np.asarray(i, dtype=np.int64) + off)
        nrm.append(n)
        uvs.append(u)
        off += len(p)
    has_uv = all(u is not None for u in uvs)
    return (np.concatenate(pos), np.concatenate(idx).astype(np.uint32), np.concatenate(nrm),
            np.concatenate(uvs) if has_uv and uvs else None)
