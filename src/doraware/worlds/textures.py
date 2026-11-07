"""Photo textures for generated worlds (``data/textures.yaml``): CC0 PBR maps from Poly
Haven, downloaded on request (``doraware world textures``) into
``$DORAWARE_CACHE_DIR/textures/<id>/`` (``albedo.jpg``, ``normal.jpg`` (OpenGL convention),
``rough.jpg``) and offered to the GUI with the world (``frame.world_request``). Nothing is
downloaded otherwise, and nothing goes into the repository; without them the GUI draws
its procedural surfaces.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional

import yaml

from doraware.core.config import REPO_ROOT
from doraware.worlds.registry import cache_dir

DEFINITION = REPO_ROOT / "data" / "textures.yaml"
API = "https://api.polyhaven.com"
MAPS = {"albedo": "Diffuse", "normal": "nor_gl", "rough": "Rough"}     # our name -> Poly Haven map


def definition() -> dict:
    return yaml.safe_load(DEFINITION.read_text(encoding="utf-8"))


def texture_dir(tex_id: str, root: Optional[Path] = None) -> Path:
    return Path(root or cache_dir()) / "textures" / tex_id


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "doraware (https://github.com/)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def fetch(root: Optional[Path] = None, log: Callable[[str], None] = print,
          get: Callable[[str], bytes] = _get) -> int:
    """Download the textures not in the cache yet (``get``: the HTTP getter, for tests);
    returns how many were downloaded."""
    d = definition()
    res = str(d.get("resolution", "1k"))
    n = 0
    for role, spec in d["textures"].items():
        out = texture_dir(spec["id"], root)
        if all((out / f"{k}.jpg").is_file() for k in MAPS) and (out / "info.json").is_file():
            continue
        files = json.loads(get(f"{API}/files/{spec['id']}"))
        info = json.loads(get(f"{API}/info/{spec['id']}"))
        out.mkdir(parents=True, exist_ok=True)
        for ours, theirs in MAPS.items():
            (out / f"{ours}.jpg").write_bytes(get(files[theirs][res]["jpg"]["url"]))
        (out / "info.json").write_text(json.dumps({"id": spec["id"], "name": info.get("name", spec["id"]),
                                                   "authors": sorted(info.get("authors", {})),
                                                   "license": "CC0", "source": f"https://polyhaven.com/a/{spec['id']}"},
                                                  indent=1), encoding="utf-8")
        log(f"  {role}: {spec['id']} ({', '.join(sorted(info.get('authors', {})))}, CC0)")
        n += 1
    return n


def available(root: Optional[Path] = None) -> Dict[str, dict]:
    """The downloaded textures by role: {role: {"albedo", "normal", "rough": absolute paths,
    "scale": metres per tile}} (roles whose maps are all there)."""
    out = {}
    for role, spec in definition()["textures"].items():
        d = texture_dir(spec["id"], root)
        if all((d / f"{k}.jpg").is_file() for k in MAPS):
            out[role] = {**{k: str((d / f"{k}.jpg").resolve()) for k in MAPS}, "scale": float(spec.get("scale", 2.0))}
    return out
