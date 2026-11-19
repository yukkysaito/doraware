"""Photo textures and street prop models for generated worlds (``data/textures.yaml``): CC0
assets from Poly Haven, downloaded on request (``doraware world assets``) into
``$DORAWARE_CACHE_DIR/textures/<id>/`` (``albedo.jpg``, ``normal.jpg`` (OpenGL convention),
``rough.jpg``) and ``$DORAWARE_CACHE_DIR/models/<id>/`` (a glTF with its buffers and 1k
textures), and offered to the GUI with the world (``frame.world_request``). Nothing is
downloaded otherwise, and nothing goes into the repository; without them the GUI draws
its procedural surfaces and simple props.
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
    """Download the textures not in the cache yet, or there at another resolution (``get``: the
    HTTP getter, for tests);
    returns how many were downloaded."""
    d = definition()
    res = str(d.get("resolution", "1k"))
    n = 0
    for role, spec in d["textures"].items():
        out = texture_dir(spec["id"], root)
        if all((out / f"{k}.jpg").is_file() for k in MAPS) and (out / "info.json").is_file() \
                and json.loads((out / "info.json").read_text(encoding="utf-8")).get("resolution", "1k") == res:
            continue                                 # (in the cache at this resolution)
        files = json.loads(get(f"{API}/files/{spec['id']}"))
        info = json.loads(get(f"{API}/info/{spec['id']}"))
        out.mkdir(parents=True, exist_ok=True)
        for ours, theirs in MAPS.items():
            (out / f"{ours}.jpg").write_bytes(get(files[theirs][res]["jpg"]["url"]))
        (out / "info.json").write_text(json.dumps({"id": spec["id"], "name": info.get("name", spec["id"]),
                                                   "authors": sorted(info.get("authors", {})),
                                                   "license": "CC0", "source": f"https://polyhaven.com/a/{spec['id']}",
                                                   "resolution": res},
                                                  indent=1), encoding="utf-8")
        log(f"  {role}: {spec['id']} ({', '.join(sorted(info.get('authors', {})))}, CC0)")
        n += 1
    return n


def model_dir(model_id: str, root: Optional[Path] = None) -> Path:
    return Path(root or cache_dir()) / "models" / model_id


def fetch_models(root: Optional[Path] = None, log: Callable[[str], None] = print,
                 get: Callable[[str], bytes] = _get) -> int:
    """Download the listed models not in the cache yet (the glTF and every file it
    includes); returns how many were downloaded."""
    d = definition()
    res = str(d.get("model_resolution", "1k"))   # (the props are small on screen)
    n = 0
    for role, spec in (d.get("models") or {}).items():
        mid = spec["id"]
        out = model_dir(mid, root)
        if (out / "info.json").is_file():
            continue
        files = json.loads(get(f"{API}/files/{mid}"))
        info = json.loads(get(f"{API}/info/{mid}"))
        g = files["gltf"][res]["gltf"]
        tmp = out.with_name(out.name + ".part")
        tmp.mkdir(parents=True, exist_ok=True)
        (tmp / "model.gltf").write_bytes(get(g["url"]))
        for rel, f in (g.get("include") or {}).items():
            p = tmp / rel
            if ".." in Path(rel).parts:
                raise ValueError(f"model {mid}: unexpected path {rel!r}")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(get(f["url"]))
        (tmp / "info.json").write_text(json.dumps({"id": mid, "name": info.get("name", mid),
                                                   "authors": sorted(info.get("authors", {})), "license": "CC0",
                                                   "source": f"https://polyhaven.com/a/{mid}"}, indent=1),
                                       encoding="utf-8")
        tmp.rename(out)
        log(f"  {role}: {mid} ({', '.join(sorted(info.get('authors', {})))}, CC0)")
        n += 1
    return n


VEHICLE_KINDS = ("sedan", "taxi", "kei", "minivan", "suv", "van", "truck", "kei_truck", "bus")
VEHICLE_SCRIPT = REPO_ROOT / "tools" / "blender" / "make_vehicles.py"
FACADE_KINDS = ("window_0", "window_1", "window_2", "window_3", "shop", "shop_classic",
                "window_0_balcony", "window_0_parapet", "window_0_box", "window_1_louver", "window_2_fins",
                "shop_shutter", "window_3_balustrade", "window_3_arch")
FACADE_SCRIPT = REPO_ROOT / "tools" / "blender" / "make_facades.py"
PROP_KINDS = ("street_light", "banner", "bollard", "entrance", "house_door")
PROP_SCRIPT = REPO_ROOT / "tools" / "blender" / "make_props.py"


def vehicles_dir(root: Optional[Path] = None) -> Path:
    return Path(root or cache_dir()) / "models" / "vehicles"


def facades_dir(root: Optional[Path] = None) -> Path:
    return Path(root or cache_dir()) / "models" / "facades"


def props_dir(root: Optional[Path] = None) -> Path:
    return Path(root or cache_dir()) / "models" / "props"


def _build_blender(script: Path, kinds, out: Path, what: str, without: str, log, blender: str, run) -> int:
    """Build ``kinds`` with a Blender script (headless) into ``out`` if Blender is installed and
    they are missing or were built by another version of the script; returns how many were
    built (0 without Blender)."""
    import hashlib
    import shutil
    import subprocess
    digest = hashlib.sha256(script.read_bytes()).hexdigest()[:16]
    stamp = out / "script.sha"
    current = stamp.is_file() and stamp.read_text().strip() == digest
    missing = [k for k in kinds if not current or not (out / f"{k}.glb").is_file()]
    if not missing:
        return 0
    exe = shutil.which(blender)
    if exe is None:
        log(f"  {what}: Blender not found, {without}")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    (run or subprocess.run)([exe, "--background", "--python", str(script), "--", str(out), *missing],
                            check=True, capture_output=True)
    stamp.write_text(digest + "\n")
    log(f"  {what}: {', '.join(missing)} built with Blender")
    return len(missing)


def build_vehicles(root: Optional[Path] = None, log: Callable[[str], None] = print, blender: str = "blender",
                   run=None) -> int:
    """Build the passenger car models (tools/blender/make_vehicles.py, in Blender, headless)
    into the cache if Blender is installed and they are missing or were built by another
    version of the script; returns how many were built (0 without Blender)."""
    return _build_blender(VEHICLE_SCRIPT, VEHICLE_KINDS, vehicles_dir(root), "vehicles",
                          "the GUI keeps its generated car bodies", log, blender, run)


VEHICLE_MODELS = REPO_ROOT / "data" / "vehicles.yaml"
ADAPT_SCRIPT = REPO_ROOT / "tools" / "blender" / "adapt_vehicles.py"


def vehicles_cc_dir(root: Optional[Path] = None) -> Path:
    return Path(root or cache_dir()) / "models" / "vehicles_cc"


def fetch_vehicle_models(root: Optional[Path] = None, log: Callable[[str], None] = print, blender: str = "blender",
                         run=None, get: Callable[[str], bytes] = None) -> int:
    """Download the realistic vehicle models of ``data/vehicles.yaml`` (CC-BY) into the cache and
    adapt them to the GUI's car model contract (tools/blender/adapt_vehicles.py, in Blender,
    headless) into ``models/vehicles_cc/<kind>.glb``, with a CREDITS.txt; again only when they are
    missing or the script or the list changed. Returns how many were built (0 without Blender:
    the GUI keeps the generated models)."""
    import hashlib
    import shutil
    import subprocess
    from doraware.simulation.traffic.model import VEHICLE_TYPES
    spec = yaml.safe_load(VEHICLE_MODELS.read_text(encoding="utf-8"))
    out = vehicles_cc_dir(root)
    digest = hashlib.sha256(ADAPT_SCRIPT.read_bytes() + VEHICLE_MODELS.read_bytes()).hexdigest()[:16]
    stamp = out / "script.sha"
    kinds = list(spec["models"])
    if stamp.is_file() and stamp.read_text().strip() == digest and all((out / f"{k}.glb").is_file() for k in kinds):
        return 0
    exe = shutil.which(blender)
    if exe is None:
        log("  vehicle models: Blender not found, the GUI keeps its generated cars")
        return 0
    dl = Path(root or cache_dir()) / "downloads" / "vehicles"
    dl.mkdir(parents=True, exist_ok=True)
    dims = {t[0]: (t[2], t[3]) for t in VEHICLE_TYPES}
    jobs, credits = {}, []
    for kind, m in spec["models"].items():
        f = dl / (m["uid"].split("/")[-1] + ".glb")
        if not f.is_file():
            tmp = f.with_suffix(".part")
            tmp.write_bytes((get or _get)(f"{spec['source']}/{m['uid']}.glb"))
            tmp.rename(f)
        jobs[kind] = {**{k: v for k, v in m.items() if k not in ("uid", "title", "author")}, "file": str(f),
                      "length": dims[kind][0], "width": dims[kind][1]}
        sid = m["uid"].split("/")[-1]
        credits.append(f'{kind}: This work is based on "{m["title"]}" (https://sketchfab.com/3d-models/{sid}) by '
                       f'{m["author"]} (https://sketchfab.com/{m["author"]}) licensed under CC-BY-4.0 '
                       f'(http://creativecommons.org/licenses/by/4.0/); adapted (scaled, re-centred, wheels and '
                       f'lamps regrouped, badges removed) by doraware.')
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    (run or subprocess.run)([exe, "--background", "--python", str(ADAPT_SCRIPT), "--", str(out / "spec.json"),
                             str(out)], check=True, capture_output=True)
    (out / "CREDITS.txt").write_text("\n".join(credits) + "\n", encoding="utf-8")
    stamp.write_text(digest + "\n")
    log(f"  vehicle models: {', '.join(kinds)} downloaded and adapted (CC-BY 4.0, see CREDITS.txt)")
    return len(kinds)


PEOPLE = REPO_ROOT / "data" / "people.yaml"
PEOPLE_SCRIPT = REPO_ROOT / "tools" / "blender" / "adapt_people.py"


def people_dir(root: Optional[Path] = None) -> Path:
    return Path(root or cache_dir()) / "models" / "people"


def person_name(avatar: str) -> str:
    """``Adults/Female_Adult_01`` -> ``female_adult_01``."""
    return avatar.split("/")[-1].lower()


def fetch_people(root: Optional[Path] = None, log: Callable[[str], None] = print, blender: str = "blender",
                 run=None, get: Callable[[str], bytes] = None) -> int:
    """Download the people of ``data/people.yaml`` (Microsoft Rocketbox avatars and clips, MIT) and
    adapt them for the GUI (tools/blender/adapt_people.py, in Blender, headless) into
    ``models/people/<name>.glb``; the large source textures are deleted afterwards. Again only when
    one is missing or the script or the list changed. Returns how many were built (0 without
    Blender: the GUI keeps its generated people)."""
    import hashlib
    import shutil
    import subprocess
    spec = yaml.safe_load(PEOPLE.read_text(encoding="utf-8"))
    out = people_dir(root)
    digest = hashlib.sha256(PEOPLE_SCRIPT.read_bytes() + PEOPLE.read_bytes()).hexdigest()[:16]
    stamp = out / "script.sha"
    names = {a: person_name(a) for a in spec["avatars"]}
    if stamp.is_file() and stamp.read_text().strip() == digest and all((out / f"{n}.glb").is_file()
                                                                       for n in names.values()):
        return 0
    exe = shutil.which(blender)
    if exe is None:
        log("  people: Blender not found, the GUI keeps its generated people")
        return 0
    fetch_ = get or _get
    files = [x["path"] for x in json.loads(fetch_(spec["tree"]))["tree"]]
    dl = Path(root or cache_dir()) / "downloads" / "rocketbox"

    def download(path: str) -> Path:
        f = dl / path
        if not f.is_file():
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(f.suffix + ".part")
            tmp.write_bytes(fetch_(f"{spec['repo']}/{path}"))
            tmp.rename(f)
        return f
    anims = {sex: {role: str(download(f"Assets/Animations/{clip}.max.fbx")) for role, clip in clips.items()}
             for sex, clips in spec["animations"].items()}
    jobs = {}
    for avatar, sex in spec["avatars"].items():
        base = f"Assets/Avatars/{avatar}"
        fbx = download(f"{base}/Export/{avatar.split('/')[-1]}.fbx")
        for path in files:
            if path.startswith(f"{base}/Textures/") and path.endswith("_color.tga"):
                download(path)
        jobs[names[avatar]] = {"fbx": str(fbx), "textures": str(dl / base / "Textures"), "anims": anims[sex]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec.json").write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    (run or subprocess.run)([exe, "--background", "--python", str(PEOPLE_SCRIPT), "--", str(out / "spec.json"),
                             str(out)], check=True, capture_output=True)
    for avatar in spec["avatars"]:                     # the 12 MB source textures are not needed any more
        shutil.rmtree(dl / f"Assets/Avatars/{avatar}/Textures", ignore_errors=True)
    meta = {names[a]: {"sex": sex, "child": a.startswith("Children/")} for a, sex in spec["avatars"].items()}
    (out / "people.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (out / "CREDITS.txt").write_text(
        "Microsoft Rocketbox avatars and animations (https://github.com/microsoft/Microsoft-Rocketbox), "
        "MIT License, Copyright (c) 2020 Microsoft; adapted (animations baked on, textures scaled) by doraware.\n",
        encoding="utf-8")
    stamp.write_text(digest + "\n")
    log(f"  people: {len(jobs)} Rocketbox avatars downloaded and adapted (MIT, see CREDITS.txt)")
    return len(jobs)


def build_facades(root: Optional[Path] = None, log: Callable[[str], None] = print, blender: str = "blender",
                  run=None) -> int:
    """Build the facade trims of the generated town (tools/blender/make_facades.py) as
    ``build_vehicles`` does; without them the GUI draws the windows by the shader only."""
    return _build_blender(FACADE_SCRIPT, FACADE_KINDS, facades_dir(root), "facades",
                          "the GUI draws windows without trims", log, blender, run)


def build_props(root: Optional[Path] = None, log: Callable[[str], None] = print, blender: str = "blender",
                run=None) -> int:
    """Build the town's street lights, banners, bollards, entrances and house doors
    (tools/blender/make_props.py) as
    ``build_vehicles`` does; without them the GUI draws simple street lights and bollards."""
    return _build_blender(PROP_SCRIPT, PROP_KINDS, props_dir(root), "props",
                          "the GUI draws simple street lights and bollards", log, blender, run)


def models(root: Optional[Path] = None) -> Dict[str, dict]:
    """The downloaded models by role: {role: {"path": the glTF (absolute), "centre": the node
    put at the origin, "exclude": name parts of nodes left out}}."""
    out = {}
    for role, spec in (definition().get("models") or {}).items():
        d = model_dir(spec["id"], root)
        if (d / "info.json").is_file() and (d / "model.gltf").is_file():
            out[role] = {"path": str((d / "model.gltf").resolve()), "centre": str(spec.get("centre", "")),
                         "exclude": [str(x) for x in spec.get("exclude", [])]}
    for kind in VEHICLE_KINDS:                         # the downloaded models, else the ones built with Blender
        p = vehicles_cc_dir(root) / f"{kind}.glb"
        if not p.is_file():
            p = vehicles_dir(root) / f"{kind}.glb"
        if p.is_file():
            out[f"car_{kind}"] = {"path": str(p.resolve()), "centre": "", "exclude": []}
    meta = people_dir(root) / "people.json"            # the downloaded people (Rocketbox)
    if meta.is_file():
        for name, m in json.loads(meta.read_text(encoding="utf-8")).items():
            p = people_dir(root) / f"{name}.glb"
            if p.is_file():
                out[f"person_{name}"] = {"path": str(p.resolve()), "centre": "", "exclude": [],
                                         "sex": m["sex"], "child": bool(m["child"])}
    for kind in FACADE_KINDS:                          # the facade trims built with Blender
        p = facades_dir(root) / f"{kind}.glb"
        if p.is_file():
            out[f"facade_{kind}"] = {"path": str(p.resolve()), "centre": "", "exclude": []}
    for kind in PROP_KINDS:                            # the street props built with Blender
        p = props_dir(root) / f"{kind}.glb"
        if p.is_file():
            out[kind] = {"path": str(p.resolve()), "centre": "", "exclude": []}
    return out


def available(root: Optional[Path] = None) -> Dict[str, dict]:
    """The downloaded textures by role: {role: {"albedo", "normal", "rough": absolute paths,
    "scale": metres per tile}} (roles whose maps are all there)."""
    out = {}
    for role, spec in definition()["textures"].items():
        d = texture_dir(spec["id"], root)
        if all((d / f"{k}.jpg").is_file() for k in MAPS):
            out[role] = {**{k: str((d / f"{k}.jpg").resolve()) for k in MAPS}, "scale": float(spec.get("scale", 2.0))}
    return out
