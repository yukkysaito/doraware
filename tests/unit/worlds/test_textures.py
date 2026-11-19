"""Photo textures (worlds/textures.py): fetched into the cache from the listed CC0
sources (here a fake getter: no network in tests), offered by role when complete."""
import json
from pathlib import Path

from doraware.worlds import textures


def test_fetch_downloads_each_map_once_and_available_lists_complete_roles(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        if url.startswith(textures.API + "/files/"):
            tid = url.rsplit("/", 1)[1]
            return json.dumps({m: {r: {"jpg": {"url": f"https://dl.example/{tid}/{m}_{r}.jpg"}} for r in ("1k", "2k")}
                               for m in textures.MAPS.values()}).encode()
        if url.startswith(textures.API + "/info/"):
            return json.dumps({"name": "N", "authors": {"Someone": "All"}}).encode()
        return b"\xff\xd8jpeg"
    roles = textures.definition()["textures"]
    res = textures.definition()["resolution"]
    assert textures.available(tmp_path) == {}
    assert textures.fetch(tmp_path, log=lambda s: None, get=get) == len(roles)
    n = len(calls)
    assert textures.fetch(tmp_path, log=lambda s: None, get=get) == 0 and len(calls) == n     # cached
    av = textures.available(tmp_path)
    assert set(av) == set(roles)
    for role, spec in roles.items():
        d = textures.texture_dir(spec["id"], tmp_path)
        assert {p.name for p in d.iterdir()} == {"albedo.jpg", "normal.jpg", "rough.jpg", "info.json"}
        info = json.loads((d / "info.json").read_text())
        assert info["license"] == "CC0" and info["authors"] == ["Someone"]
        assert av[role]["albedo"].endswith("albedo.jpg") and av[role]["scale"] > 0
    assert all(c.endswith(f"_{res}.jpg") for c in calls if c.startswith("https://dl.example/"))
    brick = textures.texture_dir(roles["brick"]["id"], tmp_path) / "info.json"     # at another resolution: again
    brick.write_text(json.dumps({**json.loads(brick.read_text()), "resolution": "0k"}))
    assert textures.fetch(tmp_path, log=lambda s: None, get=get) == 1
    assert json.loads(brick.read_text())["resolution"] == res
    (textures.texture_dir(roles["brick"]["id"], tmp_path) / "rough.jpg").unlink()
    assert "brick" not in textures.available(tmp_path)                 # incomplete: not offered


def test_models_are_fetched_with_their_files_and_offered_with_variant_filters(tmp_path):
    def get(url):
        if url.startswith(textures.API + "/files/"):
            mid = url.rsplit("/", 1)[1]
            return json.dumps({"gltf": {"1k": {"gltf": {"url": f"https://dl.example/{mid}.gltf", "include": {
                f"{mid}.bin": {"url": "https://dl.example/b"}, "textures/a.jpg": {"url": "https://dl.example/t"}}}}}}).encode()
        if url.startswith(textures.API + "/info/"):
            return json.dumps({"name": "N", "authors": {"Someone": "All"}}).encode()
        return b"data"
    spec = textures.definition()["models"]
    assert textures.models(tmp_path) == {}
    assert textures.fetch_models(tmp_path, log=lambda s: None, get=get) == len(spec)
    assert textures.fetch_models(tmp_path, log=lambda s: None, get=get) == 0
    m = textures.models(tmp_path)
    assert set(m) == set(spec)
    for role, s in spec.items():
        d = textures.model_dir(s["id"], tmp_path)
        assert (d / "model.gltf").is_file() and (d / f"{s['id']}.bin").is_file() and (d / "textures" / "a.jpg").is_file()
        assert json.loads((d / "info.json").read_text())["license"] == "CC0"
        assert m[role]["centre"] == s["centre"] and m[role]["exclude"] == s["exclude"]


def test_car_models_are_built_with_blender_once_per_script_version(tmp_path, monkeypatch):
    runs = []

    def run(cmd, **kw):
        runs.append(cmd)
        out = cmd[cmd.index("--") + 1]
        for kind in cmd[cmd.index("--") + 2:]:
            (Path(out) / f"{kind}.glb").write_bytes(b"glb")
    log = []
    monkeypatch.setattr("shutil.which", lambda exe: None)
    assert textures.build_vehicles(tmp_path, log=log.append, run=run) == 0 and not runs
    assert "Blender not found" in log[-1]                              # no Blender: generated bodies stay
    monkeypatch.setattr("shutil.which", lambda exe: "/usr/bin/blender")
    assert textures.build_vehicles(tmp_path, log=log.append, run=run) == len(textures.VEHICLE_KINDS)
    assert runs[0][:4] == ["/usr/bin/blender", "--background", "--python", str(textures.VEHICLE_SCRIPT)]
    assert textures.build_vehicles(tmp_path, log=log.append, run=run) == 0 and len(runs) == 1     # cached
    cars = {r: m for r, m in textures.models(tmp_path).items() if r.startswith("car_")}
    assert set(cars) == {f"car_{k}" for k in textures.VEHICLE_KINDS}
    assert all(m["path"].endswith(".glb") for m in cars.values())
    (textures.vehicles_dir(tmp_path) / "script.sha").write_text("older\n")
    assert textures.build_vehicles(tmp_path, log=log.append, run=run) == len(textures.VEHICLE_KINDS)  # rebuilt


def test_downloaded_vehicle_models_are_adapted_once_and_preferred_with_their_credits(tmp_path, monkeypatch):
    """data/vehicles.yaml: CC-BY models downloaded once, adapted by tools/blender/adapt_vehicles.py with
    the traffic's sizes, credited in CREDITS.txt, and offered before the generated models."""
    import yaml
    from doraware.simulation.traffic.model import VEHICLE_TYPES
    spec = yaml.safe_load(textures.VEHICLE_MODELS.read_text())
    assert spec["licence"] == "CC-BY-4.0" and spec["source"].startswith("https://")
    urls, runs = [], []

    def get(url):
        urls.append(url)
        return b"glTF"

    def run(cmd, **kw):
        runs.append(cmd)
        jobs = json.loads(Path(cmd[cmd.index("--") + 1]).read_text())
        for kind in jobs:
            (Path(cmd[cmd.index("--") + 2]) / f"{kind}.glb").write_bytes(b"glb")
    monkeypatch.setattr("shutil.which", lambda exe: None)
    assert textures.fetch_vehicle_models(tmp_path, log=[].append, run=run, get=get) == 0 and not urls
    monkeypatch.setattr("shutil.which", lambda exe: "/usr/bin/blender")
    assert textures.fetch_vehicle_models(tmp_path, log=[].append, run=run, get=get) == len(spec["models"])
    assert len(urls) == len({m["uid"] for m in spec["models"].values()})        # a pack downloaded once
    assert runs[0][3] == str(textures.ADAPT_SCRIPT)
    jobs = json.loads((textures.vehicles_cc_dir(tmp_path) / "spec.json").read_text())
    dims = {t[0]: (t[2], t[3]) for t in VEHICLE_TYPES}
    assert all((j["length"], j["width"]) == dims[k] and Path(j["file"]).is_file() for k, j in jobs.items())
    credits = (textures.vehicles_cc_dir(tmp_path) / "CREDITS.txt").read_text()
    assert all(m["author"] in credits for m in spec["models"].values()) and "CC-BY-4.0" in credits
    assert textures.fetch_vehicle_models(tmp_path, log=[].append, run=run, get=get) == 0 and len(runs) == 1
    cars = textures.models(tmp_path)
    assert all("vehicles_cc" in cars[f"car_{k}"]["path"] for k in spec["models"])   # preferred
    (textures.vehicles_dir(tmp_path)).mkdir(parents=True)
    (textures.vehicles_dir(tmp_path) / "kei_truck.glb").write_bytes(b"glb")
    assert "vehicles_cc" not in textures.models(tmp_path)["car_kei_truck"]["path"]   # the generated one


def test_people_are_downloaded_adapted_and_offered_with_sex_and_age(tmp_path, monkeypatch):
    """data/people.yaml: Rocketbox avatars (MIT) and their clips downloaded, adapted by
    tools/blender/adapt_people.py, the big source textures removed, offered as person_<name>."""
    import yaml
    spec = yaml.safe_load(textures.PEOPLE.read_text())
    assert spec["licence"] == "MIT"
    tree = [f"Assets/Avatars/{a}/Textures/x_{k}_color.tga" for a in spec["avatars"] for k in ("body", "head")]
    urls, runs = [], []

    def get(url):
        urls.append(url)
        return json.dumps({"tree": [{"path": p} for p in tree]}).encode() if url == spec["tree"] else b"bin"

    def run(cmd, **kw):
        runs.append(cmd)
        jobs = json.loads(Path(cmd[cmd.index("--") + 1]).read_text())
        for name, job in jobs.items():
            assert set(job["anims"]) == {"walk", "idle", "phone"} and Path(job["fbx"]).is_file()
            (Path(cmd[cmd.index("--") + 2]) / f"{name}.glb").write_bytes(b"glb")
    monkeypatch.setattr("shutil.which", lambda exe: "/usr/bin/blender")
    assert textures.fetch_people(tmp_path, log=[].append, run=run, get=get) == len(spec["avatars"])
    assert runs[0][3] == str(textures.PEOPLE_SCRIPT)
    tex = [u for u in urls if u.endswith("_color.tga")]
    assert len(tex) == 2 * len(spec["avatars"])                                   # the colour maps only
    assert not any((tmp_path / "downloads" / "rocketbox" / f"Assets/Avatars/{a}/Textures").exists()
                   for a in spec["avatars"])                                     # removed after the build
    people = {r: m for r, m in textures.models(tmp_path).items() if r.startswith("person_")}
    assert len(people) == len(spec["avatars"])
    kids = {r for r, m in people.items() if m["child"]}
    assert kids == {f"person_{textures.person_name(a)}" for a in spec["avatars"] if a.startswith("Children/")}
    assert all(m["sex"] in ("f", "m") for m in people.values())
    assert textures.fetch_people(tmp_path, log=[].append, run=run, get=get) == 0 and len(runs) == 1   # cached
    assert "MIT" in (textures.people_dir(tmp_path) / "CREDITS.txt").read_text()


def test_facade_trims_are_built_with_blender_like_the_cars(tmp_path, monkeypatch):
    runs = []

    def run(cmd, **kw):
        runs.append(cmd)
        for kind in cmd[cmd.index("--") + 2:]:
            (Path(cmd[cmd.index("--") + 1]) / f"{kind}.glb").write_bytes(b"glb")
    monkeypatch.setattr("shutil.which", lambda exe: "/usr/bin/blender")
    assert textures.build_facades(tmp_path, log=[].append, run=run) == len(textures.FACADE_KINDS)
    assert runs[0][3] == str(textures.FACADE_SCRIPT)
    assert textures.build_facades(tmp_path, log=[].append, run=run) == 0                    # cached
    trims = {r for r in textures.models(tmp_path) if r.startswith("facade_")}
    assert trims == {f"facade_{k}" for k in textures.FACADE_KINDS}


def test_street_props_are_built_with_blender_like_the_cars(tmp_path, monkeypatch):
    def run(cmd, **kw):
        for kind in cmd[cmd.index("--") + 2:]:
            (Path(cmd[cmd.index("--") + 1]) / f"{kind}.glb").write_bytes(b"glb")
    monkeypatch.setattr("shutil.which", lambda exe: "/usr/bin/blender")
    assert textures.build_props(tmp_path, log=[].append, run=run) == len(textures.PROP_KINDS)
    assert set(textures.PROP_KINDS) <= set(textures.models(tmp_path))
