"""Photo textures (worlds/textures.py): fetched into the cache from the listed CC0
sources (here a fake getter: no network in tests), offered by role when complete."""
import json

from doraware.worlds import textures


def test_fetch_downloads_each_map_once_and_available_lists_complete_roles(tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        if url.startswith(textures.API + "/files/"):
            tid = url.rsplit("/", 1)[1]
            return json.dumps({m: {"1k": {"jpg": {"url": f"https://dl.example/{tid}/{m}.jpg"}}}
                               for m in textures.MAPS.values()}).encode()
        if url.startswith(textures.API + "/info/"):
            return json.dumps({"name": "N", "authors": {"Someone": "All"}}).encode()
        return b"\xff\xd8jpeg"
    roles = textures.definition()["textures"]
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
