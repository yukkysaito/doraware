# Third-party components and data

doraware itself is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). It
uses the components below; none is copied into this repository except the planner
submodule. Licences were taken from each component's own licence file or package
metadata (versions as pinned in `pyproject.toml` / `scripts/setup.sh`). Keep this
list up to date when a dependency is added or changed.

## Software

| Component | Version | Licence | How doraware uses it |
|---|---|---|---|
| [Godot Engine](https://godotengine.org) | 4.7.2-stable | MIT (Jolt Physics inside: MIT) | simulator; downloaded by `scripts/setup.sh`, not redistributed |
| [Dora](https://github.com/dora-rs/dora) (`dora-rs`, `dora-rs-cli`) | 1.1.0 | Apache-2.0 (repository LICENSE; the 1.1.0 wheels' metadata says MIT) | dataflow runtime (PyPI) |
| numpy | 2.5.4 | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) | PyPI |
| scipy | 1.18.1 | BSD-3-Clause | numerics; world terrain and road-height interpolation, terrain smoothing under roads (PyPI) |
| osqp | 1.1.3 | Apache-2.0 | MPC solver (PyPI) |
| pyarrow | 26.0.0 | Apache-2.0 | message codec (PyPI) |
| PyYAML | 6.0.x | MIT | configuration (PyPI) |
| mcap | 1.6.0 | MIT | recording (PyPI) |
| shapely | 2.2.0 | BSD-3-Clause; its wheels bundle **GEOS (LGPL-2.1)** as a shared library | geometry, triangulation of world polygons, draping and deck barriers (PyPI) |
| numba | 0.68.1 | BSD-2-Clause (llvmlite: BSD-2-Clause and Apache-2.0 WITH LLVM-exception) | planner acceleration (PyPI) |
| matplotlib | 3.11.2 | Matplotlib licence (PSF-based) | plots in reports (PyPI) |
| Pillow | 13.0.0 | MIT-CMU | world texture atlases and the painted terrain texture (PyPI) |
| pytest, ruff | 9.2.0, 0.14.0 | MIT | development only |
| [state_lattice_based_valet_parking](https://github.com/yukkysaito/state_lattice_based_valet_parking) | submodule | Apache-2.0 | path planner (git submodule) |

Optional external tool (not a dependency, not installed, linked or redistributed by doraware):
[HELIOS++](https://github.com/3dgeo-heidelberg/helios) (GPL-3.0-or-later and LGPL-3.0-or-later,
`LICENSE.md`; conda-forge package `helios`). `doraware dataset helios` writes plain input files
(OBJ, XML, CSV) and runs `recording/helios_runner.py` with the Python of the user's own HELIOS++
environment as a separate process, reading back the results; nothing of HELIOS++ is imported into
doraware's process.

GEOS is used unmodified, as the separate shared library shipped in shapely's wheel
(dynamic linking), which the LGPL-2.1 permits; doraware does not distribute it.

Evaluated for city models but **not used** (nothing of them is built, linked, downloaded or
redistributed by doraware): [godot-plateau](https://github.com/shiena/godot-plateau) (MIT,
`LICENSE.md`; a GDExtension on libplateau) and [libplateau](https://github.com/Synesthesias/libplateau)
(MIT, `LICENCE.md`, Copyright MLIT Japan). libplateau's third-party components (its `.gitmodules`
and `3rdparty/`, licences read from each component's own licence file, 2026-11-04):

| Component | Licence |
|---|---|
| libcitygml (Synesthesias fork) | **LGPL-2.1** |
| Autodesk FBX SDK 2020.3.1 (FBX export; `CMakeLists.txt`, not in the repository) | **proprietary, not redistributable** |
| xerces-c (Synesthesias fork) | Apache-2.0 |
| OpenSSL (via openssl-cmake) | OpenSSL License + SSLeay (dual) |
| microsoft/glTF-SDK | MIT |
| cpp-httplib, nlohmann/json, hmm (Synesthesias) | MIT |
| libxml2 | MIT-style (libxml2 Copyright file) |
| zlib | Zlib |
| libpng | PNG Reference Library License v2 |
| libtiff | libtiff licence (BSD-style) |
| libjpeg-turbo | IJG + BSD-3-Clause (+ zlib for parts) |
| OpenMesh | BSD-3-Clause |
| GLM | MIT or Happy Bunny |
| pybind11 (Python wrapper), googletest (tests) | BSD-3-Clause |

Using them would have meant a native build per platform, LGPL linkage of libcitygml to document and
honour, and the FBX SDK, which cannot be redistributed; the pure-Python converter avoids all three.
See [docs/worlds.md](docs/worlds.md).

## Data

| Data | Terms | In the repository |
|---|---|---|
| PLATEAU 3D city models (国土交通省 / MLIT Japan; copyright of the local governments), used: 3D都市モデル（Project PLATEAU）大田区（2023年度）, 新宿区（2023年度）: buildings (`bldg`), roads (`tran`) and the terrain (`dem`) | [PLATEAU site policy](https://www.mlit.go.jp/plateau/site-policy/): 公共データ利用規約 第1.0版, compatible with CC BY 4.0; source and modification must be stated | **No.** Only references (URL, mesh codes, origin) in `data/worlds/`; the data is downloaded and converted by the user (`doraware world prepare`); converted worlds and their images are not published by doraware (Survey Act 第43条 / 第44条, see [docs/worlds.md](docs/worlds.md)) |
| People for the GUI's pedestrians (`data/people.yaml`): [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox) avatars (20 adults, 3 children) and their walking, idle and texting animations, Copyright (c) 2020 Microsoft; adapted (animations baked onto each avatar, colour textures at 1024 px) by `tools/blender/adapt_people.py` | [MIT](https://github.com/microsoft/Microsoft-Rocketbox/blob/master/LICENSE.md) | **No.** Only their paths in `data/people.yaml`; downloaded and adapted on request (`doraware world assets`, with Blender) into the cache |
| Vehicle models for the GUI (`data/vehicles.yaml`), from Sketchfab via its [Objaverse](https://huggingface.co/datasets/allenai/objaverse) mirror, each "This work is based on ..." with these titles and authors: "Japanese sedan '86", "80s Generic midsize sedan", "Old Chevy van", "Light Commercial Truck '07" by [DanielZhabotinsky](https://sketchfab.com/DanielZhabotinsky); "Public Bus Transportation Vehicle" by [skeban](https://sketchfab.com/skeban); "Generic passenger car pack" by [comrade1280](https://sketchfab.com/comrade1280) (the model URLs and the full credit lines: `$DORAWARE_CACHE_DIR/models/vehicles_cc/CREDITS.txt`); adapted (scaled, re-centred, wheels and lamps regrouped, badges removed) by `tools/blender/adapt_vehicles.py` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | **No.** Only their ids in `data/vehicles.yaml`; downloaded and adapted on request (`doraware world assets`, with Blender) into the cache |
| Photo textures and prop models for generated worlds (`data/textures.yaml`): [Poly Haven](https://polyhaven.com) asphalt_02 (Rob Tuytel), concrete_pavers_02 (Amal Kumar), plastered_wall_02 (Charlotte Baglioni), brick_wall_02 (Dimitrios Savva), concrete_wall_008 (Charlotte Baglioni, Dario Barresi), rectangular_facade_tiles (Charlotte Baglioni); models exterior_aircon_unit (Monsta3D), fire_hydrant (Gonçalo Felício), metal_trash_can (GurJas Studios) | [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) (public domain; credit given though not required) | **No.** Only their ids in `data/textures.yaml`; downloaded on request (`doraware world assets`) into the cache |
| `data/maps/*.osm`, `*.xodr` | written for doraware (Apache-2.0) | yes |
| Test CityGML (`tests/unit/worlds/plateau_fixture.py`) | written for doraware (Apache-2.0), contains no PLATEAU data | yes (generated at test time) |
