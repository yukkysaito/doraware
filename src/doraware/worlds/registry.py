"""World sources: plugins that prepare a world (city model) for the simulator.

A world is defined by a small YAML file, ``data/worlds/<name>.yaml`` (or in a
directory of $DORAWARE_WORLDS_PATH), that names its source plugin and the
plugin's parameters::

    title: Kamata station (Ota City, Tokyo)
    source: plateau              # a name below or a `doraware.world_sources` entry point
    plateau: {...}               # the plugin's parameters
    spawn_points:                # map frame poses for driving in the world
      - {name: east_exit, x: 0.0, y: 0.0, yaw: 0.0}

A source is a factory ``(params, definition) -> WorldSource``. ``prepare``
downloads and converts the data into a world directory (``world_dir(name)``,
outside the repository) and writes the manifest (worlds/manifest.py), which is
all the simulator reads. Source data and prepared worlds are never committed:
city models have their own licences (docs/worlds.md).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import yaml

from doraware.core.config import REPO_ROOT
from doraware.core.registry import Registry
from doraware.worlds.manifest import OutdatedWorld, WorldManifest, load_manifest

WORLDS_DIR = REPO_ROOT / "data" / "worlds"


def worlds_dirs() -> List[Path]:
    """Where world definitions are looked up: $DORAWARE_WORLDS_PATH (``:``-separated
    directories, searched first), then data/worlds."""
    extra = [Path(p) for p in os.environ.get("DORAWARE_WORLDS_PATH", "").split(os.pathsep) if p]
    return extra + [WORLDS_DIR]


class WorldSource(Protocol):
    def prepare(self, out_dir: Path, log: Callable[[str], None]) -> WorldManifest:
        """Fetch (with a download cache) and convert the source data into
        ``out_dir`` and return the manifest (saved by the caller)."""


WORLD_SOURCES: Registry[WorldSource] = Registry("world source", "doraware.world_sources")


@WORLD_SOURCES.register("plateau")
def _plateau(params: Dict[str, Any], definition: Dict[str, Any]) -> WorldSource:
    from doraware.worlds.plugins.plateau.source import PlateauSource
    return PlateauSource(params, definition)


@WORLD_SOURCES.register("town")
def _town(params: Dict[str, Any], definition: Dict[str, Any]) -> WorldSource:
    from doraware.worlds.plugins.town.source import TownSource
    return TownSource(params, definition)


def cache_dir() -> Path:
    """Root of downloads and prepared worlds: $DORAWARE_CACHE_DIR, else
    $XDG_CACHE_HOME/doraware, else ~/.cache/doraware."""
    if os.environ.get("DORAWARE_CACHE_DIR"):
        return Path(os.environ["DORAWARE_CACHE_DIR"])
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "doraware"


def world_dir(name: str) -> Path:
    return cache_dir() / "worlds" / name


def definition_path(name: str) -> Path:
    """``name`` is a world in :func:`worlds_dirs` or a path to a definition file."""
    p = Path(name)
    if p.suffix in (".yaml", ".yml") and p.is_file():
        return p
    for d in worlds_dirs():
        if (d / f"{name}.yaml").is_file():
            return d / f"{name}.yaml"
    raise ValueError(f"unknown world {name!r}; available: {available_worlds()}")


def available_worlds() -> List[str]:
    return sorted({p.stem for d in worlds_dirs() for p in d.glob("*.yaml")})


def load_definition(name: str) -> Dict[str, Any]:
    d = yaml.safe_load(definition_path(name).read_text(encoding="utf-8")) or {}
    for key in ("title", "source"):
        if key not in d:
            raise ValueError(f"world {name!r}: definition needs {key!r}")
    d.setdefault("name", Path(name).stem)
    d.setdefault("spawn_points", [])
    return d


def make_world_source(definition: Dict[str, Any]) -> WorldSource:
    return WORLD_SOURCES.create_from_section(definition, definition, key="source")


def require_world(name: str) -> Tuple[Path, WorldManifest]:
    """Directory and manifest of the prepared world ``name``; a clear error if it
    was not prepared (worlds are prepared explicitly: downloads need consent to
    the data's terms and take time)."""
    try:
        m = load_manifest(world_dir(Path(name).stem))
    except FileNotFoundError:
        raise RuntimeError(f"world {name!r} is not prepared; run: doraware world prepare {Path(name).stem}") from None
    except OutdatedWorld as e:
        raise RuntimeError(str(e)) from None
    return world_dir(Path(name).stem), m


def prepared_world(name: str) -> Optional[WorldManifest]:
    """The manifest of a prepared world, or None if it was not prepared (or was
    prepared by an older doraware: then it is prepared again)."""
    try:
        return load_manifest(world_dir(Path(name).stem))
    except (FileNotFoundError, OutdatedWorld):
        return None
