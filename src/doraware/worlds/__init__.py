"""Worlds: static 3D environments (city models) for the simulator.

A world is prepared offline from its source data by a world source plugin
(``registry.py``, ``plugins/<name>/``; built in: ``plateau``) into a world
directory in the cache, described by a manifest (``manifest.py``): display
meshes (glTF), building footprints (static walls) and ground surfaces, all
in the scene's map frame (``geo.py``). Shared tools: ``mesh.py``
(triangulation), ``gltf.py`` (GLB writer), ``atlas.py`` (texture atlases),
``check.py`` (spawn point checks), ``cli.py`` (``doraware world``).
Source data and prepared worlds are never part of the repository.
"""
