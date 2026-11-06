"""Display classes and colours of a ``plateau`` world: buildings by usage, road surfaces by
function (and the heights of the raised ones), the painted terrain and the decks."""
from __future__ import annotations

# --- materials -------------------------------------------------------------------------------
# Buildings without texture: by usage (codelists/Building_usage.xml), walls and roofs.
USAGE_GROUP = {"411": "house", "412": "house", "413": "house", "414": "house", "415": "house",
               "401": "office", "402": "commerce", "403": "commerce", "404": "commerce",
               "421": "public", "422": "public", "431": "industry", "441": "industry", "452": "industry"}
WALL = {"house": (0.86, 0.84, 0.80), "office": (0.76, 0.79, 0.83), "commerce": (0.82, 0.80, 0.78),
        "public": (0.84, 0.81, 0.74), "industry": (0.72, 0.74, 0.73), "other": (0.80, 0.80, 0.79)}
ROOF = (0.47, 0.48, 0.50)
# Road surfaces by function (codelists/TrafficArea_function.xml, AuxiliaryTrafficArea_function.xml):
# (colour, height of the surface above the road level [m]; only raised classes use it)
ROAD = {"carriageway": ((0.15, 0.155, 0.17), 0.004), "sidewalk": ((0.42, 0.41, 0.39), 0.15),
        "median": ((0.25, 0.31, 0.21), 0.18), "parking": ((0.21, 0.215, 0.23), 0.006),
        "track": ((0.33, 0.30, 0.27), 0.008)}
# Raised surfaces: draped onto the terrain at their height, with a kerb (display only: the
# vehicle's ground is the road level, so a car may still cross them).
KERB = ("sidewalk", "median")
# The terrain texture (sRGB, unlike the linear material colours above): the ground outside the
# roads (a neutral concrete grey: in these cities mostly paved plazas and lots, not bare earth;
# the data does not say), the road classes at grade, and their painting order.
GROUND = (0.50, 0.50, 0.49)
PAINT = {"carriageway": (0.25, 0.255, 0.27), "parking": (0.32, 0.325, 0.34), "track": (0.44, 0.40, 0.35),
         "sidewalk": (0.63, 0.61, 0.57), "median": (0.36, 0.45, 0.30)}
PAINT_ORDER = ("parking", "track", "carriageway", "sidewalk", "median")
DECK_CONCRETE = (0.62, 0.62, 0.60)
PARAPET = (0.74, 0.74, 0.72)


def road_surface(kind: str, function: str) -> str:
    """Display class of a transportation surface (``kind``: traffic / auxiliary / lod1)."""
    f = function.strip()
    if kind == "lod1":
        return "carriageway"
    if f.startswith("2"):                                    # 歩道部, 自転車歩行者道, 歩道, 自転車道
        return "sidewalk"
    if f in ("1080", "3000", "3010", "3020", "5000", "5010", "5020"):   # 中央帯, 島, 植栽
        return "median"
    if f in ("6000", "7000"):                                # 駐車場
        return "parking"
    if f == "1050" or f.startswith("8"):                     # 軌道敷, 軌道
        return "track"
    return "carriageway"
