"""Typed message interfaces: the only contract between doraware components.

Messages are dataclasses grouped by domain (``common``, ``vehicle``, ``map``,
``planning``, ``control``, ``simulation``, ``system``) and re-exported here, so
components import them as ``from doraware.interfaces import Trajectory``.
:mod:`doraware.interfaces.codec` derives the Arrow schema Dora transports.
"""
from typing import Dict

from doraware.interfaces.common import *  # noqa: F401,F403
from doraware.interfaces.control import *  # noqa: F401,F403
from doraware.interfaces.map import *  # noqa: F401,F403
from doraware.interfaces.planning import *  # noqa: F401,F403
from doraware.interfaces.simulation import *  # noqa: F401,F403
from doraware.interfaces.system import *  # noqa: F401,F403
from doraware.interfaces.vehicle import *  # noqa: F401,F403
from doraware.interfaces.codec import check_metadata, decode, encode, metadata  # noqa: F401

# Top-level messages that travel on Dora topics (name -> class), used e.g. by the recorder.
MESSAGE_TYPES: Dict[str, type] = {cls.__name__: cls for cls in (  # noqa: F405
    VehicleState, Trajectory, ControlCommand, ControlDebug, VehicleParameters, OccupancyGrid,
    VehicleSignalCommand, VehicleSignalStatus,
    PlanningRequest, PlanningResult, SimulationStatus, SimulationScene, Diagnostics, ScenarioDone, ScenarioInfo,
)}
