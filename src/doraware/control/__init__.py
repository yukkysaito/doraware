"""Custom LTV-MPC trajectory follower (no middleware imports).

Public API used by the Dora node::

    follower = TrajectoryFollower(config, vehicle_params)
    follower.on_trajectory(traj)                       # -> bool (accepted)
    cmd, dbg = follower.step(vehicle_state, t_now_ns)  # -> (ControlCommand, ControlDebug)
"""
from .follower import TrajectoryFollower
from .gear import GearManager
from .mpc import LtvMpc
from .params import ControllerParams

__all__ = ["TrajectoryFollower", "GearManager", "LtvMpc", "ControllerParams"]
