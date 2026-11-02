"""Custom LTV-MPC trajectory follower (no middleware imports).

Public API used by the Dora node::

    follower = TrajectoryFollower(config, vehicle_params)
    follower.on_trajectory(traj)                       # -> bool (accepted)
    cmd, dbg = follower.step(vehicle_state, t_now_ns)  # -> (ControlCommand, ControlDebug)
"""
from doraware.control.follower import TrajectoryFollower
from doraware.control.gear import GearManager
from doraware.control.mpc.controller import LtvMpc
from doraware.control.params import ControllerParams

__all__ = ["TrajectoryFollower", "GearManager", "LtvMpc", "ControllerParams"]
