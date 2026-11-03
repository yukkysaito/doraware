"""Operator controls -> vehicle commands (plain Python, no Dora).

Maps an :class:`OperatorInput` (steering wheel, pedals, gear selector, signal
switches) to the commands every other driver of the vehicle uses:

* steering: ``steering * max_steer_angle``;
* longitudinal: the accelerator drives in the direction of the engaged gear
  (``accelerator * max_acceleration``), the brake decelerates
  (``brake * max_deceleration``) and wins over the accelerator; with no pedal
  the car coasts with ``coast_deceleration`` (engine braking). The sign
  follows ``ControlCommand``: positive along base_link x, so in REVERSE
  driving is negative and braking positive;
* gear: the sign of a command means drive or brake depending on the gear
  (ControlCommand), so a shift is done with no acceleration commanded:
  - a shift is *pending* while the selector differs from the engaged gear;
    then the vehicle is never propelled (the engaged gear is not the one the
    operator wants): the accelerator counts as released;
  - pending while moving: the brake (or coasting) slows the vehicle in the
    engaged gear (the vehicle refuses a shift while moving, like a real one);
  - pending at a standstill: the command ramps to exactly zero and stays
    zero for the acceleration actuator's dead time plus the time its output
    needs beyond the shift time to settle (7 lag time constants, plus the
    largest request over the actuator's jerk limit), so no delayed or lagging
    request of the old gear acts in the new one; then the selected gear is
    requested (and again on every tick until it is engaged; the vehicle
    holds while it shifts);
  - the selector moved back to the engaged gear after a gear was requested:
    the request is cancelled (the engaged gear is requested, which the
    vehicle treats as a cancel) with zero acceleration;
* signals: the lever and switch positions;
* an inactive operator, or an input older than ``input_timeout``, brakes the
  vehicle to a standstill with ``inactive_deceleration`` and keeps the gear;
* like any command source, the result respects the vehicle's limits: the
  acceleration changes at most by ``max_jerk`` and the steering angle by
  ``max_steer_rate`` per second (a pedal slammed down or a full brake ramps
  in), so the evaluator's command-limit checks hold for manual drives too.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from doraware.interfaces import (ControlCommand, Gear, OperatorInput, TurnIndicator, VehicleParameters,
                                 VehicleSignalCommand, VehicleState, to_sec)

_DIRECTION = {Gear.DRIVE: 1.0, Gear.REVERSE: -1.0}
SETTLE_TIME_CONSTANTS = 7.0     # actuator lag decay before a new gear may engage (e^-7 < 0.1 %)


@dataclass
class TeleopParams:
    coast_deceleration: float = 0.3       # [m/s^2] no pedal pressed
    inactive_deceleration: float = 2.0    # [m/s^2] no operator: brake to a stop
    input_timeout: float = 0.5            # [s, sim] older operator input counts as inactive
    stop_speed: float = 0.05              # [m/s] below this no coasting force is applied

    @staticmethod
    def from_config(section: dict) -> "TeleopParams":
        known = set(TeleopParams.__dataclass_fields__)
        unknown = set(section) - known
        if unknown:
            raise ValueError(f"teleop: unknown parameters {sorted(unknown)}")
        return TeleopParams(**{k: float(v) for k, v in section.items()})


def _clip(v: float, lo: float, hi: float) -> float:
    return min(max(float(v), lo), hi)


class TeleopDriver:
    def __init__(self, params: TeleopParams, vehicle: VehicleParameters, actuator_dead_time: float = 0.0,
                 actuator_time_constant: float = 0.0, gear_shift_time: float = 0.0,
                 actuator_jerk_limit: Optional[float] = None):
        self.p = params
        self.v = vehicle
        self._last: Optional[Tuple[int, float, float]] = None     # (t_ns, accel, steer) of the last command
        # [s] how long the command must have been zero before a shift is requested: the acceleration
        # actuator's dead time, plus what its output needs beyond the shift time to reach zero (the
        # vehicle holds during the shift and the actuator keeps settling): its first-order lag to
        # e^-7 (< 0.1 %) and, if it is slower than the commands, its own jerk limit from the largest
        # request (the actuator may still be braking hard when the command reaches zero)
        if actuator_jerk_limit is not None and float(actuator_jerk_limit) <= 0.0:
            raise ValueError(f"vehicle.actuator.jerk_limit must be > 0 (or null for none), got {actuator_jerk_limit}")
        jerk = float("inf") if actuator_jerk_limit is None else float(actuator_jerk_limit)
        largest = max(float(vehicle.max_deceleration), float(vehicle.max_acceleration),
                      self.p.inactive_deceleration, self.p.coast_deceleration)      # any request it sends
        decay = SETTLE_TIME_CONSTANTS * max(float(actuator_time_constant), 0.0) + largest / jerk
        self._settle = max(float(actuator_dead_time), 0.0) + max(decay - max(float(gear_shift_time), 0.0), 0.0)
        self._zero_since: Optional[int] = None                     # [ns] acceleration commanded 0 since
        self._requested: Optional[Gear] = None                     # gear requested and not engaged yet

    def command(self, op: Optional[OperatorInput], state: VehicleState, t_ns: int,
                validity: float) -> Tuple[ControlCommand, Optional[VehicleSignalCommand]]:
        """Commands for sim time ``t_ns`` from the newest operator input (None =
        none yet). The signal command is None when there is no operator input."""
        speed = float(state.twist.linear.x)
        gear = Gear(state.gear)
        # The vehicle brakes for an acceleration against the gear direction (any
        # sign in PARK / NEUTRAL) and drives for one along it (ControlCommand).
        against = -(_DIRECTION.get(gear, 0.0) or 1.0)
        moving = abs(speed) > self.p.stop_speed
        fresh = op is not None and op.active and to_sec(t_ns) - to_sec(op.header.stamp) <= self.p.input_timeout
        req, hold = Gear.NONE, False
        if not fresh:
            accel = against * self.p.inactive_deceleration if moving else 0.0
            steer = float(state.steering_angle)
        else:
            steer = _clip(op.steering, -1.0, 1.0) * float(self.v.max_steer_angle)
            selected = gear if Gear(op.gear) == Gear.NONE else Gear(op.gear)
            if selected != gear and not moving:
                hold, req = True, selected                         # shift: zero acceleration first
            elif selected == gear and self._requested not in (None, gear):
                hold, req = True, gear                             # selector moved back: cancel the shift
            d = _DIRECTION.get(gear, 0.0)
            brake = _clip(op.brake, 0.0, 1.0)
            pedal = _clip(op.accelerator, 0.0, 1.0)
            if selected != gear:
                pedal = 0.0                                        # never propel in a gear not selected
            if hold:
                accel = 0.0
            elif brake > 0.0:
                accel = against * brake * float(self.v.max_deceleration)
            elif pedal > 0.0 and d != 0.0:
                accel = d * pedal * float(self.v.max_acceleration)
            else:
                accel = against * self.p.coast_deceleration if moving else 0.0
        if self._last is None:
            last_accel, last_steer, dt = 0.0, float(state.steering_angle), 0.0
        else:
            t0, last_accel, last_steer = self._last
            dt = max((t_ns - t0) * 1e-9, 0.0)
        accel = _toward(last_accel, accel, float(self.v.max_jerk) * dt)
        steer = _toward(last_steer, steer, float(self.v.max_steer_rate) * dt)
        self._last = (t_ns, accel, steer)
        if accel != 0.0:
            self._zero_since = None
        elif self._zero_since is None:
            self._zero_since = t_ns
        settled = accel == 0.0 and (t_ns - self._zero_since) * 1e-9 >= self._settle - 1e-9
        if req != Gear.NONE and req != gear and not settled:
            req = Gear.NONE                  # still ramping to zero (or in the actuator's dead time): later
        if req != Gear.NONE:
            self._requested = None if req == gear else req
        cmd = ControlCommand(target_acceleration=accel, target_steering_angle=steer, gear_request=req,
                             valid_until=int(t_ns + validity * 1e9))
        sig = None
        if op is not None:
            sig = VehicleSignalCommand(turn_indicator=TurnIndicator(op.turn_indicator),
                                       hazard_lights=bool(op.hazard_lights))
        return cmd, sig


def _toward(current: float, target: float, max_step: float) -> float:
    return current + min(max(target - current, -max_step), max_step)
