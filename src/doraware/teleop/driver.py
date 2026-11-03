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
* gear: the selector position is requested (``Gear.NONE`` keeps the gear),
  but only once the commanded acceleration is zero: the meaning of its sign
  flips with the gear (ControlCommand), so a brake still applied across a
  shift into REVERSE would become propulsion. With a shift pending at a
  standstill the brake command ramps to zero (the vehicle holds while it
  shifts and does not move without propulsion), then the shift is requested;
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
    def __init__(self, params: TeleopParams, vehicle: VehicleParameters):
        self.p = params
        self.v = vehicle
        self._last: Optional[Tuple[int, float, float]] = None     # (t_ns, accel, steer) of the last command

    def command(self, op: Optional[OperatorInput], state: VehicleState, t_ns: int,
                validity: float) -> Tuple[ControlCommand, Optional[VehicleSignalCommand]]:
        """Commands for sim time ``t_ns`` from the newest operator input (None =
        none yet). The signal command is None when there is no operator input."""
        speed = float(state.twist.linear.x)
        # The vehicle brakes for an acceleration against the gear direction (any
        # sign in PARK / NEUTRAL) and drives for one along it (ControlCommand).
        against = -(_DIRECTION.get(Gear(state.gear), 0.0) or 1.0)
        moving = abs(speed) > self.p.stop_speed
        fresh = op is not None and op.active and to_sec(t_ns) - to_sec(op.header.stamp) <= self.p.input_timeout
        if not fresh:
            accel = against * self.p.inactive_deceleration if moving else 0.0
            steer, req = float(state.steering_angle), Gear.NONE
        else:
            steer = _clip(op.steering, -1.0, 1.0) * float(self.v.max_steer_angle)
            req = Gear(op.gear)
            d = _DIRECTION.get(Gear(state.gear), 0.0)
            brake = _clip(op.brake, 0.0, 1.0)
            pedal = _clip(op.accelerator, 0.0, 1.0)
            shift_pending = req not in (Gear.NONE, Gear(state.gear))
            if brake > 0.0:
                # at a standstill with a shift pending the brake is released for the shift
                # (the vehicle holds while shifting); otherwise it brakes / holds
                accel = 0.0 if shift_pending and not moving else against * brake * float(self.v.max_deceleration)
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
            req = Gear.NONE              # shift only with no acceleration commanded (see above)
        cmd = ControlCommand(target_acceleration=accel, target_steering_angle=steer, gear_request=req,
                             valid_until=int(t_ns + validity * 1e9))
        sig = None
        if op is not None:
            sig = VehicleSignalCommand(turn_indicator=TurnIndicator(op.turn_indicator),
                                       hazard_lights=bool(op.hazard_lights))
        return cmd, sig


def _toward(current: float, target: float, max_step: float) -> float:
    return current + min(max(target - current, -max_step), max_step)
