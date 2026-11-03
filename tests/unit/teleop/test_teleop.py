"""Operator controls -> vehicle commands, and the scripted operator."""
import pytest

from doraware.interfaces import (Gear, Header, OperatorInput, TurnIndicator, Twist, Vector3, VehicleParameters,
                                 VehicleState, to_ns)
from doraware.teleop.driver import TeleopDriver, TeleopParams
from doraware.teleop.scripted.script import OperatorScript

VP = VehicleParameters()
T = to_ns(10.0)


def state(speed=0.0, gear=Gear.DRIVE, steer=0.1):
    return VehicleState(twist=Twist(linear=Vector3(speed, 0.0, 0.0)), gear=gear, steering_angle=steer)


def op(**kw):
    return OperatorInput(header=Header(stamp=T), active=True, device="test", **kw)


def cmd(o, s, seconds=3.0, restamp=True):
    """The command after holding the controls for ``seconds`` (commands are rate limited)."""
    d = TeleopDriver(TeleopParams(), VP)
    for k in range(int(seconds * 50) + 1):
        t = T - to_ns(seconds) + k * to_ns(0.02)
        if o is not None and restamp:
            o.header.stamp = t
        c, _ = d.command(o, s, t, 0.1)
    return c


def test_commands_respect_the_jerk_and_steering_rate_limits():
    d = TeleopDriver(TeleopParams(), VP)
    s = state(speed=5.0, steer=0.0)
    full = op(brake=1.0, steering=1.0)
    c0, _ = d.command(full, s, T, 0.1)
    assert c0.target_acceleration == 0.0 and c0.target_steering_angle == 0.0      # first command: no jump
    c1, _ = d.command(full, s, T + to_ns(0.02), 0.1)
    assert c1.target_acceleration == pytest.approx(-VP.max_jerk * 0.02)
    assert c1.target_steering_angle == pytest.approx(VP.max_steer_rate * 0.02)


def test_pedals_follow_the_gear_direction_and_the_brake_wins():
    o = op(accelerator=0.5, steering=-0.5, turn_indicator=TurnIndicator.LEFT)
    c = cmd(o, state())
    assert c.target_acceleration == pytest.approx(0.5 * VP.max_acceleration)
    assert c.target_steering_angle == pytest.approx(-0.5 * VP.max_steer_angle)
    assert c.valid_until == T + to_ns(0.1)
    _, sig = TeleopDriver(TeleopParams(), VP).command(o, state(), T, 0.1)
    assert sig.turn_indicator == TurnIndicator.LEFT
    c = cmd(op(accelerator=1.0), state(gear=Gear.REVERSE))
    assert c.target_acceleration == pytest.approx(-VP.max_acceleration)       # driving backwards: negative
    c = cmd(op(accelerator=1.0, brake=0.5), state(speed=3.0))
    assert c.target_acceleration == pytest.approx(-0.5 * VP.max_deceleration)  # brake wins
    c = cmd(op(brake=1.0), state(speed=-1.0, gear=Gear.REVERSE))
    assert c.target_acceleration == pytest.approx(VP.max_deceleration)        # against the reverse gear
    c = cmd(op(accelerator=1.0), state(gear=Gear.NEUTRAL))
    assert c.target_acceleration == 0.0                                       # no drive in neutral
    c = cmd(op(), state(speed=2.0))
    assert c.target_acceleration == pytest.approx(-TeleopParams().coast_deceleration)
    c = cmd(op(steering=3.0, gear=Gear.REVERSE), state())
    assert c.target_steering_angle == pytest.approx(VP.max_steer_angle) and c.gear_request == Gear.REVERSE


def test_no_operator_brakes_to_a_stop_and_keeps_the_wheel():
    for o in (None, OperatorInput(header=Header(stamp=T), accelerator=1.0),          # inactive
              OperatorInput(header=Header(stamp=T - to_ns(4.0)), active=True, accelerator=1.0)):   # stale
        c = cmd(o, state(speed=4.0, steer=0.2), restamp=o is not None and o.header.stamp == T)
        assert c.target_acceleration == pytest.approx(-TeleopParams().inactive_deceleration)
        assert c.target_steering_angle == pytest.approx(0.2) and c.gear_request == Gear.NONE
        _, sig = TeleopDriver(TeleopParams(), VP).command(o, state(), T, 0.1)
        assert (sig is None) == (o is None)
    c = cmd(None, state(speed=0.0))
    assert c.target_acceleration == 0.0


def test_unknown_parameters_are_rejected():
    with pytest.raises(ValueError, match="unknown"):
        TeleopParams.from_config({"coast": 1.0})


def test_script_holds_steps_and_parses_enums():
    s = OperatorScript([{"t": 0.0, "gear": "DRIVE"}, {"t": 1.0, "accelerator": 0.5, "turn_indicator": "LEFT"},
                        {"t": 2.0, "brake": 1, "turn_indicator": False}])      # YAML reads OFF as false
    assert not s.at(to_ns(-0.1)).active
    a = s.at(to_ns(0.5))
    assert a.active and a.gear == Gear.DRIVE and a.accelerator == 0.0
    b = s.at(to_ns(1.5))
    assert b.gear == Gear.DRIVE and b.accelerator == 0.5 and b.turn_indicator == TurnIndicator.LEFT
    c = s.at(to_ns(5.0))
    assert c.brake == 1.0 and c.accelerator == 0.5 and c.turn_indicator == TurnIndicator.OFF
    for bad, msg in (([], "no steps"), ([{"t": 1.0}, {"t": 0.5}], "not after"), ([{"t": 0, "speed": 1}], "unknown")):
        with pytest.raises(ValueError, match=msg):
            OperatorScript(bad)


def test_a_brake_held_across_a_shift_into_reverse_never_propels():
    """Hold the brake, then select REVERSE: the command ramps to zero at the standstill, the
    shift is requested only then, and in REVERSE the held brake never becomes propulsion."""
    d = TeleopDriver(TeleopParams(), VP)
    gear, prev, shift_at = Gear.DRIVE, 0.0, None
    for k in range(400):
        t = T + k * to_ns(0.02)
        speed = max(3.0 - 0.06 * k, 0.0)                  # braking to a stop
        o = op(brake=1.0, gear=Gear.REVERSE if k >= 60 else Gear.DRIVE)
        o.header.stamp = t
        c, _ = d.command(o, state(speed=speed, gear=gear), t, 0.1)
        assert abs(c.target_acceleration - prev) <= VP.max_jerk * 0.02 + 1e-9
        prev = c.target_acceleration
        if c.gear_request == Gear.REVERSE and shift_at is None:
            assert c.target_acceleration == 0.0
            shift_at = k
            gear = Gear.REVERSE                            # the vehicle engages it (shift time not modelled here)
        if gear == Gear.REVERSE:
            assert c.target_acceleration * -1.0 <= 0.0     # never along the reverse direction
    assert shift_at is not None
