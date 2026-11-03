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


def cmd(o, s):
    return TeleopDriver(TeleopParams(), VP).command(o, s, T, 0.1)


def test_pedals_follow_the_gear_direction_and_the_brake_wins():
    c, sig = cmd(op(accelerator=0.5, steering=-0.5, turn_indicator=TurnIndicator.LEFT), state())
    assert c.target_acceleration == pytest.approx(0.5 * VP.max_acceleration)
    assert c.target_steering_angle == pytest.approx(-0.5 * VP.max_steer_angle)
    assert c.valid_until == T + to_ns(0.1) and sig.turn_indicator == TurnIndicator.LEFT
    c, _ = cmd(op(accelerator=1.0), state(gear=Gear.REVERSE))
    assert c.target_acceleration == pytest.approx(-VP.max_acceleration)       # driving backwards: negative
    c, _ = cmd(op(accelerator=1.0, brake=0.5), state(speed=3.0))
    assert c.target_acceleration == pytest.approx(-0.5 * VP.max_deceleration)  # brake wins
    c, _ = cmd(op(brake=1.0), state(speed=-1.0, gear=Gear.REVERSE))
    assert c.target_acceleration == pytest.approx(VP.max_deceleration)        # against the reverse gear
    c, _ = cmd(op(accelerator=1.0), state(gear=Gear.NEUTRAL))
    assert c.target_acceleration == 0.0                                       # no drive in neutral
    c, _ = cmd(op(), state(speed=2.0))
    assert c.target_acceleration == pytest.approx(-TeleopParams().coast_deceleration)
    c, _ = cmd(op(steering=3.0, gear=Gear.REVERSE), state())
    assert c.target_steering_angle == pytest.approx(VP.max_steer_angle) and c.gear_request == Gear.REVERSE


def test_no_operator_brakes_to_a_stop_and_keeps_the_wheel():
    for o in (None, OperatorInput(header=Header(stamp=T), accelerator=1.0),          # inactive
              OperatorInput(header=Header(stamp=T - to_ns(1.0)), active=True, accelerator=1.0)):
        c, sig = cmd(o, state(speed=4.0, steer=0.2))
        assert c.target_acceleration == pytest.approx(-TeleopParams().inactive_deceleration)
        assert c.target_steering_angle == 0.2 and c.gear_request == Gear.NONE
        assert (sig is None) == (o is None)
    c, _ = cmd(None, state(speed=0.0))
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
