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
    for k in range(600):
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


class _Car:
    """The vehicle's gear and longitudinal logic (vehicle.gd): a request at or below 0.05 m/s
    starts a 0.3 s shift (the car holds; moving faster aborts it), a request of the engaged
    gear cancels a pending shift; an acceleration along the gear propels, any other brakes
    (opposes the motion, never reverses it); planar, no resistance."""

    def __init__(self, gear):
        self.gear, self.target, self.timer, self.speed = gear, None, 0.0, 0.0

    def step(self, cmd, dt=0.02):
        req = Gear(cmd.gear_request)
        if self.target is not None and abs(self.speed) > 0.05:
            self.target = None                                    # moving: shift aborted
        if req != Gear.NONE and req != self.target:
            if req == self.gear:
                self.target = None
            elif abs(self.speed) <= 0.05:
                self.target, self.timer = req, 0.0
        d = {Gear.DRIVE: 1.0, Gear.REVERSE: -1.0}.get(self.gear, 0.0)
        a = cmd.target_acceleration
        if self.target is not None or self.gear == Gear.PARK:
            self.speed = 0.0                                      # hold
        elif d and a * d > 0:
            self.speed += a * dt
        else:
            dv = abs(a) * dt
            self.speed = 0.0 if abs(self.speed) <= dv else self.speed - dv * (1 if self.speed > 0 else -1)
        if self.target is not None:
            self.timer += dt
            if self.timer >= 0.3 - 1e-9:
                self.gear, self.target = self.target, None
        return a * d > 0 and self.target is None                  # propelled this step


def _drive(script, gear=Gear.DRIVE, seconds=6.0, active=lambda k: True):
    """Run the driver against _Car; ``script(k)`` gives the OperatorInput of tick k. Returns the
    car and per tick (k, engaged gear, selected gear, acceleration, gear request, speed, propelled)."""
    car, d, log = _Car(gear), TeleopDriver(TeleopParams(), VP), []
    for k in range(int(seconds * 50)):
        t = T + k * to_ns(0.02)
        o = script(k)
        o.header.stamp = t
        o.active = active(k)
        c, _ = d.command(o, state(speed=car.speed, gear=car.gear), t, 0.1)
        engaged = car.gear
        propelled = car.step(c)
        log.append((k, engaged, Gear(o.gear), c.target_acceleration, c.gear_request, car.speed, propelled))
    return car, log


def _never_propels_against_the_selector(log):
    """With a gear selected that is not engaged, propulsion may only ramp out (the command is
    jerk limited, so it cannot drop to zero at once): it decreases every tick, never grows."""
    prev = None
    for k, engaged, selected, a, _req, v, propelled in log:
        if selected not in (Gear.NONE, engaged) and propelled:
            assert prev is not None and abs(a) < abs(prev) - 1e-12, (k, engaged, selected, a, prev, v)
        prev = a


def test_accelerator_pressed_while_a_shift_is_pending_waits_for_the_shift():
    # stopped in D with the brake fully applied (1 s), select R, 0.4 s later release the brake and
    # press the accelerator (before the brake command has ramped back to zero)
    car, log = _drive(lambda k: op(brake=1.0 if k < 70 else 0.0, accelerator=0.5 if k >= 70 else 0.0,
                                   gear=Gear.REVERSE if k >= 50 else Gear.DRIVE))
    assert car.gear == Gear.REVERSE and car.speed < -0.5            # shifted, then drove backwards
    assert all(v <= 1e-9 for *_, v, _p in log)                      # never forwards in D
    _never_propels_against_the_selector(log)


@pytest.mark.parametrize("delay", [0.05, 0.15, 0.4, 1.0])
@pytest.mark.parametrize("target", [Gear.REVERSE, Gear.NEUTRAL, Gear.PARK])
def test_accelerator_held_then_another_gear_selected_stops_and_shifts(delay, target):
    """Accelerating in D, then select R / N / P with the accelerator still held: no more
    propulsion in D; the car coasts to a stop and the selected gear engages."""
    k0 = int(round((0.1 + delay) / 0.02))
    car, log = _drive(lambda k: op(accelerator=1.0 if k >= 5 else 0.0, gear=target if k >= k0 else Gear.DRIVE),
                      seconds=40.0)
    _never_propels_against_the_selector(log)
    assert car.gear == target


def test_selector_moved_back_during_a_shift_cancels_it():
    # brake held at a standstill in D; select R, and D again 0.14 s after R was requested
    asked = {}

    def script(k):
        if "R" in asked and k >= asked["R"] + 7:
            return op(brake=1.0, gear=Gear.DRIVE)
        return op(brake=1.0, gear=Gear.REVERSE)

    car, d = _Car(Gear.DRIVE), TeleopDriver(TeleopParams(), VP)
    for k in range(300):
        t = T + k * to_ns(0.02)
        o = script(k)
        o.header.stamp = t
        c, _ = d.command(o, state(speed=car.speed, gear=car.gear), t, 0.1)
        if c.gear_request == Gear.REVERSE and "R" not in asked:
            asked["R"] = k
        dirn = {Gear.DRIVE: 1.0, Gear.REVERSE: -1.0}.get(car.gear, 0.0)
        assert not (car.target is None and c.target_acceleration * dirn > 1e-9), (k, car.gear, c)   # no propulsion
        car.step(c)
    assert "R" in asked and car.gear == Gear.DRIVE and car.target is None and car.speed == 0.0


def test_operator_lost_during_a_shift_and_no_selector():
    """The operator goes inactive in the middle of a shift (the vehicle finishes it), comes back
    with the selector at the old gear (shifts back); Gear.NONE keeps the engaged gear."""
    car, log = _drive(lambda k: op(brake=1.0, gear=Gear.REVERSE if k < 100 else Gear.DRIVE),
                      active=lambda k: not (40 <= k < 80))
    _never_propels_against_the_selector(log)
    assert car.gear == Gear.DRIVE
    car, log = _drive(lambda k: op(accelerator=0.5, gear=Gear.NONE), seconds=2.0)
    assert car.gear == Gear.DRIVE and car.speed > 0.5


@pytest.mark.parametrize("dead_time, tau, shift, jerk, settle", [
    (0.0, 0.0, 0.3, None, 0.0), (0.2, 0.05, 0.3, None, 0.25), (0.6, 0.05, 0.3, None, 0.65),
    (0.0, 0.5, 0.3, None, 3.2), (0.6, 0.3, 0.3, None, 2.4),
    (0.0, 0.05, 0.3, 10.0, 0.35),         # default actuator: + 3 m/s^2 / 10 m/s^3
    (0.0, 0.05, 0.3, 1.0, 3.05)])         # a slow actuator jerk limit: 3 s to release a full brake
def test_a_shift_waits_out_the_actuator_dead_time_and_lag(dead_time, tau, shift, jerk, settle):
    """The vehicle delays acceleration requests by its dead time, smooths them with a first-order
    lag and interprets their sign with the gear engaged: the gear is requested only after the
    command has been zero for the dead time plus the actuator's settling beyond the shift time
    (7 tau + largest request / jerk limit - shift), so no braking of the old gear acts in the new one."""
    d = TeleopDriver(TeleopParams(), VP, actuator_dead_time=dead_time, actuator_time_constant=tau,
                     gear_shift_time=shift, actuator_jerk_limit=jerk)
    sent, gear, req_at, zero_from = [], Gear.DRIVE, None, None
    for k in range(600):
        t = T + k * to_ns(0.02)
        o = op(brake=1.0, gear=Gear.DRIVE if k < 50 else Gear.REVERSE)
        o.header.stamp = t
        c, _ = d.command(o, state(speed=0.0, gear=gear), t, 0.1)
        sent.append(c.target_acceleration)
        if c.target_acceleration == 0.0 and zero_from is None:
            zero_from = k
        if c.target_acceleration != 0.0:
            zero_from = None
        if c.gear_request == Gear.REVERSE and req_at is None:
            req_at = k
            assert (k - zero_from) * 0.02 >= settle - 1e-9 and (k - zero_from) * 0.02 < settle + 0.02 + 1e-9
    assert req_at is not None


def test_settle_time_covers_every_request_and_rejects_a_zero_jerk_limit():
    strong = TeleopParams(inactive_deceleration=5.0)
    d = TeleopDriver(strong, VP, actuator_time_constant=0.0, gear_shift_time=0.0, actuator_jerk_limit=1.0)
    assert d._settle == pytest.approx(5.0)                       # the inactive braking is the largest request
    with pytest.raises(ValueError, match="jerk_limit"):
        TeleopDriver(TeleopParams(), VP, actuator_jerk_limit=0.0)
