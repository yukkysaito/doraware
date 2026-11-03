"""Dora node: scripted operator. Publishes ``OperatorInput`` from ``teleop.script``.

One message per ``vehicle_state`` (stamped like it), so the teleop node finds
the input of each of its ticks; the script is a pure function of sim time,
which makes scripted manual drives deterministic (tests, demos).
"""
from __future__ import annotations

from doraware.core.node import NodeRuntime
from doraware.interfaces import VehicleState
from doraware.teleop.scripted.script import OperatorScript


def main() -> None:
    rt = NodeRuntime("scripted_operator", {"vehicle_state": VehicleState})
    script = OperatorScript(rt.cfg["teleop"]["script"])
    for ev in rt.events():
        if ev["type"] != "INPUT" or ev["id"] != "vehicle_state":
            continue
        t_ns = rt.decode(ev).header.stamp
        msg = script.at(t_ns)
        msg.header = rt.header(t_ns, "operator_input", frame_id="base_link")
        rt.send("operator_input", msg)


if __name__ == "__main__":
    main()
