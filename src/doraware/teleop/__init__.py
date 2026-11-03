"""Manual driving (teleoperation): a human operator drives the vehicle.

* ``OperatorInput`` (interfaces/control.py) is the device-independent input:
  steering wheel, pedals, gear selector, indicator lever, hazard switch.
* ``node.py`` (node ``teleop``) turns it into ``ControlCommand`` and
  ``VehicleSignalCommand`` (``driver.py``), in place of planning and control
  (``dataflows/manual.yml``).
* Devices: the simulator GUI's keyboard (``sim_bridge/operator_input``) and
  ``scripted/`` (a timed script, for tests and demos). A joystick is another
  node that publishes ``OperatorInput``.
"""
