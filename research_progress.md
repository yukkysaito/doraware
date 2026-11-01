# Research progress (findings)

- **Dora 1.1.0** (pip `dora-rs`/`dora-rs-cli`): Python `Node.next(timeout)` returns an `ERROR` event with
  "Timeout" on timeout; inputs accept `{source, queue_size}`; env vars are inherited from `dora run`;
  concurrent `dora run` instances work. Pitfalls found: (1) large (SHM) payloads are lost if the sender
  exits before receivers map them; (2) a dataflow without traffic for ~120 s is stopped (`STOP MANUAL`),
  a `dora/timer/secs/5` heartbeat prevents it.
- **Godot 4.7.2 + Jolt**: lockstep by blocking inside `_physics_process` with `--fixed-fps`; single Jolt
  worker thread is ~3x faster for one small body (thread sync cost) and bit-identical; GUI and headless
  physics are bit-identical.
- **Planner**: 107 fixed scenarios (13 categories) + seeded random; expectations in `Expectation`;
  deterministic expansion budget, wall-clock limit 20 s (raised to 120 s for parallel closed loops).
  Plans arcs at exactly `max_steer_angle` → tracking needs a steering control margin.
- **MPC**: LTV with z=[x,y,ψ,v,δ,a], u=[δ̇,j]; OSQP solve ~0.25 ms median for N=30.
- **Vehicle**: steady-state curvature of the Godot car = kinematic within 0.3 % at ≤1.5 m/s full lock.
