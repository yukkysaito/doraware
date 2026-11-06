"""The desktop app (``doraware`` without a command): a menu in the simulator's window
to pick a world to drive or a scenario to watch, prepare worlds, and switch between
them from inside a run (Esc). Each drive or scenario is an ordinary run
(``evaluation.suite.runner.run_scenario``), recorded and judged as on the command line."""
