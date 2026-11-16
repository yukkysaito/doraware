"""Runs the HELIOS++ surveys that ``doraware dataset helios`` (recording/helios.py) wrote, in the
Python environment HELIOS++ is installed in (``pyhelios``; it does not import doraware):

    <helios python> helios_runner.py WORK_DIR WORKERS     # every WORK_DIR/survey_<frame>.xml
    <helios python> helios_runner.py --data-dir           # where pyhelios keeps its scanners

For each survey it writes ``WORK_DIR/frame_<frame>.npz``: ``meas`` (one row per return:
x, y, z of the hit in the map frame, the beam's origin, its direction, intensity, echo width,
number of returns, return number, full-waveform index, hit object id, classification, GPS time;
pyhelios.outputToNumpy's columns) and ``traj`` (the scanner's trajectory: x, y, z, GPS time, roll,
pitch, yaw). HELIOS++ (GPL-3.0-or-later / LGPL-3.0-or-later) is not part of doraware: it is an
optional external tool, run as a separate process.
"""
import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor


def _one(survey: str):
    import numpy as np
    import pyhelios
    pyhelios.loggingSilent()
    work = os.path.dirname(survey)
    data = os.path.join(os.path.dirname(pyhelios.__file__), "data")
    b = pyhelios.SimulationBuilder(survey, [data, work], os.path.join(work, "helios_out"))
    b.setNumThreads(2)
    b.setFinalOutput(True)
    b.setExportToFile(False)
    b.setRebuildScene(True)
    sim = b.build()
    sim.start()
    meas, traj = pyhelios.outputToNumpy(sim.join())
    frame = os.path.basename(survey)[len("survey_"):-len(".xml")]
    np.savez(os.path.join(work, f"frame_{frame}.npz"), meas=meas, traj=traj)
    return frame, len(meas)


def main() -> int:
    if sys.argv[1:] == ["--data-dir"]:
        import pyhelios
        print(os.path.join(os.path.dirname(pyhelios.__file__), "data"))
        return 0
    work, workers = sys.argv[1], int(sys.argv[2])
    surveys = sorted(glob.glob(os.path.join(work, "survey_*.xml")))
    with ProcessPoolExecutor(workers) as ex:
        for frame, n in ex.map(_one, surveys):
            print(f"frame {frame}: {n} returns", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
