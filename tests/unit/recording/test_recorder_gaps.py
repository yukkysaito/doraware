"""The recorder reports messages lost on the way (recording/node.py: SequenceGaps)."""
from doraware.recording.node import SequenceGaps


def test_missing_sequence_ids_are_counted_per_topic():
    g = SequenceGaps()
    for s in (1, 2, 3, 5, 6, 9):
        g.add("lidar_points", s)
    for s in (2, 3):                      # the first one lost
        g.add("camera_image", s)
    for s in (1, 2, 3, 1, 2):             # a restarted sender starts again: not a loss
        g.add("planning_result", s)
    assert g.missing == {"lidar_points": 3, "camera_image": 1}
