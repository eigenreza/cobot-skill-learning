import numpy as np
from cobot.mode_coverage import lateral_choices


def test_lateral_choices_are_rotation_invariant_and_keep_neutral():
    chunks = np.zeros((3, 8, 3))
    chunks[0, :, 1] = .4
    chunks[1, :, 1] = -.4
    np.testing.assert_array_equal(lateral_choices(chunks, 0), [1, -1, 0])
    angle = .73
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    rotated = chunks.copy()
    rotated[:, :, :2] = chunks[:, :, :2] @ rotation.T
    np.testing.assert_array_equal(lateral_choices(rotated, angle), [1, -1, 0])
