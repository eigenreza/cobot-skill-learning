import numpy as np

from cobot.datasets import chunk_indices, nested_subsets


def test_chunks_never_cross_episode_end():
    indices = chunk_indices(np.array([2, 5]), 4)
    assert indices.tolist() == [[0, 1, 1, 1], [1, 1, 1, 1], [2, 3, 4, 4],
                               [3, 4, 4, 4], [4, 4, 4, 4]]


def test_nested_subsets_preserve_order_and_membership():
    groups = nested_subsets(list(range(200)))
    assert set(groups) == {10, 25, 50, 100, 200}
    assert all(groups[n] == list(range(n)) for n in groups)
