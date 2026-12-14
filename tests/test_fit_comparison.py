"""Changing worker count must never move the boundaries of rendered segments."""

import itertools

import numpy as np

from assembly import fit_comparison as video


def test_worker_count_changes_parallelism_only(tmp_path, monkeypatch):
    workers = []
    partitions = []

    class Pool:
        def __init__(self, max_workers, mp_context):
            workers.append(max_workers)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, fn, pieces):
            assert fn is video.segment
            partitions.append([(start, stop) for _, start, stop, _ in pieces])
            for folder, start, stop, traces in pieces:
                assert folder == tmp_path
                np.testing.assert_array_equal(traces[0], np.arange(start, stop))
                np.testing.assert_array_equal(traces[1], -np.arange(start, stop))
                yield start, stop

    monkeypatch.setattr(video, "ProcessPoolExecutor", Pool)
    data = {
        "baseline": {"poses": np.arange(video.STEPS)},
        "shifted": {"poses": -np.arange(video.STEPS)},
    }
    for jobs in (1, 4, 6, 8, 12):
        video.renders(tmp_path, data, jobs)
    assert workers == [1, 4, 6, 8, 8]
    boundaries = [0, 57, 113, 169, 225, 281, 337, 393, 449]
    assert partitions == [list(itertools.pairwise(boundaries))] * len(workers)
