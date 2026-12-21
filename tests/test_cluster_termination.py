"""Clustering must finish even when no threshold yields the target count."""

import math

import pytest

from aqme import filter as filters


@pytest.mark.parametrize("distances,n_mols,target,expected", [
    ([0.0] * 6, 4, 3, 1),
    ([1.0] * 6, 4, 2, 1),
    ([1.0] * 6, 4, 3, 4),
    ([0.5, 3.0, 3.0], 3, 2, 2),
    ([0.5, 3.0, 3.0], 3, 99, 3),
    ([0.5, 3.0, 3.0], 3, 1, 1),
    ([1e-300, 1e300, 1e300], 3, 2, 2),
    ([], 1, 1, 1),
    ([], 0, 1, 0),
])
def test_search_terminates_and_returns_valid_partition(
    monkeypatch, distances, n_mols, target, expected
):
    original = filters.Butina.ClusterData
    calls = []
    limit = math.ceil(math.log2(len(set(distances) | {0.0}) + 1))

    def bounded(*args, **kwargs):
        calls.append(args[2])
        assert len(calls) <= limit
        return original(*args, **kwargs)

    monkeypatch.setattr(filters.Butina, "ClusterData", bounded)
    clusters = filters.adjust_cluster_threshold(distances, n_mols, target)
    assert len(clusters) == expected
    assert sorted(index for cluster in clusters for index in cluster) == list(range(n_mols))
    assert len(calls) == len(set(calls))


@pytest.mark.parametrize("distance", [float("nan"), float("inf"), -1.0])
def test_invalid_distances_are_rejected(distance):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        filters.adjust_cluster_threshold([distance], 2, 1)


def test_zero_target_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        filters.adjust_cluster_threshold([1.0], 2, 0)
