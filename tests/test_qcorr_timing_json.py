"""Preserved cclib timing metadata must remain JSON serializable."""

import json
from datetime import timedelta

import numpy as np

from aqme.qcorr_utils import _convert_and_save_json


def test_timing_and_numpy_metadata_are_serialized_without_changing_source(tmp_path):
    data = {"metadata": {"cpu_time": [timedelta(seconds=47.2)], "wall_time": [timedelta(minutes=1)]},
            "scalar": np.float32(2.5), "array": np.array([1.0, 2.0])}
    _convert_and_save_json(data, str(tmp_path / "calculation.log"))
    stored = json.loads((tmp_path / "calculation.json").read_text())
    assert stored["metadata"] == {"cpu_time": [47.2], "wall_time": [60.0]}
    assert stored["scalar"] == 2.5
    assert stored["array"] == [1.0, 2.0]
    assert isinstance(data["metadata"]["cpu_time"][0], timedelta)
