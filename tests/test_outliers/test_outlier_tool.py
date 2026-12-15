# Licence: BSD-3-Clause
import types

import numpy as np
import pandas as pd
import pytest

from canapy.outliers.base import _best_shift
from dashboard.view.preprocess.outliers import OutlierTool


@pytest.mark.parametrize("accuracy, expected", [
    ([0.5, 1.0, 1.0, 1.0, 0.2, 0.1], 2),  # middle of the plateau
    ([1.0, 0.5, 1.0, 1.0, 1.0, 0.1], 3),  # longest plateau
    ([0.1, 0.9, 0.2, 0.2, 0.1, 0.1], 1),
    ([1.0, 1.0, 1.0, 0.5, 0.2, 1.0], 5),  # no shift needed
])
def test_best_shift_among_equally_good_ones(accuracy, expected):
    assert _best_shift(np.array(accuracy), zero=5) == expected


def test_shifting_a_file_keeps_the_corrections_of_the_others(config):
    tool = OutlierTool(types.SimpleNamespace(controler=types.SimpleNamespace(config=config)))
    tool.outliers = pd.DataFrame({"key": ["a::1", "b::1", "c::1"],
                                  "notated_path": ["a", "b", "c"]})
    tool.table.value = pd.DataFrame({"label": ["A", "B", "C"], "sounds like": ["B", "C", "A"],
                                     "correction": ["B", "", "A"]})
    tool.drop_file("a")

    assert tool._corrections() == {"c::1": "A"}
    assert list(tool.outliers["key"]) == ["b::1", "c::1"]
    assert tool.save_btn.name == "Save 1 correction"
    assert tool.tabs._names == ["1. UMAP map", "2. Shifted files (0)", "3. Labels to check (2)"]
