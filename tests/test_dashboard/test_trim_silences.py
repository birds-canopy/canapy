# Licence: BSD-3-Clause
"""Trimming the silences of a dataset loaded after another one."""
import types

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import dashboard.controler.base as base
from dashboard.controler.base import Controler
from dashboard.view.loaddata.load_data_dash import LoadDataDashboard

SR = 8000


def make_dataset(folder, silence_s):
    """Four songs: a silence, then one second of A and one of B."""
    folder.mkdir()
    for i in range(4):
        name = f"{folder.name}_{i}"
        sf.write(str(folder / f"{name}.wav"), np.zeros(int((silence_s + 2) * SR)), SR)
        pd.DataFrame({
            "wave": f"{name}.wav",
            "start": [silence_s, silence_s + 1],
            "end": [silence_s + 1, silence_s + 2],
            "syll": ["A", "B"],
        }).to_csv(folder / f"{name}.csv", index=False)
    return folder


@pytest.fixture()
def controler(tmp_path):
    dashboard = types.SimpleNamespace(switch_panel=lambda: None)
    return Controler(dashboard=dashboard, output_directory=tmp_path / "out")


def load(controler, folder):
    sidebar = types.SimpleNamespace(on_data_loaded=lambda: None)
    page = LoadDataDashboard(types.SimpleNamespace(controler=controler, sidebar=sidebar))
    page.mode_selector.value = "combined"
    page.combined_input.value = str(folder)
    page._load_data(None)
    assert page.global_status.alert_type == "success", page.global_status.object


def test_the_trim_works_on_the_dataset_loaded_last(controler, tmp_path):
    load(controler, make_dataset(tmp_path / "first", silence_s=0.5))
    controler.trim_silences_hard(0.1)

    load(controler, make_dataset(tmp_path / "second", silence_s=6))
    assert controler._compute_original_silence_ratio()[0] == pytest.approx(0.75)

    controler.trim_silences_hard(0.5)
    files = {base.Path(p).stem for p in controler.corpus.dataset["notated_path"]}
    assert files == {f"second_{i}" for i in range(4)}
    assert controler._compute_silence_ratio()[0] == pytest.approx(0.5, abs=0.01)
