# Author: Axel Arnaud
# Licence: BSD-3-Clause
"""Applying a species preset or a config file from the Settings page."""
import copy
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

import config as config_package
from canapy.annotator.synannotator import SynAnnotator
from config import default_config
from config.config import Config
from dashboard.controler.base import Controler
from dashboard.view.settings.settings_dash import SettingsDashboard, _fitting_n_fft

CONFIGS = Path(config_package.__file__).parent
PRESETS = sorted((CONFIGS / "presets").glob("*.toml"))


def _preset(name):
    return next(p for p in PRESETS if p.stem == name)


def _settings(tmp_path, rate, from_terminal=False):
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    for i in range(4):
        sf.write(data / f"song{i}.wav", 0.1 * rng.standard_normal(rate), rate)
        pd.DataFrame(
            {"wave": f"song{i}.wav", "start": [0.1, 0.5], "end": [0.3, 0.8], "syll": ["a", "b"]}
        ).to_csv(data / f"song{i}.csv", index=False)
    ctl = Controler(
        dashboard=None, annots_directory=data, audio_directory=data,
        output_directory=tmp_path / "out", spec_directory=tmp_path / "out" / "spec",
        annotators=["syn-esn"], config_path=CONFIGS / "default" / "default.config.toml",
    )
    if not from_terminal:
        ctl.files_sampling_rate = rate
        ctl.config.data["transforms"]["audio"]["sampling_rate"] = rate
    return SettingsDashboard(types.SimpleNamespace(controler=ctl)), ctl


def _apply(settings, name):
    settings._selected_preset_path = _preset(name)
    settings._apply_preset(None)


@pytest.mark.parametrize("path", PRESETS, ids=lambda p: p.stem)
def test_presets_are_complete_numbers(path):
    preset = Config.from_file(path)
    assert set(default_config.data["transforms"]["annots"]) <= set(preset.data["transforms"]["annots"])
    audio = preset.data["transforms"]["audio"]
    assert audio["fmin"] < audio["fmax"] <= audio["sampling_rate"] / 2
    assert audio["n_fft"] >= audio["win_length"] * audio["sampling_rate"]
    for key in ("sr", "leak", "iss", "isd", "isd2", "ridge"):
        assert isinstance(preset.data["model"]["syn"][key], float)
    SynAnnotator(preset)


@pytest.mark.parametrize("path", PRESETS, ids=lambda p: p.stem)
def test_the_whole_preset_reaches_the_config(tmp_path, path):
    preset = Config.from_file(path).data
    settings, ctl = _settings(tmp_path, preset["transforms"]["audio"]["sampling_rate"])
    _apply(settings, path.stem)
    applied = ctl.config.data
    assert applied["transforms"] == preset["transforms"]
    assert applied["model"] == preset["model"]
    assert applied["segmentation"]["band"] == [
        preset["transforms"]["audio"][k] for k in ("fmin", "fmax")]
    assert settings.status.alert_type == "success"


@pytest.mark.parametrize("from_terminal", [False, True])
def test_the_rate_of_the_recordings_is_kept(tmp_path, from_terminal):
    settings, ctl = _settings(tmp_path, 96000, from_terminal)
    _apply(settings, "bengalese_finch")
    audio = ctl.config.transforms.audio
    assert audio.sampling_rate == 96000
    assert audio.n_fft == 1024  # 10 ms are 960 samples
    assert settings.status.alert_type == "warning"
    for pane in (settings.status, settings._preset_status):
        assert "32000 Hz" in pane.object and "96000 Hz" in pane.object
        assert "will be missed" not in pane.object


def test_warns_about_the_missing_high_frequencies(tmp_path):
    settings, ctl = _settings(tmp_path, 32000)
    _apply(settings, "infant_marmoset")
    assert "will be missed" in settings.status.object
    assert ctl.config.transforms.audio.fmax == 16000


def test_refuses_a_preset_above_the_recordings(tmp_path):
    settings, ctl = _settings(tmp_path, 44100)
    before = copy.deepcopy(ctl.config.data)
    _apply(settings, "mouse_binary_classification")
    assert "Error" in settings._preset_status.object
    assert ctl.config.data == before


def test_spectrograms_are_recomputed_only_if_the_audio_changed(tmp_path):
    settings, ctl = _settings(tmp_path, 44100)
    _apply(settings, "canary_syllables")
    assert ctl._audio_params_dirty

    ctl._audio_params_dirty = False
    _apply(settings, "canary_syllables")
    assert not ctl._audio_params_dirty


def test_a_config_file_is_handled_like_a_preset(tmp_path):
    settings, ctl = _settings(tmp_path, 44100)
    path = tmp_path / "mine.toml"
    path.write_text(
        "[transforms.audio]\nsampling_rate=48000\n[segmentation]\nband=[700, 5000]\nhop=0.001\n")
    settings.config_path_input.value = str(path)
    settings._load_config(None)
    assert "48000 Hz" in settings.config_load_status.object
    assert ctl.config.transforms.audio.sampling_rate == 44100
    assert ctl.config.segmentation.band == [700, 5000]
    assert ctl.config.segmentation.hop == 0.001


def test_n_fft_grows_only_when_too_short():
    assert _fitting_n_fft(2048, 0.02, 44100) == 2048
    assert _fitting_n_fft(512, 0.01, 96000) == 1024
