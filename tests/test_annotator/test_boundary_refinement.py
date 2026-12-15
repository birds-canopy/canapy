# Licence: BSD-3-Clause
"""Boundary refinement: bounds moved to the edges of the sound."""
import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from canapy.annotator.commons.boundary_refinement import (
    refine_annots,
    refinement_window,
    tune_refinement,
)
from canapy.annotator.base import Annotator
from canapy.annotator.synannotator import SynAnnotator
from canapy.corpus import Corpus

RATE = 44100
SOUNDS = [(0.2, 0.4), (0.6, 0.8)]


@pytest.fixture()
def song(tmp_path):
    """One second of faint noise with two loud 2 kHz tones."""
    times = np.arange(RATE) / RATE
    audio = np.random.default_rng(0).normal(0, 1e-4, RATE)
    for start, end in SOUNDS:
        loud = (times >= start) & (times < end)
        audio[loud] += 0.5 * np.sin(2 * np.pi * 2000 * times[loud])
    path = tmp_path / "song.wav"
    sf.write(path, audio, RATE)
    return str(path)


def annots(path, *segments):
    return pd.DataFrame(
        [(label, start, end, path) for label, start, end in segments],
        columns=["label", "onset_s", "offset_s", "notated_path"],
    )


def predicted(df, config):
    c = Corpus.from_df(df, config=config)
    frames = pd.DataFrame({"notated_path": [df.notated_path.iloc[0]] * 101})
    return c.register_data_resource("frames_predictions", frames)


@pytest.mark.parametrize(
    "hop, leak, expected",
    [(0.01, 0.1, 0.1), (0.005, "0.218", 0.02), (0.002, 0.5, 0.005), (0.01, 1e-3, 0.8)],
)
def test_window_is_the_closest_to_the_time_constant(hop, leak, expected):
    assert refinement_window(hop, leak) == expected


def test_bounds_go_to_the_sound_edges(song, config):
    late = annots(song, ("A", 0.22, 0.42), ("B", 0.62, 0.82))
    refined = refine_annots(late, song, 0.1, config.transforms.audio)
    assert refined.label.tolist() == ["A", "B"]
    np.testing.assert_allclose(refined[["onset_s", "offset_s"]], SOUNDS, atol=0.003)


def test_edge_out_of_the_window_leaves_the_bound(song, config):
    late = annots(song, ("A", 0.28, 0.4))
    refined = refine_annots(late, song, 0.02, config.transforms.audio)
    assert abs(refined.onset_s[0] - 0.28) <= 0.01


def test_shared_bound_stays(song, config):
    touching = annots(song, ("A", 0.22, 0.41), ("B", 0.41, 0.82))
    refined = refine_annots(touching, song, 0.1, config.transforms.audio)
    assert refined.offset_s[0] == refined.onset_s[1] == 0.41


def test_no_annotation(song, config):
    assert refine_annots(annots(song), song, 0.1, config.transforms.audio).empty


def test_kept_only_if_the_error_goes_down(song, config):
    gold = annots(song, ("A", 0.2, 0.4), ("B", 0.6, 0.8))
    late = annots(song, ("A", 0.23, 0.43), ("B", 0.63, 0.83))
    predictions = predicted(late, config)

    window, refined = tune_refinement(
        predicted(gold, config), predictions, config, leak=0.1
    )
    assert window == 0.1
    np.testing.assert_allclose(
        refined.dataset[["onset_s", "offset_s"]], SOUNDS, atol=0.003
    )
    assert refined.data_resources.keys() == predictions.data_resources.keys()

    # the reference itself is off the sound: following the sound would be worse
    window, unchanged = tune_refinement(predictions, predictions, config, leak=0.1)
    assert window is None
    assert unchanged is predictions


@pytest.fixture()
def fitted(corpus):
    return SynAnnotator(config=corpus.config).fit(corpus)


def fake_tuning(monkeypatch, window):
    """Impose the outcome of the tuning, and count the calls."""
    calls = []

    def tune(train_corpus, predictions, config, leak):
        calls.append(leak)
        return window, predictions

    monkeypatch.setattr("canapy.annotator.synannotator.tune_refinement", tune)
    return calls


def test_the_choice_holds_until_the_next_fit(fitted, corpus, monkeypatch, tmp_path):
    calls = fake_tuning(monkeypatch, 0.1)
    raw = fitted.predict(corpus)
    fitted.tune_refinement(corpus, raw)
    refined = fitted.predict(corpus)
    assert not np.array_equal(refined.dataset.onset_s, raw.dataset.onset_s)

    # already refined predictions are not tuned again
    assert fitted.tune_refinement(corpus, refined) is refined
    assert len(calls) == 1

    fitted.to_disk(tmp_path / "model")
    assert Annotator.from_disk(tmp_path / "model").refinement_window == 0.1

    assert fitted.fit(corpus).refinement_window is None


def test_it_can_be_disabled(fitted, corpus, monkeypatch):
    calls = fake_tuning(monkeypatch, 0.1)
    annots_config = corpus.config.data["transforms"]["annots"]
    monkeypatch.setitem(annots_config, "boundary_refinement", False)

    fitted.tune_refinement(corpus, fitted.predict(corpus))

    assert not calls
    assert fitted.refinement_window is None
