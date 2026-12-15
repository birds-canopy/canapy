# Licence: BSD-3-Clause
import types

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from dashboard.view.helpers import dataset_info_badge


@pytest.mark.parametrize("silence_annotated", [True, False])
def test_both_durations_are_shown(tmp_path, config, silence_annotated):
    path = tmp_path / "song.wav"
    sf.write(str(path), np.zeros(8000 * 90), 8000)
    rows = [("A", 0.0, 20.0), ("B", 30.0, 55.0)]
    if silence_annotated:
        rows.append((config.transforms.annots.silence_tag, 20.0, 30.0))
    df = pd.DataFrame(rows, columns=["label", "onset_s", "offset_s"]).assign(notated_path=str(path))

    html = dataset_info_badge(types.SimpleNamespace(
        corpus=types.SimpleNamespace(dataset=df), config=config)).object

    assert "<b>2</b> samples" in html
    assert "<b>45.0s</b> without silence" in html
    assert "<b>1m 30s</b> of audio" in html


def test_an_unreadable_file_counts_up_to_its_last_annotation(config):
    df = pd.DataFrame({"label": ["A"], "onset_s": [1.0], "offset_s": [5.0], "notated_path": ["gone.wav"]})
    html = dataset_info_badge(types.SimpleNamespace(
        corpus=types.SimpleNamespace(dataset=df), config=config)).object
    assert "<b>5.0s</b> of audio" in html
