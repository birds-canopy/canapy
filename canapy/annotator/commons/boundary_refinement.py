# Author : Axel Arnaud
# Licence: BSD-3-Clause
"""Boundary refinement: predicted bounds moved to the nearest edge of the sound itself.

Around each bound, an Otsu threshold splits the amplitude envelope into sound
and silence; the bound goes to the closest crossing of that threshold.
"""
import logging

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, sosfiltfilt

from ...corpus import Corpus
from ...segmentation.otsu import otsu
from ...timings import seconds_to_audio, seconds_to_frames
from ...transforms.commons.audio import load_audio

logger = logging.getLogger("canapy")

ENVELOPE_HOP = 0.0005
ENVELOPE_WIN = 0.002
N_BINS = 64
MIN_POINTS = 4
CONTACT = 1e-6
WINDOWS = (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08,
           0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8)


def refinement_window(hop_length, leak):
    """Search window (s): the closest of ``WINDOWS`` to the ESN time constant."""
    time_constant = float(hop_length) / float(leak)
    return min(WINDOWS, key=lambda w: abs(np.log(w) - np.log(time_constant)))


def amplitude_envelope(audio, sampling_rate, fmin, fmax):
    """Times (s) and RMS amplitude (dB) of the audio between fmin and fmax."""
    # the band has to stay strictly between 0 and Nyquist
    band = np.clip([float(fmin), float(fmax)], 1.0, 0.499 * sampling_rate)
    second_order_sections = butter(
        4, band, btype="band", fs=sampling_rate, output="sos"
    )
    audio = sosfiltfilt(second_order_sections, audio).astype("float32")

    hop = int(round(ENVELOPE_HOP * sampling_rate))
    win = int(round(ENVELOPE_WIN * sampling_rate))
    rms = np.sqrt(np.mean(sliding_window_view(audio, win)[::hop] ** 2, axis=1))
    times = (np.arange(len(rms)) * hop + win / 2) / sampling_rate
    return times, 20 * np.log10(rms + 1e-10)


def _nearest_edge(bound, direction, times, envelope, window):
    """Closest rise (direction=1) or fall (-1) to the bound, else the bound itself."""
    start, end = np.searchsorted(times, [bound - window / 2, bound + window / 2])
    if end - start < MIN_POINTS:
        return bound
    threshold, _ = otsu(envelope[start:end], n_bins=N_BINS)
    loud = envelope[start:end] >= threshold
    edges = start + np.flatnonzero(np.diff(loud.astype(int)) == direction)
    if not len(edges):
        return bound
    edge_times = (times[edges] + times[edges + 1]) / 2
    return float(edge_times[np.argmin(np.abs(edge_times - bound))])


def refine_boundaries(onsets, offsets, times, envelope, window):
    """Sorted bounds moved to the edges of the envelope.

    A bound shared by two touching segments has no silence to look for and
    stays in place. A segment never starts before the end of the previous one.
    """
    new_onsets, new_offsets = onsets.copy(), offsets.copy()
    touching = np.abs(onsets[1:] - offsets[:-1]) < CONTACT
    for i in np.flatnonzero(~np.r_[False, touching]):
        new_onsets[i] = _nearest_edge(onsets[i], 1, times, envelope, window)
    for i in np.flatnonzero(~np.r_[touching, False]):
        new_offsets[i] = _nearest_edge(offsets[i], -1, times, envelope, window)

    previous_end = 0.0
    for i in range(len(onsets)):
        new_onsets[i] = max(new_onsets[i], previous_end)
        if new_offsets[i] <= new_onsets[i]:
            new_onsets[i], new_offsets[i] = onsets[i], offsets[i]
        previous_end = new_offsets[i]
    return new_onsets, new_offsets


def refine_annots(annots, notated_path, window, audio_config):
    """Annotations of one audio file, with their bounds refined."""
    if annots.empty:
        return annots
    rate = audio_config.sampling_rate
    times, envelope = amplitude_envelope(
        load_audio(notated_path, rate), rate, audio_config.fmin, audio_config.fmax
    )
    annots = annots.sort_values("onset_s").reset_index(drop=True)
    annots["onset_s"], annots["offset_s"] = refine_boundaries(
        annots["onset_s"].to_numpy(float),
        annots["offset_s"].to_numpy(float),
        times,
        envelope,
        window,
    )
    return annots


def _frame_labels(annots, n_frames, config):
    audio = config.transforms.audio
    frame_size = seconds_to_audio(audio.hop_length, audio.sampling_rate)
    starts = seconds_to_frames(annots["onset_s"], frame_size, audio.sampling_rate)
    ends = seconds_to_frames(annots["offset_s"], frame_size, audio.sampling_rate)
    frames = np.full(n_frames, config.transforms.annots.silence_tag, dtype=object)
    for start, end, label in zip(starts, ends, annots["label"]):
        frames[start:end] = label
    return frames


def tune_refinement(train_corpus, predictions, config, leak):
    """Decide from the training files whether the refinement helps.

    It is kept only if it lowers the frame error rate, averaged over the
    training files. Returns ``(window, predictions)``: the window to use from
    now on and the refined predictions, or None and the predictions unchanged.
    """
    audio = config.transforms.audio
    window = refinement_window(audio.hop_length, leak)
    n_frames = predictions.data_resources["frames_predictions"].groupby("notated_path").size()
    gold_annots = dict(list(train_corpus.dataset.groupby("notated_path")))

    gains = []
    refined_annots = []
    for path, annots in predictions.dataset.groupby("notated_path", sort=False):
        refined = refine_annots(annots, path, window, audio)
        refined_annots.append(refined)
        if path in gold_annots:
            gold, before, after = (
                _frame_labels(df, n_frames[path], config)
                for df in (gold_annots[path], annots, refined)
            )
            gains.append(np.mean(before != gold) - np.mean(after != gold))

    if sum(gains) <= 0:
        logger.info("Boundary refinement rejected on the training set.")
        return None, predictions

    logger.info(f"Boundary refinement kept (window: {window * 1000:g} ms).")
    refined_corpus = Corpus.from_df(pd.concat(refined_annots), config=config)
    refined_corpus.data_resources = predictions.data_resources
    return window, refined_corpus
