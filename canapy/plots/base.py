# Author: Nathan Trouvain at 11/07/2023 <nathan.trouvain<at>inria.fr>
# Licence: BSD-3-Clause
# Copyright: Nathan Trouvain
import pathlib
import itertools

import numpy as np
import librosa as lbr
import matplotlib.pyplot as plt
import matplotlib.figure
import matplotlib.patches

from bokeh.plotting import figure
from bokeh.models import ColumnDataSource
from bokeh.models import LinearColorMapper, LogColorMapper, BasicTicker, LogTicker
from bokeh.models import ColorBar
from bokeh.models import WheelZoomTool

from ..timings import seconds_to_audio

# from transparent to blue, for a light or a dark page
_BLUES = tuple(f"#2f74c8{alpha:02x}" for alpha in range(256))

CONTEXT_S = 0.5  # on each side of a segment shown among its neighbours
TICK_FONTSIZE = 12  # of the segment thumbnails, shown at about half their size
TICK_COLOUR = "#838992"  # readable on a light and on a dark page


def plot_bokeh_confusion_matrix(cm, classes=None, title=None, scale="linear"):

    if classes is None:
        classes = [str(i) for i in range(cm.shape[0])]
    else:
        classes = list(classes)

    if "TRASH" in classes:
        idx = classes.index("TRASH")
        new_order = [i for i in range(len(classes)) if i != idx] + [idx]
        classes = [classes[i] for i in new_order]
        cm = cm[np.ix_(new_order, new_order)]

    n = len(classes)

    data = ColumnDataSource(
        {
            "xlabel": [u for u, v in itertools.product(classes, classes)],
            "ylabel": [v for u, v in itertools.product(classes, classes)],
            "confusion": cm.T.ravel(),
        }
    )

    if scale == "log":
        positive = cm[cm > 0]
        low = float(positive.min()) if positive.size else 1e-3
        colormap = LogColorMapper(palette=_BLUES, low=low, high=1)
        ticker = LogTicker()
    else:
        colormap = LinearColorMapper(palette=_BLUES, low=0, high=1)
        ticker = BasicTicker()

    p = figure(
        title=title,
        x_axis_location="above",
        tools="hover,save,wheel_zoom,box_zoom,pan,reset",
        x_range=classes,
        y_range=list(reversed(classes)),
        tooltips=[("True", "@ylabel"), ("Predicted", "@xlabel"), ("Recall", "@confusion{0.000}")],
        active_scroll="wheel_zoom",
        active_drag="box_zoom",
        sizing_mode="stretch_both",
        output_backend="svg",
    )

    p.grid.grid_line_color = None
    p.axis.major_label_text_font_size = "10px"
    p.axis.major_label_standoff = 0
    p.xaxis.major_label_orientation = np.pi / 2
    p.xaxis.axis_label = "Predicted"
    p.yaxis.axis_label = "True label"
    p.axis.axis_label_text_font_size = "11px"
    p.axis.axis_label_standoff = 8

    p.rect(
        "xlabel",
        "ylabel",
        1,
        1,
        source=data,
        line_color=None,
        color={"field": "confusion", "transform": colormap},
    )

    color_bar = ColorBar(
        color_mapper=colormap,
        ticker=ticker,
        label_standoff=12,
        border_line_color=None,
        location=(0, 0),
    )

    p.add_layout(color_bar, "right")

    return p


def plot_bokeh_label_count(df):

    s = df.groupby("label")["label"].count()
    s.sort_values(ascending=False, inplace=True)

    data = ColumnDataSource({"x": s.index.values.tolist(), "top": s})

    p = figure(
        title="Misclassified samples count",
        tools="hover,save",
        x_range=s.index.values.tolist(),
        height=350,
        tooltips=[("class", "@x"), ("", "@top")],
        output_backend="svg",
    )

    p.xaxis.major_label_orientation = np.pi / 3

    p.vbar(x="x", top="top", width=0.9, source=data)

    return p, s


def frequency_ticks(fmin, fmax):
    """Round frequencies (Hz) to mark between fmin and fmax, the same for every plot.

    Octaves (1k, 2k, 4k, 8k), evenly spaced on a mel axis, or round steps when the band
    holds less than three of them.
    """
    octaves = [1000.0 * 2 ** n for n in range(-5, 9)]
    ticks = [f for f in octaves if fmin <= f <= fmax]
    if len(ticks) >= 3:
        return ticks[-4:]
    span = fmax - fmin
    steps = [m * 10.0 ** e for e in range(0, 6) for m in (1, 2, 5)]
    step = next((s for s in steps if span / s <= 4.5), steps[-1])
    return [float(f) for f in np.arange(np.ceil(fmin / step) * step, fmax + 1e-6, step)]


def _frequency_label(freq_hz):
    return f"{freq_hz / 1000:g}k" if freq_hz >= 1000 else f"{freq_hz:g}"


def _mel_rows(freqs, n_mels, fmin, fmax):
    """Rows of a mel spectrogram at which these frequencies sit."""
    low, high = lbr.hz_to_mel(fmin), lbr.hz_to_mel(fmax)
    # n_mels filters, centered between the two ends of the band
    rows = (lbr.hz_to_mel(np.asarray(freqs)) - low) / (high - low) * (n_mels + 1) - 1
    return np.clip(rows, -0.5, n_mels - 0.5)


def _draw_label_band(ax, annotations, shape, start_s, hop_s):
    """The labels of the annotations over the spectrogram, the segment's own in blue."""
    n_mels, n_frames = shape
    low, height = n_mels * 1.03, n_mels * 0.2
    for onset_s, offset_s, label, is_segment in annotations:
        gap = n_frames * 0.0015  # between two touching labels
        left = max((onset_s - start_s) / hop_s, -0.5) + gap
        right = min((offset_s - start_s) / hop_s, n_frames - 0.5) - gap
        if right <= left:
            continue
        ax.add_patch(matplotlib.patches.Rectangle(
            (left, low), right - left, height, clip_on=False, lw=0,
            fc="#2f6fd0" if is_segment else TICK_COLOUR))
        # a label wider than its box would run over its neighbours
        if is_segment or right - left > n_frames * 0.014 * (len(str(label)) + 0.5):
            ax.text((left + right) / 2, low + height / 2, label, ha="center", va="center_baseline",
                    fontsize=TICK_FONTSIZE - 1, clip_on=False,
                    color="white",
                    fontweight="bold" if is_segment else "normal",
                    bbox=dict(fc="#2f6fd0", ec="none", pad=1) if is_segment else None)


def plot_segment_melspectrogram(
    notated_path,
    onset_s,
    offset_s,
    sampling_rate=16000,
    hop_length=0.01,
    n_fft=2048,
    win_length=0.02,
    fmin=500,
    fmax=8000,
    return_audio=False,
    show_ticks=False,
    x_tick_ref_s=None,
    annotations=None,
):
    """Thumbnail of a segment, in a window of one second or of its own duration.

    With ``annotations``, the ``(onset_s, offset_s, label, is_segment)`` around it: a wider
    picture, half a second on each side of the segment, under a band of their labels.
    """

    audio_file = pathlib.Path(notated_path)
    if audio_file.suffix == ".npy":
        y = np.load(str(audio_file))
    else:
        y, sampling_rate = lbr.load(audio_file, sr=sampling_rate)

    max_length = 1 * sampling_rate
    d = offset_s * sampling_rate - onset_s * sampling_rate
    delta = max(0, (max_length - d)) / 2
    if annotations is not None:
        delta = CONTEXT_S * sampling_rate

    onset_audio = seconds_to_audio(onset_s, sampling_rate)
    offset_audio = seconds_to_audio(offset_s, sampling_rate)

    s_delta = onset_audio - delta
    e_delta = offset_audio + delta

    if s_delta < 0:
        e_delta += -s_delta
    elif e_delta > len(y):
        s_delta -= e_delta - len(y)

    s_delta = max(0, round(s_delta))
    e_delta = min(len(y), round(e_delta))

    full = y[s_delta:e_delta]

    hop_length_samples = seconds_to_audio(hop_length, sampling_rate)
    win_length_samples = min(seconds_to_audio(win_length, sampling_rate), n_fft)

    spec = lbr.feature.melspectrogram(
        y=full,
        sr=sampling_rate,
        n_fft=n_fft,
        win_length=win_length_samples,
        hop_length=hop_length_samples,
        fmin=fmin,
        fmax=fmax,
    )

    spec = lbr.power_to_db(spec)

    fig = matplotlib.figure.Figure(figsize=(4, 1.5) if annotations is None else (9, 1.7))
    ax = fig.subplots()

    # (frame k is centered on k hops)
    sample_onset = (onset_audio - s_delta) / hop_length_samples
    sample_offset = (offset_audio - s_delta) / hop_length_samples

    ax.imshow(spec, origin="lower", cmap="magma", aspect="auto")

    ax.axvline(sample_onset, color="white", linestyle="--", lw=1)
    ax.axvline(sample_offset, color="white", linestyle="--", lw=1)

    ax.axis("off")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.15)
    fig.patch.set_alpha(0)

    if annotations is not None:
        _draw_label_band(ax, annotations, spec.shape, s_delta / sampling_rate,
                         hop_length_samples / sampling_rate)

    if show_ticks:
        n_mels, n_frames = spec.shape
        ax.set_xlim(-0.5, n_frames - 0.5)
        ax.set_ylim(-0.5, n_mels - 0.5)

        # labels outside the picture, large enough for the smallest thumbnails
        text = dict(color=TICK_COLOUR, fontsize=TICK_FONTSIZE, clip_on=False)

        freqs = frequency_ticks(fmin, fmax)
        for freq_hz, row in zip(freqs, _mel_rows(freqs, n_mels, fmin, fmax)):
            ax.axhline(row, color="white", lw=0.8, alpha=0.35)
            ax.text(-0.5 - n_frames * 0.015, row, _frequency_label(freq_hz),
                    va="center", ha="right", **text)

        t_start = s_delta / sampling_rate
        # half the width of a time label
        half = n_frames * (0.075 if annotations is None else 0.035)
        x_onset, x_offset = np.clip([sample_onset, sample_offset], half, n_frames - half)
        if x_offset - x_onset < 2 * half:
            middle = np.clip((x_onset + x_offset) / 2, 2 * half, n_frames - 2 * half)
            x_onset, x_offset = middle - half, middle + half
        for x, t_val in ((x_onset, onset_s - t_start), (x_offset, offset_s - t_start)):
            ax.text(x, -0.5 - n_mels * 0.04, f"{t_val:.2f}s", va="top", ha="center", **text)

    if return_audio:
        sample_only = y[max(0, onset_audio): min(len(y), offset_audio)]
        return (
            fig,
            np.int16(full * np.iinfo(np.int16).max),
            np.int16(sample_only * np.iinfo(np.int16).max),
        )
    else:
        return fig

def segment_melspectrogram_data(
    notated_path,
    onset_s,
    offset_s,
    sampling_rate=16000,
    hop_length=0.01,
    n_fft=2048,
    win_length=0.02,
    fmin=500,
    fmax=8000,
    margin_s=0.5,
):
    """Mel spectrogram around a segment, on the time axis of the file.

    The sibling of ``plot_segment_melspectrogram`` for an interactive plot: it
    returns the array rather than a figure, and its time axis is in seconds of
    the recording, so a boundary read off the picture is already an ``onset_s``.

    ``margin_s`` is the room left on each side of the segment, so a boundary
    can be dragged outside it however long the segment is. The thumbnail
    instead fits a fixed window, which leaves no margin at all on a segment
    longer than that window. Clamped to the file.

    Returns ``(spec, window, audio)``: the dB mel spectrogram, the window's
    ``(start_s, end_s)``, and the audio it was computed from.
    """
    audio_file = pathlib.Path(notated_path)
    if audio_file.suffix == ".npy":
        y = np.load(str(audio_file))
    else:
        y, sampling_rate = lbr.load(audio_file, sr=sampling_rate)

    duration_s = len(y) / sampling_rate
    start_s = max(0.0, onset_s - float(margin_s))
    end_s = min(duration_s, offset_s + float(margin_s))

    start_audio = seconds_to_audio(start_s, sampling_rate)
    end_audio = seconds_to_audio(end_s, sampling_rate)
    excerpt = y[start_audio:end_audio]

    hop_length_samples = seconds_to_audio(hop_length, sampling_rate)
    win_length_samples = min(seconds_to_audio(win_length, sampling_rate), n_fft)

    spec = lbr.feature.melspectrogram(
        y=excerpt,
        sr=sampling_rate,
        n_fft=n_fft,
        win_length=win_length_samples,
        hop_length=hop_length_samples,
        fmin=fmin,
        fmax=fmax,
    )

    return (
        lbr.power_to_db(spec),
        (start_audio / sampling_rate, end_audio / sampling_rate),
        excerpt,
    )
