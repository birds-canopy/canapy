# Licence: BSD-3-Clause
"""What a row of Sample Correction shows of a sample, in the Preprocess and Eval pages: its
spectrogram among its neighbours, its players, and its stats next to those of its class."""
import logging

import librosa
import numpy as np
import panel as pn

logger = logging.getLogger("canapy")

IMAGE_WIDTH = 700
PLAYERS_WIDTH = 300


def compute_gated_stats(y, sr, threshold_ratio=0.2):
    """
    Quick per-sample computation (mean) for individual display
    """
    if len(y) == 0:
        return 0, 0
    N_FFT = 2048
    HOP_LEN = 512
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LEN))
    rms = librosa.feature.rms(S=S)[0]
    rms_max = np.max(rms) if len(rms) > 0 else 0
    if rms_max == 0:
        return 0, 0
    threshold = rms_max * threshold_ratio
    mask = rms > threshold
    if np.sum(mask) < 3:
        return 0, 0
    cent_frames = librosa.feature.spectral_centroid(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LEN)[0]
    
    avg_cent = np.mean(cent_frames[mask])
    
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    dom_freq_idx = np.argmax(S, axis=0)
    dom_freq_hz = freqs[dom_freq_idx]
    dt = HOP_LEN / sr
    delta_freq = np.diff(dom_freq_hz)
    instant_slopes = delta_freq / dt
    valid_slope_mask = mask[:-1] & mask[1:]
    if np.sum(valid_slope_mask) < 2:
        return int(avg_cent), 0
    valid_slopes = instant_slopes[valid_slope_mask]
    lower_bound = np.percentile(valid_slopes, 10)
    upper_bound = np.percentile(valid_slopes, 90)
    cleaned_slopes = valid_slopes[(valid_slopes >= lower_bound) & (valid_slopes <= upper_bound)]
    if len(cleaned_slopes) == 0:
        cleaned_slopes = valid_slopes
        
    avg_slope = np.mean(cleaned_slopes)
    return int(avg_cent), int(avg_slope)


def class_stats(class_df):
    """``{metric: (median, low, high)}`` of a class: out of low-high, a sample is unusual.

    The bounds are those of the distribution plots. A duration four times shorter or longer
    than the median is unusual too, the plots missing it in a class of spread durations.
    Centroid and slope are there once "Compute Stats" was run.
    """
    metrics = {"duration": class_df["offset_s"] - class_df["onset_s"]}
    for name in ("centroid", "slope"):
        if name in class_df.columns:
            metrics[name] = class_df[name]
    stats = {}
    for name, values in metrics.items():
        values = values.dropna()
        if len(values):
            q1, median, q3 = np.percentile(values.astype(float), [25, 50, 75])
            margin = 1.5 * (q3 - q1)
            low, high = q1 - margin, q3 + margin
            if name == "duration":
                low, high = max(low, median / 4), min(high, median * 4)
            stats[name] = (median, low, high)
    return stats


def _stat_text(name, value, reference, scale, digits, unit):
    """A stat of a sample next to the median of its class, in orange for an outlier."""
    title = f"**{name.capitalize()}:** "
    if value is None:
        return title + "-"
    text = f"{value / scale:.{digits}f}{unit}"
    if name not in reference:
        return title + text
    median, low, high = reference[name]
    if not low <= value <= high:
        text = f"<span style='color:var(--c-amber);font-weight:700'>{text}</span>"
    return (title + text + f" <span style='color:var(--c-muted)'>(class "
            f"{median / scale:.{digits}f})</span>")


class SampleMedia:
    """The spectrogram and, on its right, the players of the context and of the segment;
    they go under it when the window is too narrow to keep it readable."""

    def __init__(self, spec, sampling_rate):
        self.img = pn.pane.Matplotlib(
            spec[0], format="png", tight=True, dpi=110, sizing_mode="scale_width",
            max_width=IMAGE_WIDTH, margin=0,
        )
        self.players = pn.Column(
            *(pn.pane.Audio(audio, sample_rate=sampling_rate, height=40,
                            sizing_mode="stretch_width", margin=(2, 0)) for audio in spec[1:3]),
            sizing_mode="stretch_width", margin=(0, 0, 0, 12),
            styles={"flex": "1 1 200px", "width": "auto", "max-width": f"{PLAYERS_WIDTH}px"},
        )
        self.layout = pn.FlexBox(
            pn.Column(self.img, sizing_mode="stretch_width", margin=0,
                      styles={"flex": "3 1 420px", "width": "auto",
                              "max-width": f"{IMAGE_WIDTH}px"}),
            self.players,
            flex_wrap="wrap", align_items="center", sizing_mode="stretch_width",
            align="center", margin=(10, 0),
        )

    def update(self, spec):
        self.img.object = spec[0]
        for player, audio in zip(self.players, spec[1:3]):
            player.object = audio


class SampleStats:
    """Duration, centroid and slope of a sample (``audio``: the segment alone, as for the
    stats of the classes)."""

    def __init__(self, duration, audio, sampling_rate, reference=None):
        centroid = slope = None
        try:
            audio = np.asarray(audio, dtype=np.float32) / np.iinfo(np.int16).max
            value, slope_value = compute_gated_stats(audio, sampling_rate)
            if value > 0:
                centroid, slope = value, slope_value
        except Exception as e:
            logger.error(f"Error computing sample stats: {e}")

        self.values = {"duration": duration, "centroid": centroid, "slope": slope}
        self.duration_pane = pn.pane.Markdown(margin=(2, 0))
        self.centroid_pane = pn.pane.Markdown(margin=(2, 0))
        self.slope_pane = pn.pane.Markdown(margin=(2, 0))
        self.compare(reference or {})
        self.layout = pn.Column(
            self.duration_pane, self.centroid_pane, self.slope_pane,
            width=220, align="center", margin=(10, 10),
            styles={"background": "var(--c-stats-bg)", "border": "1px solid var(--c-stats-border)",
                    "border-radius": "4px", "padding": "8px 10px", "font-size": "11px",
                    "color": "var(--c-blue-strong)"},
        )

    def compare(self, reference):
        """Show the stats next to those of the class (see class_stats)."""
        self.reference = reference
        for pane, name, scale, digits, unit in (
            (self.duration_pane, "duration", 1, 2, "s"),
            (self.centroid_pane, "centroid", 1000, 2, " kHz"),
            (self.slope_pane, "slope", 1000, 1, " kHz/s"),
        ):
            pane.object = _stat_text(name, self.values[name], reference, scale, digits, unit)

    def set_duration(self, duration):
        self.values["duration"] = duration
        self.compare(self.reference)


def sample_row(number, tooltip, media, stats, inputs, **kwargs):
    """The row of a sample; stats and inputs go under the rest in a narrow window."""
    return pn.FlexBox(
        pn.Row(number, tooltip, media.layout, sizing_mode="stretch_width", margin=0,
               styles={"flex": "1 1 600px", "width": "auto", "max-width": "1130px"}),
        pn.Row(stats.layout, inputs, margin=0, styles={"flex": "0 0 auto"}),
        flex_wrap="wrap", align_items="center", sizing_mode="stretch_width", **kwargs,
    )
