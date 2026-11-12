# Author: Axel Arnaud
# Licence: BSD-3-Clause
# Copyright: Axel Arnaud
import pathlib
import logging
import threading
import panel as pn
import pandas as pd
import matplotlib
matplotlib.use("agg")
import numpy as np
import librosa
from ..helpers import SubDash, Registry, SideBar, custom_tooltip, pick_directory, dataset_info_badge
from ..ordering import anchor_of, anchors_of, locate, page_of, restore_page, ANCHOR_EXACT
from .distribution import count_figure, distribution_figure
from ..bounds_editor import MARGIN_MAX_S, MODAL_CSS, BoundsEditor
from canapy.correction import make_annot_key

pn.extension("tabulator")

logger = logging.getLogger("canapy")

MAX_SAMPLE_DISPLAY = 10

# a card needs ~760px; at least half the width each caps the grid at two columns
SAMPLE_GRID_CSS = """
:host {
    display: grid !important;
    grid-template-columns: repeat(auto-fill, minmax(min(100%, max(760px, calc(50% - 8px))), 1fr));
    column-gap: 16px;
    align-items: start;
}
"""

PREPROCESS_CSS = """
:host {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.selector-bar {
    background: white;
    padding: 10px 15px;
    border-radius: 6px;
    border: 1px solid #e5e7eb;
    margin-bottom: 15px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.05);
}
.dashboard-col {
    background-color: #ffffff;
    border-radius: 8px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    padding: 15px;
    border: 1px solid #e5e7eb;
    height: 100%;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-sizing: border-box;
}
.col-header {
    font-size: 16px;
    font-weight: 700;
    color: #1f2937;
    margin-bottom: 15px;
    border-bottom: 2px solid #f3f4f6;
    padding-bottom: 8px;
    text-transform: uppercase;
    flex-shrink: 0;
}
.scrollable-content {
    overflow-y: auto;
    overflow-x: hidden;
    flex-grow: 1;
    padding-right: 5px;
    padding-bottom: 20px;
}
.sample-card {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    margin-bottom: 15px;
    overflow: hidden;
    box-sizing: border-box;
}
.sample-card audio {
    max-width: 100%;
    width: 100%;
    box-sizing: border-box;
}
.corrector-input input {
    text-align: center;
    font-size: 13px;
    color: #374151;
    font-weight: 500;
    background: transparent;
    max-width: 100%;
    box-sizing: border-box;
}
.selector-card {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 6px;
    padding: 5px;
    transition: all 0.2s;
    cursor: pointer;
}
.selector-card:hover {
    border-color: #3b82f6;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}
.stat-box {
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 4px;
    padding: 8px 10px;
    font-size: 11px;
    color: #1e3a8a;
    display: flex;
    flex-direction: column;
    justify-content: center;
    min-width: 100px;
}
.stats-container {
    background-color: white;
    border: 1px solid #e5e7eb;
    border-radius: 8px;
    padding: 15px;
}
.sample-row-card {
    background-color: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 8px;
    padding: 15px;
    margin-bottom: 15px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.05);
}
"""

# Rows are drawn after this runs and sit inside nested shadow roots.
SCROLL_TO_FOCUSED_SAMPLE_JS = """
function find(root) {
    const hit = root.querySelector('.sample-focus');
    if (hit) return hit;
    for (const el of root.querySelectorAll('*')) {
        if (el.shadowRoot) {
            const nested = find(el.shadowRoot);
            if (nested) return nested;
        }
    }
    return null;
}
let tries = 0;
(function attempt() {
    const row = find(document);
    if (row) row.scrollIntoView({behavior: 'smooth', block: 'center'});
    else if (tries++ < 50) setTimeout(attempt, 100);
})();
"""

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

class PreprocessDashboard(SubDash):
    def __init__(self, parent):
        super().__init__(parent)
        pn.config.raw_css.append(PREPROCESS_CSS)
        pn.config.raw_css.append(MODAL_CSS)
        self.sidebar = SideBar(self, "Preprocessing", disabled=False)
        default_export_dir = str(self.controler.output_directory / "corrected_annotations")
        self.export_dir_input = pn.widgets.TextInput(
            value=default_export_dir,
            placeholder="/path/to/output",
            sizing_mode="stretch_width",
            height=32,
            margin=0,
        )
        self.export_browse_btn = pn.widgets.Button(
            name="Browse", button_type="default", width=70, height=32, margin=(0, 0, 0, 4)
        )
        self.export_browse_btn.on_click(self._browse_export_dir)

        self.export_btn = pn.widgets.Button(
            name="Export Annotations",
            sizing_mode="stretch_width",
            height=34,
            stylesheets=["""
                button.bk-btn {
                    background-color: #dcfce7 !important;
                    color: #166534 !important;
                    border: 1px solid #86efac !important;
                    font-weight: bold !important;
                    border-radius: 6px !important;
                    font-size: 13px !important;
                }
                button.bk-btn:hover {
                    background-color: #bbf7d0 !important;
                }
            """],
        )
        self.export_msg = pn.pane.Markdown(
            "", styles={"font-size": "12px", "color": "#166534"}, visible=False
        )
        self.export_btn.on_click(self._on_click_export)

        self.header = pn.Row(
            pn.Column(
                pn.pane.Markdown("# Preprocessing", css_classes=["page-title"], margin=0),
                pn.pane.Markdown(
                    "Inspect dataset, merge classes, and correct labels.",
                    css_classes=["page-subtitle"],
                    margin=0,
                ),
                dataset_info_badge(self.controler),
                sizing_mode="stretch_width",
            ),
            pn.Column(
                pn.pane.HTML(
                    "<span style='font-size:11px;color:#6b7280;font-weight:600;"
                    "text-transform:uppercase;letter-spacing:0.6px;'>Output folder</span>",
                    margin=(0, 0, 3, 0),
                ),
                pn.Row(
                    self.export_dir_input,
                    self.export_browse_btn,
                    sizing_mode="stretch_width",
                    align="center",
                    margin=(0, 0, 4, 0),
                ),
                self.export_btn,
                self.export_msg,
                width=300,
                align="end",
                margin=(0, 0, 0, 10),
            ),
            sizing_mode="stretch_width",
            align="start",
        )
        self.pane_selection = pn.widgets.RadioButtonGroup(
            name="Pane Selection",
            options=["Class Merge", "Sample Correction", "Outliers"],
            button_type="default",
            button_style="outline",
            align="center",
            value="Class Merge",
        )
        self.pane_selection.param.watch(self.on_switch_panel, "value")
        self.merge_tool = MergeTool(self)
        self.correction_tool = CorrectionTool(self)
        self.outlier_tool = None  # (built when its tab is first shown)
        self.content_area = pn.Column(self.merge_tool.layout, sizing_mode="stretch_both")
        trim_section = self._build_trim_section()
        spec_section = self._build_class_spectrogram_section()
        main_content = pn.Column(
            self.header,
            trim_section,
            spec_section,
            pn.Row(self.pane_selection, css_classes=["selector-bar"], sizing_mode="stretch_width"),
            self.content_area,
            sizing_mode="stretch_both",
            margin=(20, 20, 20, 20),
        )
        self.layout = pn.Row(
            self.sidebar,
            main_content,
            sizing_mode="stretch_both",
            background="#f8fafc",
        )

    def _toggle_btn_css(self, opened=False):
        angle = "90deg" if opened else "0deg"
        return f"""
        button.bk-btn::before {{
            content: "▶";
            display: inline-block;
            font-size: 11px;
            margin-right: 7px;
            transform: rotate({angle});
            transition: transform 0.15s ease;
            color: inherit;
            vertical-align: middle;
        }}
        """
    
    def _build_trim_section(self):
        ratio, ratio_str = self.controler._compute_silence_ratio()
        orig_ratio, _ = self.controler._compute_original_silence_ratio()

        df = self.controler.corpus.dataset
        classes = set(df["label"].unique()) - {"TRASH"}
        recommended_ratio = 100 / (len(classes)+1)

        self.trim_toggle_btn = pn.widgets.Button(
            name="Trim Silence",
            button_type="warning",
            width=140,
        )
        self.trim_toggle_btn.stylesheets = [self._toggle_btn_css(False)]
        self.trim_toggle_btn.on_click(self._on_toggle_trim_panel)
        self.trim_collapsed = pn.Row(
            self.trim_toggle_btn,
            pn.pane.Markdown(
                f"Current silence ratio: **{ratio_str}**",
                styles={"font-size": "13px", "color": "#374151"},
                align="center",
                margin=(0, 0, 0, 12),
            ),
            align="center",
            sizing_mode="stretch_width",
        )

        max_ratio = max(int(orig_ratio * 100) - 1, 1)
        default_value_trim_silences = min(20, max_ratio)

        self.trim_target_input = pn.widgets.IntSlider(
            name="Target silence ratio (%)",
            start=1,
            end=max_ratio,
            step=1,
            value=default_value_trim_silences,
            sizing_mode="stretch_width",
        )
        self.trim_confirm_btn = pn.widgets.Button(
            name="Trim Silence",
            button_type="warning",
            width=160,
        )
        self.trim_confirm_btn.on_click(self.on_click_trim_silence)
        self.trim_progress = pn.widgets.Progress(
            value=0,
            max=100,
            sizing_mode="stretch_width",
            visible=False,
            bar_color="warning",
        )
        self.trim_status = pn.pane.Markdown(
            "",
            styles={"font-size": "12px", "color": "#6b7280"},
            visible=False,
        )
        self.trim_expanded = pn.Column(
            pn.pane.Alert(
                "⚠️ This operation modifies audio files and resets the preprocess view. "
                "Trimmed files are saved to <code>output/audio_trimmed/</code>. Originals are preserved.",
                alert_type="warning",
                margin=(0, 0, 8, 0),
            ),
            pn.pane.Markdown(
                f"Recommended silence ratio: **{recommended_ratio:.2f}%**",
                styles={"font-size": "13px", "color": "#374151"},
                margin=(0, 0, 0, 12),
            ),

            pn.Row(
                pn.Column(self.trim_target_input, sizing_mode="stretch_width"),
                pn.Column(self.trim_confirm_btn, align="end", margin=(18, 0, 0, 15)),
            ),
            self.trim_progress,
            self.trim_status,
            visible=False,
            sizing_mode="stretch_width",
        )

        return pn.Column(
            self.trim_collapsed,
            self.trim_expanded,
            css_classes=["dashboard-col"],
            sizing_mode="stretch_width",
            styles={"margin-bottom": "15px"},
        )

    def _build_class_spectrogram_section(self):
        self._spec_computed = False
        self.spec_toggle_btn = pn.widgets.Button(
            name="Class Spectrograms",
            button_type="primary",
            width=180,
        )
        self.spec_toggle_btn.stylesheets = [self._toggle_btn_css(False)]
        self.spec_toggle_btn.on_click(self._on_toggle_spec_panel)
        self.spec_collapsed = pn.Row(
            self.spec_toggle_btn,
            pn.pane.Markdown(
                "One mel spectrogram per class. sample closest to the median duration of the class is displayed. " \
                "Vertical axis: frequency (Hz); Horizontal axis: time (sec)",
                styles={"font-size": "13px", "color": "#374151"},
                align="center",
                margin=(0, 0, 0, 12),
            ),
            align="center",
            sizing_mode="stretch_width",
        )

        self.spec_progress = pn.widgets.Progress(
            value=0,
            max=100,
            sizing_mode="stretch_width",
            visible=False,
            bar_color="primary",
        )
        self.spec_status = pn.pane.Markdown(
            "",
            styles={"font-size": "12px", "color": "#6b7280"},
            visible=False,
        )
        self.spec_grid = pn.FlexBox(
            justify_content="start",
            gap=10,
            flex_wrap="wrap",
            sizing_mode="stretch_width",
        )
        self.spec_expanded = pn.Column(
            pn.Column(
                self.spec_progress,
                self.spec_status,
                sizing_mode="stretch_width",
            ),
            self.spec_grid,
            visible=False,
            sizing_mode="stretch_width",
        )

        return pn.Column(
            self.spec_collapsed,
            self.spec_expanded,
            css_classes=["dashboard-col"],
            sizing_mode="stretch_width",
            styles={"margin-bottom": "15px"},
        )

    def _on_toggle_spec_panel(self, event):
        self.spec_expanded.visible = not self.spec_expanded.visible
        self.spec_toggle_btn.stylesheets = [self._toggle_btn_css(self.spec_expanded.visible)]

        if self.spec_expanded.visible and not self._spec_computed:
            self._on_compute_class_spectrograms(None)

    def _on_compute_class_spectrograms(self, event):
        self.spec_toggle_btn.loading = True
        self.spec_progress.value = 0
        self.spec_progress.visible = True
        self.spec_status.visible = True
        self.spec_status.object = "Starting..."
        self.spec_grid.objects = []

        def run():
            try:
                df = self.controler.corpus.dataset
                classes = sorted(c for c in df["label"].unique() if c != self.controler.config.transforms.annots.silence_tag)
                total = len(classes)
                sampling_rate = self.controler.config.transforms.audio.sampling_rate
                for i, cls in enumerate(classes):
                    self.spec_status.object = f"Class {i + 1}/{total}: {cls}"
                    self.spec_progress.value = int(i / total * 100)
                    class_df = df[df["label"] == cls].copy()
                    class_df = class_df.assign(
                        duration=class_df["offset_s"] - class_df["onset_s"]
                    )
                    med_dur = class_df["duration"].median()
                    best_idx = (class_df["duration"] - med_dur).abs().idxmin()
                    sample_row = class_df.loc[[best_idx]]
                    try:
                        specs = self.controler.load_repertoire(sample_row)
                        if specs:
                            fig = specs[0][0]
                            card = pn.Column(
                                pn.pane.Markdown(
                                    f"**{cls}** ({med_dur:.2f}s)",
                                    styles={"font-size": "11px", "text-align": "center"},
                                    margin=(0, 0, 2, 0),
                                ),
                                pn.pane.Matplotlib(
                                    fig,
                                    format="png",
                                    tight=True,
                                    width=400,
                                    margin=0,
                                ),
                                pn.pane.Audio(
                                    specs[0][2],
                                    sample_rate=round(sampling_rate),
                                    height=30,
                                    width=300,
                                    align="center",
                                    margin=(6, 0, 4, 0),
                                ),
                                styles={
                                    "border": "1px solid #e5e7eb",
                                    "border-radius": "6px",
                                    "padding": "8px",
                                    "background": "#f8fafc",
                                },
                                width=420,
                            )
                            self.spec_grid.append(card)
                    except Exception as e:
                        logger.debug(f"Spectrogram error ({cls}): {e}")
                        self.spec_grid.append(
                            pn.pane.Markdown(
                                f"**{cls}**: _error_",
                                styles={"font-size": "11px", "color": "#dc2626"},
                                width=420,
                            )
                        )
                self._spec_computed = True
                self.spec_progress.value = 100
                self.spec_status.object = f"Done — {total} classes."
                self.spec_progress.visible = False
                self.spec_status.visible = False
            except Exception as e:
                logger.error(f"Class spectrogram computation error: {e}")
                self.spec_status.object = f"Error: {e}"
            finally:
                self.spec_toggle_btn.loading = False

        threading.Thread(target=run, daemon=True).start()

    def _browse_export_dir(self, event):
        directory = pick_directory("Select Export Directory", initialdir=str(self.controler.base_dir))
        if directory:
            self.export_dir_input.value = directory

    def _on_click_export(self, event):
        try:
            out_dir = self.export_dir_input.value.strip() or None
            self.controler.export_corpus(output_dir=out_dir)
            self.export_msg.object = "Exported!"
            self.export_msg.styles = {"font-size": "12px", "color": "#166534"}
            self.export_msg.visible = True
        except Exception as e:
            logger.error(f"Export failed: {e}")
            self.export_msg.object = f"Error: {e}"
            self.export_msg.styles = {"font-size": "12px", "color": "#be123c"}
            self.export_msg.visible = True

    def _on_class_merged(self, corrections):
        self._spec_computed = False
        self.spec_grid.objects = []
        self.correction_tool._sync_after_merge(corrections)

    def _on_toggle_trim_panel(self, event):
        self.trim_expanded.visible = not self.trim_expanded.visible
        self.trim_toggle_btn.stylesheets = [self._toggle_btn_css(self.trim_expanded.visible)]

    def on_click_trim_silence(self, event):
        target_ratio = self.trim_target_input.value / 100.0
        self.trim_confirm_btn.disabled = True
        self.trim_confirm_btn.loading = True
        self.trim_progress.value = 0
        self.trim_progress.visible = True
        self.trim_status.visible = True
        self.trim_status.object = "Starting..."

        def update_progress(current, total):
            self.trim_progress.value = int(current / total * 100) if total > 0 else 0
            self.trim_status.object = f"Processing file {current} / {total}..."

        def run():
            try:
                self.controler.trim_silences_hard(
                    target_ratio=target_ratio,
                    progress_callback=update_progress,
                )
                # Dataset changed — any previous fit is no longer valid against this data.
                self.controler.fit_done = False
                self.controler.eval_done = False
                self.trim_status.object = "Done! Reloading view..."
                pn.state.execute(lambda: self.controler.load_page("preprocess"))
            except Exception as e:
                logger.error(f"Trim silences failed: {e}")
                self.trim_status.object = f"Error: {e}"
                self.trim_confirm_btn.disabled = False
                self.trim_confirm_btn.loading = False

        threading.Thread(target=run, daemon=True).start()

    def refresh_after_outlier_save(self):
        """After a save in the Outliers tab: the other tools show the corrected labels."""
        self.correction_tool._refresh_after_annot_save()
        self.merge_tool.corrector.rebuild_grid()

    def on_switch_panel(self, event):
        if event.new == "Class Merge":
            self.content_area[:] = [self.merge_tool.layout]
        elif event.new == "Outliers":
            if self.outlier_tool is None:
                from .outliers import OutlierTool

                self.outlier_tool = OutlierTool(self)
            self.content_area[:] = [self.outlier_tool.layout]
        else:
            self.correction_tool.refresh_selectors()
            self.content_area[:] = [self.correction_tool.layout]

class MergeTool(SubDash):
    def __init__(self, parent):
        super().__init__(parent)
        self.repertoire = RepertoireView(self, num_panel=2, orientation="column")
        self.corrector = CorrectorView(self)
        self.layout = pn.Row(
            pn.Column(
                pn.pane.HTML("<div class='col-header' style='border-bottom: none;'>1. Class Correction</div>"),
                self.corrector.layout,
                css_classes=["dashboard-col"],
                styles={"min-width": "260px", "max-width": "420px"},
                sizing_mode="stretch_height",
            ),
            pn.Spacer(width=15),
            pn.Column(
                pn.pane.HTML("<div class='col-header'>2. Audio Repertoire</div>"),
                pn.Column(self.repertoire.layout, css_classes=["scrollable-content"], sizing_mode="stretch_both"),
                css_classes=["dashboard-col"],
                sizing_mode="stretch_both",
            ),
            sizing_mode="stretch_both",
            min_height=500,
        )

class CorrectorView(SubDash):
    def __init__(self, parent):
        super().__init__(parent)
        self.layout = self.build_display()

    def build_display(self):
        info = pn.pane.Markdown(
            "Rename classes to merge them.",
            styles={"font-size": "13px", "color": "#6b7280"},
        )
        self.grid = pn.FlexBox(justify_content="center", gap=10)
        silence_tag = self.controler.config.transforms.annots.silence_tag
        for l in self.controler.classes:
            if l != silence_tag:
                self.grid.append(
                    pn.widgets.TextInput(
                        name=l,
                        placeholder=l,
                        width=120,
                        css_classes=["corrector-input"],
                    )
                )
        self.save_btn = pn.widgets.Button(
            name="Apply", button_type="primary", sizing_mode="stretch_width"
        )
        self.save_btn.on_click(self.on_click_save)
        self.save_msg = pn.pane.Alert("", alert_type="success", visible=False)
        return pn.Column(
            info,
            pn.Column(self.grid, scroll=True, sizing_mode="stretch_both"),
            pn.Column(
                self.save_msg,
                self.save_btn,
                sizing_mode="stretch_width",
                margin=(10, 0, 0, 0),
            ),
            sizing_mode="stretch_both",
        )

    def rebuild_grid(self):
        silence_tag = self.controler.config.transforms.annots.silence_tag
        self.grid.objects = [
            pn.widgets.TextInput(name=l, placeholder=l, width=120, css_classes=["corrector-input"])
            for l in self.controler.classes
            if l != silence_tag
        ]

    def on_click_save(self, events):
        new_corrections = {
            text.name: text.value
            for text in self.grid
            if isinstance(text, pn.widgets.TextInput) and text.value != ""
        }
        if new_corrections:
            self.controler.apply_live_corrections(new_corrections, "class")
            self.rebuild_grid()
            self.parent.repertoire.update_classes()
            self.parent.parent._on_class_merged(new_corrections)
            self.save_msg.object = "Applied!"
            self.save_msg.visible = True

class RepertoireView(SubDash):
    def __init__(self, parent, num_panel, orientation, num_samples=MAX_SAMPLE_DISPLAY):
        super().__init__(parent)
        self.orientation = orientation
        self.num_samples = num_samples
        self.num_panel = num_panel
        self.registry = Registry()
        self.select_left = pn.widgets.Select(
            name="Class A",
            options=sorted(lbl for lbl in self.controler.corpus.dataset["label"].unique() if lbl != self.controler.config.transforms.annots.silence_tag),
            sizing_mode="stretch_width",
        )
        self.select_left.param.watch(self.on_select_left, "value")

        _desc = pn.pane.HTML(
            "<div style='color:#6b7280; font-size:12px; margin-bottom:8px;'>"
            "Browse audio examples per class. The spectrogram shows the segment in context "
            "(dashed lines mark onset/offset). Two players per sample: "
            "<b>context window</b> (~1s around the segment), then <b>exact segment</b> only."
            "</div>"
        )

        if num_panel == 2:
            self.select_right = pn.widgets.Select(
                name="Class B",
                options=sorted(lbl for lbl in self.controler.corpus.dataset["label"].unique() if lbl != self.controler.config.transforms.annots.silence_tag),
                sizing_mode="stretch_width",
            )
            self.select_right.param.watch(self.on_select_right, "value")
            self._left_col = pn.Column(self.select_left, pn.Spacer(height=5), self._placeholder(), sizing_mode="stretch_both")
            self._right_col = pn.Column(self.select_right, pn.Spacer(height=5), self._placeholder(), sizing_mode="stretch_both")
            self.layout = pn.Column(
                _desc,
                pn.Row(self._left_col, pn.Spacer(width=10), self._right_col, sizing_mode="stretch_both"),
                sizing_mode="stretch_both",
            )
        else:
            self._left_col = pn.Column(self.select_left, pn.Spacer(height=5), self._placeholder(), sizing_mode="stretch_both")
            self.layout = pn.Column(_desc, self._left_col, sizing_mode="stretch_both")

    @staticmethod
    def _placeholder():
        return pn.pane.HTML(
            "<div style='color:#9ca3af;font-size:13px;padding:20px;text-align:center;'>"
            "Select a class above to load samples."
            "</div>"
        )

    def update_classes(self):
        new_classes = sorted(lbl for lbl in self.controler.corpus.dataset["label"].unique() if lbl != self.controler.config.transforms.annots.silence_tag)
        self.registry.clean()
        self.controler.clear_repertoire_cache()
        self.select_left.options = new_classes
        self._left_col[2] = self._placeholder()
        if self.num_panel == 2:
            self.select_right.options = new_classes
            self._right_col[2] = self._placeholder()

    def on_select_left(self, events):
        label = events.new
        if len(self.registry) > 10:
            self.registry.popitem()
        self.registry[label] = SampleView(
            self, label=label, orientation=self.orientation, num_samples=self.num_samples,
        )
        self._left_col[2] = self.registry[label].layout

    def on_select_right(self, events):
        label = events.new
        if len(self.registry) > 10:
            self.registry.popitem()
        self.registry[label] = SampleView(
            self, label=label, orientation=self.orientation, num_samples=self.num_samples,
        )
        self._right_col[2] = self.registry[label].layout

class SampleView(SubDash):
    def __init__(self, parent, label=None, orientation="column", num_samples=MAX_SAMPLE_DISPLAY):
        super().__init__(parent)
        self.num_samples = num_samples
        self.orientation = orientation
        self.layout = self.build_display(label)

    def build_display(self, label):
        if not label:
            return pn.Spacer()
        selected_df = self.controler.corpus.dataset.query("label == @label")
        n = min(self.num_samples, len(selected_df))
        selected_df = selected_df.sample(n) if n > 0 else selected_df.iloc[:0]
        specs = self.controler.load_repertoire(selected_df)
        sampling_rate = self.controler.config.transforms.audio.sampling_rate
        views = []
        for i, sp in enumerate(specs):
            visual_block = pn.Row(
                pn.pane.Markdown(
                    f"**#{i+1}**",
                    styles={"font-size": "11px", "color": "#6b7280"},
                    width=30,
                    align="center",
                ),
                pn.pane.Matplotlib(
                    sp[0],
                    format="png",
                    tight=True,
                    sizing_mode="stretch_width",
                    height=100,
                ),
                sizing_mode="stretch_width",
                styles={"min-width": "120px", "max-width": "320px"},
                margin=(0, 10, 0, 0),
            )
            audio_block = pn.Column(
                pn.pane.HTML("<span style='font-size:10px;color:#6b7280;'>🔊 Context window (~1s around segment)</span>"),
                pn.pane.Audio(sp[1], sample_rate=round(sampling_rate), height=35, sizing_mode="stretch_width"),
                pn.Spacer(height=3),
                pn.pane.HTML("<span style='font-size:10px;color:#6b7280;'>🎯 Exact segment only</span>"),
                pn.pane.Audio(sp[2], sample_rate=round(sampling_rate), height=35, sizing_mode="stretch_width"),
                pn.Spacer(height=8),
                sizing_mode="stretch_width",
            )
            card_content = pn.FlexBox(
                visual_block,
                audio_block,
                align_items="center",
                justify_content="start",
                flex_wrap="wrap",
                gap=10,
                sizing_mode="stretch_width",
            )
            views.append(
                pn.Column(
                    card_content,
                    css_classes=["sample-card"],
                    padding=20,
                    sizing_mode="stretch_width",
                )
            )
        layout_cls = pn.Column if self.orientation == "column" else pn.Row
        return layout_cls(*views, scroll=True, sizing_mode="stretch_both")

class CorrectionTool(SubDash):
    def __init__(self, parent):
        super().__init__(parent)
        self.registry = Registry()
        self.registry["sample"] = {}
        self.registry["class"] = {}
        self.total_corrected = 0
        # class being corrected, and where each class was left, so a save does
        # not send the user back to "select a class above"
        self._active_label = None
        self._places = {}
        self._focused_row = None
        self._scroll_request = pn.widgets.IntInput(value=0, visible=False)
        self._scroll_request.jscallback(value=SCROLL_TO_FOCUSED_SAMPLE_JS)
        self.selector_area = pn.Column(
            scroll=True,
            styles={
                "background": "#f8f9fa",
                "padding": "15px",
                "border-radius": "8px",
                "border": "1px solid #dee2e6",
            },
            sizing_mode="stretch_width",
        )
        self.build_class_selectors()
        self.stats_table = pn.widgets.Tabulator(
            self._initial_stats_data(),
            show_index=False,
            disabled=True,
            height=200,
            sizing_mode="stretch_width",
            configuration={"columnDefaults": {"headerSort": False}},
        )
        self.stats_tooltip = custom_tooltip(
            "Count: number of samples in the class\n"
            "Med Dur: median segment duration\n"
            "Med Centroid: median spectral centroid (energy-weighted mean frequency)\n"
            "Med Slope: median temporal slope of dominant frequency",
            direction="right",
        )
        self.compute_btn = pn.widgets.Button(
            name="Compute Stats",
            button_type="primary",
            width=160,
            height=60,
            align="center",
        )
        self.compute_btn.on_click(self.run_global_stats_calculation)
        self.stats_progress = pn.widgets.Progress(
            value=0, max=100,
            sizing_mode="stretch_width",
            visible=False,
            bar_color="primary",
        )
        self.stats_status = pn.pane.Markdown(
            "", styles={"font-size": "11px", "color": "#6b7280"}, visible=False
        )
        self.stats_dashboard = self.build_stats_layout()
        self.save_btn = pn.widgets.Button(
            name="Save all",
            sizing_mode="stretch_width",
            button_type="primary",
            disabled=True,
        )
        self.save_btn.on_click(self.on_click_save)
        self.save_msg = pn.pane.HTML(styles=dict(color="green", background="white"), visible=False)
        self.sample_container = pn.Column(
            pn.pane.Alert(
                "Select a class above to inspect samples.", alert_type="light"
            ),
            scroll=True,
            sizing_mode="stretch_both",
        )
        # mounted at the root rather than inside the card: a fixed-position
        # overlay must not sit under an ancestor that could clip it
        self.modal_area = pn.Column(visible=False, height=0, width=0, margin=0)
        self.layout = pn.Column(
            self.modal_area,
            pn.Column(
                pn.pane.Markdown("### 1. Global Analysis & Selection", margin=(0, 0, 10, 0)),
                self.stats_dashboard,
                pn.pane.Markdown("### 2. Correct Samples", margin=(10, 0, 6, 0)),
                self.selector_area,
                pn.Row(
                    self.save_msg,
                    self.save_btn,
                    sizing_mode="stretch_width",
                    align="center",
                    margin=(8, 0, 0, 0),
                ),
                sizing_mode="stretch_width",
                margin=(0, 0, 10, 0),
            ),
            self.sample_container,
            self._scroll_request,
            sizing_mode="stretch_both",
        )

    def open_modal(self, content):
        """Show ``content`` over the page, behind a backdrop that blocks clicks."""
        backdrop = pn.pane.HTML(
            "<div class='bounds-backdrop'></div>", width=0, height=0, margin=0
        )
        self.modal_area.objects = [backdrop, content]
        self.modal_area.visible = True

    def close_modal(self):
        self.modal_area.visible = False
        self.modal_area.objects = []

    def refresh_selectors(self):
        self.registry["class"] = {}
        self.build_class_selectors()

    def _initial_stats_data(self):
        df = self.controler.corpus.dataset
        classes = sorted(c for c in df["label"].unique() if c != self.controler.config.transforms.annots.silence_tag)
        rows = []
        for c in classes:
            sub = df[df["label"] == c]
            dur = (sub["offset_s"] - sub["onset_s"]).median()
            rows.append({
                "Class": c,
                "Count": len(sub),
                "Med Dur": f"{dur:.2f}s",
                "Med Centroid": "—",
                "Med Slope": "—",
            })
        return pd.DataFrame(rows)

    def build_stats_layout(self):
        df = self.controler.corpus.dataset
        self.all_classes = sorted(c for c in df["label"].unique() if c != self.controler.config.transforms.annots.silence_tag)
        self._updating_view = False
        MAX_PER_PAGE = 40
        n_pages = max(1, -(-len(self.all_classes) // MAX_PER_PAGE))  # ceil div

        self.plot_pane = pn.pane.Bokeh(sizing_mode="stretch_width", height=350)
        self.stat_selector = pn.widgets.RadioButtonGroup(
            name="Metric",
            options=["Count", "Duration", "Centroid", "Slope"],
            value="Count",
            button_type="light",
            button_style="solid",
            styles={"font-size": "12px"},
        )
        self.stat_selector.param.watch(self._on_stat_selector_change, "value")
        self.sort_btn = pn.widgets.RadioButtonGroup(
            name="Sort",
            options=["A→Z", "sorted by ↑"],
            value="A→Z",
            button_type="default",
            button_style="outline",
            styles={"font-size": "11px"},
        )
        self.sort_btn.param.watch(self.update_boxplot_view, "value")
        self.plot_pager = pn.widgets.RadioButtonGroup(
            name="Page",
            options=list(range(1, n_pages + 1)),
            value=1,
            button_style="outline",
            button_type="default",
            visible=(n_pages > 1),
        )
        self.plot_pager.param.watch(self.update_boxplot_view, "value")

        df = self.controler.corpus.dataset
        max_count = int(
            df[~df["label"].isin(["SIL", "TRASH"])].groupby("label").size().max()
        ) if len(df) > 0 else 100

        self.min_count_input = pn.widgets.IntInput(
            value=self.controler.min_class_count,
            start=1,
            end=max_count,
            step=1,
            width=90,
        )
        self.apply_threshold_btn = pn.widgets.Button(
            name="Apply",
            button_type="primary",
            width=70,
            height=32,
            align="center",
        )
        self.apply_threshold_btn.on_click(self._on_apply_threshold)
        _threshold_tooltip = custom_tooltip(
            "Classes with fewer samples than this threshold\n"
            "will be excluded from model training.\n"
            "The red dashed line shows the current threshold.",
            direction="right",
        )
        self.threshold_row = pn.Row(
            pn.pane.Markdown(
                "**Min. count threshold:**",
                styles={"font-size": "12px"},
                align="center",
                margin=(0, 6, 0, 0),
            ),
            self.min_count_input,
            pn.Spacer(width=6),
            self.apply_threshold_btn,
            _threshold_tooltip,
            align="center",
            margin=(4, 0, 2, 0),
            visible=True,
        )

        self.update_boxplot_view()

        table_section = pn.Column(
            pn.Row(
                pn.pane.Markdown(
                    "**Class Statistics**",
                    styles={"font-size": "13px", "font-weight": "bold"},
                ),
                self.stats_tooltip,
                sizing_mode="stretch_width",
            ),
            self.stats_table,
            pn.Row(
                self.compute_btn,
                pn.Column(
                    self.stats_progress,
                    self.stats_status,
                    sizing_mode="stretch_width",
                    margin=(0, 0, 0, 10),
                ),
                align="center",
                sizing_mode="stretch_width",
            ),
            sizing_mode="stretch_width",
            margin=(0, 0, 10, 0),
        )
        histogram_section = pn.Column(
            pn.Row(
                self.sort_btn,
                pn.Spacer(),
                self.stat_selector,
                align="center",
                sizing_mode="stretch_width",
            ),
            self.threshold_row,
            self.plot_pane,
            pn.Row(pn.Spacer(), self.plot_pager, pn.Spacer()),
            sizing_mode="stretch_width",
        )
        return pn.Column(
            table_section,
            histogram_section,
            sizing_mode="stretch_width",
            css_classes=["stats-container"],
            margin=(0, 0, 15, 0),
        )

    def _sorted_classes(self, metric):
        """Return all_classes ordered according to sort_btn + metric."""
        df = self.controler.corpus.dataset
        if self.sort_btn.value == "A→Z":
            return list(self.all_classes)
        # Par valeur ↑
        if metric == "Count":
            counts = df[df["label"].isin(self.all_classes)].groupby("label").size()
            return counts.reindex(self.all_classes, fill_value=0).sort_values().index.tolist()
        if metric == "Duration":
            meds = (df[df["label"].isin(self.all_classes)]
                    .assign(dur=lambda d: d["offset_s"] - d["onset_s"])
                    .groupby("label")["dur"].median())
            return meds.reindex(self.all_classes, fill_value=0).sort_values().index.tolist()
        col = "centroid" if metric == "Centroid" else "slope"
        if col in df.columns:
            meds = df[df["label"].isin(self.all_classes)].groupby("label")[col].median()
            return meds.reindex(self.all_classes, fill_value=0).sort_values().index.tolist()
        return list(self.all_classes)

    def _on_stat_selector_change(self, event):
        self.threshold_row.visible = (event.new == "Count")
        self.update_boxplot_view(event)

    def _on_apply_threshold(self, event):
        self.controler.min_class_count = self.min_count_input.value
        self.update_boxplot_view()

    def update_boxplot_view(self, event=None):
        if self._updating_view:
            return
        self._updating_view = True
        try:
            MAX_PER_PAGE = 40
            metric = self.stat_selector.value
            ordered = self._sorted_classes(metric)
            chunks = [ordered[i:i + MAX_PER_PAGE] for i in range(0, len(ordered), MAX_PER_PAGE)]
            n_pages = len(chunks) or 1

            # Sync pager options without triggering re-entry
            new_opts = list(range(1, n_pages + 1))
            if self.plot_pager.options != new_opts:
                self.plot_pager.options = new_opts
                self.plot_pager.value = 1
            self.plot_pager.visible = n_pages > 1

            page_index = min(self.plot_pager.value - 1, n_pages - 1)
            current_classes = chunks[page_index] if chunks else []
            df = self.controler.corpus.dataset

            title_suffix = f" (page {page_index + 1}/{n_pages})" if n_pages > 1 else ""
            if metric == "Count":
                counts = (df[df["label"].isin(current_classes)]
                          .groupby("label").size()
                          .reindex(current_classes, fill_value=0))
                fig = count_figure(
                    current_classes, counts.values, self.min_count_input.value,
                    f"Count by classes{title_suffix}",
                )
            else:
                frame = df[df["label"].isin(current_classes)]
                if metric == "Duration":
                    col, y_label = "duration", "Time (s)"
                    frame = frame.assign(duration=frame["offset_s"] - frame["onset_s"])
                elif metric == "Centroid":
                    col, y_label = "centroid", "Frequency (Hz)"
                else:
                    col, y_label = "slope", "Mean Slope (Hz/s)"
                if col not in frame.columns:
                    frame = frame.assign(**{col: np.nan})
                title = f"{metric} Distribution{title_suffix}"
                if frame[col].notna().sum() == 0 and metric != "Duration":
                    title += ": click on 'Compute Stats' to display"
                fig = distribution_figure(
                    frame, col, current_classes, y_label, title, self.open_sample,
                )

            self.plot_pane.object = fig
        finally:
            self._updating_view = False

    def run_global_stats_calculation(self, event):
        self.compute_btn.disabled = True
        self.compute_btn.loading = True
        self.stats_progress.value = 0
        self.stats_progress.visible = True
        self.stats_status.visible = True
        self.stats_status.object = "Starting..."

        target_sr = int(self.controler.config.transforms.audio.sampling_rate)
        df = self.controler.corpus.dataset
        if "duration" not in df.columns:
            df["duration"] = df["offset_s"] - df["onset_s"]
        if "centroid" not in df.columns:
            df["centroid"] = np.nan
        if "slope" not in df.columns:
            df["slope"] = np.nan
        classes = sorted(c for c in df["label"].unique() if c != self.controler.config.transforms.annots.silence_tag)
        total = len(classes)

        def run():
            stats_data = []
            try:
                for i, c in enumerate(classes):
                    self.stats_status.object = f"Class {i + 1}/{total}: {c}"
                    self.stats_progress.value = int(i / total * 100)

                    class_df = df[df["label"] == c]
                    count = len(class_df)
                    med_dur = (class_df["offset_s"] - class_df["onset_s"]).median()

                    sub_df = class_df.sample(frac=1, random_state=42).head(200)
                    centroid_list, slope_list = [], []
                    for s in sub_df.itertuples():
                        try:
                            duration = s.offset_s - s.onset_s
                            if duration <= 0:
                                continue
                            y, sr = librosa.load(
                                s.notated_path, sr=None,
                                offset=float(s.onset_s), duration=float(duration),
                                mono=True,
                            )
                            if sr != target_sr:
                                y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
                            if len(y) == 0:
                                continue
                            gated_cent, gated_slope = compute_gated_stats(y, target_sr)
                            if gated_cent > 0:
                                centroid_list.append(gated_cent)
                                slope_list.append(gated_slope)
                                df.at[s.Index, "centroid"] = gated_cent
                                df.at[s.Index, "slope"] = gated_slope
                        except Exception as e:
                            logger.debug(f"Stats sample error ({c}): {e}")

                    avg_centroid = int(np.median(centroid_list)) if centroid_list else 0
                    avg_slope = int(np.median(slope_list)) if slope_list else 0
                    stats_data.append({
                        "Class": c,
                        "Count": count,
                        "Med Dur": f"{med_dur:.2f}s",
                        "Med Centroid": f"{avg_centroid / 1000:.2f} kHz" if avg_centroid else "—",
                        "Med Slope": f"{avg_slope / 1000:.2f} kHz/s" if avg_slope else "—",
                    })
                    self.stats_table.value = pd.DataFrame(stats_data)

                self.stats_progress.value = 100
                self.stats_status.object = f"Done — {total} classes computed."
                self.update_boxplot_view()
                self.stats_progress.visible = False
                self.stats_status.visible = False
            except Exception as e:
                logger.error(f"Stats calculation error: {e}")
                self.stats_status.object = f"Error: {e}"
            finally:
                self.compute_btn.loading = False
                self.compute_btn.disabled = False

        threading.Thread(target=run, daemon=True).start()

    def _sync_after_merge(self, corrections):
        df_corpus = self.controler.corpus.dataset
        df_table = self.stats_table.value.copy()

        def _parse(s):
            if not isinstance(s, str) or s == "—":
                return None
            try:
                return float(s.split()[0].rstrip("s"))
            except (ValueError, IndexError):
                return None

        for old_cls, new_cls in corrections.items():
            if old_cls == new_cls:
                continue
            old_in_table = old_cls in df_table["Class"].values
            new_in_table = new_cls in df_table["Class"].values

            # Weighted centroid/slope using counts recorded in the table (pre-merge)
            count_old = int(df_table.loc[df_table["Class"] == old_cls, "Count"].iloc[0]) if old_in_table else 0
            count_new = int(df_table.loc[df_table["Class"] == new_cls, "Count"].iloc[0]) if new_in_table else 0

            def _weighted(col, fmt):
                v_o = _parse(df_table.loc[df_table["Class"] == old_cls, col].iloc[0]) if old_in_table else None
                v_n = _parse(df_table.loc[df_table["Class"] == new_cls, col].iloc[0]) if new_in_table else None
                w_o = count_old if v_o is not None else 0
                w_n = count_new if v_n is not None else 0
                total_w = w_o + w_n
                if total_w == 0:
                    return "—"
                return fmt((v_o or 0) * w_o / total_w + (v_n or 0) * w_n / total_w)

            # Recompute count and duration from updated corpus
            new_sub = df_corpus[df_corpus["label"] == new_cls]
            new_count = len(new_sub)
            new_dur = f"{(new_sub['offset_s'] - new_sub['onset_s']).median():.2f}s" if not new_sub.empty else "—"
            new_centroid = _weighted("Med Centroid", lambda v: f"{v:.2f} kHz")
            new_slope = _weighted("Med Slope", lambda v: f"{v:.2f} kHz/s")

            if new_in_table:
                df_table.loc[df_table["Class"] == new_cls, "Count"] = new_count
                df_table.loc[df_table["Class"] == new_cls, "Med Dur"] = new_dur
                df_table.loc[df_table["Class"] == new_cls, "Med Centroid"] = new_centroid
                df_table.loc[df_table["Class"] == new_cls, "Med Slope"] = new_slope
            else:
                new_row = pd.DataFrame([{
                    "Class": new_cls, "Count": new_count, "Med Dur": new_dur,
                    "Med Centroid": new_centroid, "Med Slope": new_slope,
                }])
                df_table = pd.concat([df_table, new_row], ignore_index=True)

            df_table = df_table[df_table["Class"] != old_cls]

        self.stats_table.value = df_table.sort_values("Class").reset_index(drop=True)

        # Refresh selectors and histogram
        self.all_classes = sorted(c for c in df_corpus["label"].unique() if c != self.controler.config.transforms.annots.silence_tag)
        self.registry["class"] = {}
        self._places = {
            label: (view.current_anchor(), view.anchors())
            for label, view in self.registry["sample"].items()
        }
        self.registry["sample"] = {}
        self.build_class_selectors()
        # reopen the class that was being corrected, on the sample it was on
        if self._active_label in self.all_classes:
            self.listen_class_selection(self._active_label)
        else:
            self.sample_container.objects = [
                pn.pane.Alert("Select a class above to inspect samples.", alert_type="light")
            ]
        self.update_boxplot_view()

    def build_class_selectors(self):
        grid = pn.FlexBox(justify_content="start", gap=10, align_items="center")
        unique_labels = self.controler.corpus.dataset["label"].unique()
        silence_tag = self.controler.config.transforms.annots.silence_tag
        classes = sorted(c for c in unique_labels if c != silence_tag)
        dataset = self.controler.corpus.dataset
        for lbl in classes:
            n_samples = len(dataset.query("label==@lbl"))
            display = ClassSelectionView(lbl, n_samples, self)
            self.registry["class"][lbl] = display
            grid.append(display.layout)
        self.selector_area.objects = [grid]

    def get_sample_list_view(self, label):
        if self.registry["sample"].get(label) is not None:
            return self.registry["sample"][label].layout
        anchor, previous = self._places.pop(label, (None, []))
        view = SampleListView(self, label, anchor=anchor, previous_anchors=previous)
        self.registry["sample"][label] = view
        return view.layout

    def highlight_selection(self, active_label):
        for lbl, view in self.registry["class"].items():
            view.select_btn.button_type = (
                "primary" if lbl == active_label else "default"
            )

    def listen_class_selection(self, label):
        self._active_label = label
        self.highlight_selection(label)
        self.save_msg.visible = False
        with pn.io.unlocked():
            self.sample_container.objects = [pn.Column(
                pn.indicators.LoadingSpinner(value=True, width=36, height=36, color="primary"),
                align="center", margin=(20, 0),
            )]
        view_layout = self.get_sample_list_view(label)
        self.sample_container.objects = [view_layout]

    def open_sample(self, label, key):
        """Open the class of a sample on its page, and bring the sample into view."""
        self.listen_class_selection(label)
        row = self.registry["sample"][label].show_sample(key)
        if self._focused_row is not None:
            self._focused_row.set_focused(False)
        self._focused_row = row
        if row is not None:
            row.set_focused(True)
            self._scroll_request.value += 1

    def listen_correction(self, label, increment):
        self.registry["class"][label].receive_correction(increment)
        self.total_corrected += increment
        self.save_btn.disabled = self.total_corrected == 0

    def check_correction(self, label):
        return label in self.controler.classes if label != "" else True

    def _refresh_after_annot_save(self):
        df = self.controler.corpus.dataset

        # Update all_classes from the now-corrected corpus.
        self.all_classes = sorted(c for c in df["label"].unique() if c != self.controler.config.transforms.annots.silence_tag)

        # Update stats table: recompute Count & Med Dur; keep audio stats for existing rows.
        df_table = self.stats_table.value.copy()
        new_classes = set(self.all_classes)
        for cls in new_classes:
            sub = df[df["label"] == cls]
            count = len(sub)
            dur = f"{(sub['offset_s'] - sub['onset_s']).median():.2f}s" if not sub.empty else "—"
            if cls in df_table["Class"].values:
                df_table.loc[df_table["Class"] == cls, "Count"] = count
                df_table.loc[df_table["Class"] == cls, "Med Dur"] = dur
            else:
                new_row = pd.DataFrame([{
                    "Class": cls, "Count": count, "Med Dur": dur,
                    "Med Centroid": "—", "Med Slope": "—",
                }])
                df_table = pd.concat([df_table, new_row], ignore_index=True)
        df_table = df_table[df_table["Class"].isin(new_classes)]
        self.stats_table.value = df_table.sort_values("Class").reset_index(drop=True)

        # Preserve correction counts, then rebuild class selectors.
        saved_counts = {
            lbl: view.num_corrected
            for lbl, view in self.registry["class"].items()
        }
        # the corpus changed: remember which sample each class was showing, so
        # reselecting it reopens there rather than on page 1
        self._places = {
            label: (view.current_anchor(), view.anchors())
            for label, view in self.registry["sample"].items()
        }
        self.registry["sample"] = {}
        self.build_class_selectors()
        for lbl, count in saved_counts.items():
            if lbl in self.registry["class"] and count > 0:
                view = self.registry["class"][lbl]
                view.num_corrected = count
                view.count_btn.name = f"{count} / {view.total_count}"
                view.count_btn.button_type = "success"

        # reopen the class that was being corrected, on the sample it was on
        if self._active_label in self.all_classes:
            self.listen_class_selection(self._active_label)
        else:
            self.sample_container.objects = [
                pn.pane.Alert("Select a class above to inspect samples.", alert_type="light")
            ]
        self.update_boxplot_view()
        # Keep class merge grid in sync.
        self.parent.merge_tool.corrector.rebuild_grid()

    def on_click_save(self, events):
        new_corrections, new_bounds = {}, {}
        for sample_view in self.registry["sample"].values():
            new_corrections.update(sample_view.corrections)
            new_bounds.update(sample_view.bounds_corrections)
        if not new_corrections and not new_bounds:
            return
        if new_corrections:
            self.controler.apply_live_corrections(new_corrections, "annot")
        # after the labels: moving an onset changes the key a label correction
        # on the same annotation was captured under
        if new_bounds:
            self.controler.apply_live_corrections(new_bounds, "bounds")
        self._refresh_after_annot_save()
        self.save_msg.object = "Saved successfully!"
        self.save_msg.visible = True

class ClassSelectionView(SubDash):
    def __init__(self, label, total_count, parent):
        super().__init__(parent)
        self.label = label
        self.total_count = total_count
        self.num_corrected = 0
        self.select_btn = pn.widgets.Button(
            name=label,
            button_type="default",
            height=35,
            sizing_mode="stretch_width",
        )
        self.select_btn.on_click(self.on_click_notify_display)
        self.count_btn = pn.widgets.Button(
            name=f"0 / {total_count}",
            button_type="light",
            sizing_mode="stretch_width",
            height=25,
        )
        self.count_btn.on_click(self.on_click_notify_display)
        self.layout = pn.Column(
            self.select_btn,
            self.count_btn,
            width=110,
            css_classes=["selector-card"],
        )

    def on_click_notify_display(self, events):
        self.parent.listen_class_selection(self.label)

    def receive_correction(self, increment):
        self.num_corrected += increment
        self.count_btn.name = f"{self.num_corrected} / {self.total_count}"
        self.count_btn.button_type = "success" if self.num_corrected > 0 else "light"

class SampleListView(SubDash):
    PAGE_SIZE = 25

    def __init__(self, parent, label, anchor=None, previous_anchors=None):
        super().__init__(parent)
        self.label = label
        self.sliced_df = self.controler.corpus.dataset.query("label==@label")
        self.registry = Registry()
        self._syncing = False
        n = len(self.sliced_df)
        self._n_pages = max(1, -(-n // self.PAGE_SIZE))
        self._container = pn.Column(sizing_mode="stretch_width", stylesheets=[SAMPLE_GRID_CSS])

        # a correction rebuilt the corpus: reopen on the sample that was on
        # screen rather than on page 1 (see dashboard/view/ordering.py)
        self._current_page = 0
        if anchor is not None:
            page, _ = restore_page(anchor, previous_anchors or [],
                                   self.sliced_df, self.PAGE_SIZE)
            self._current_page = min(page, self._n_pages - 1)

        pager_kwargs = dict(
            options=list(range(1, self._n_pages + 1)),
            value=self._current_page + 1,
            button_style="outline",
            button_type="default",
            visible=self._n_pages > 1,
        )
        self._pager_top = pn.widgets.RadioButtonGroup(**pager_kwargs)
        self._pager_bot = pn.widgets.RadioButtonGroup(**pager_kwargs)
        self._pager_top.param.watch(self._on_page_change_top, "value")
        self._pager_bot.param.watch(self._on_page_change_bot, "value")

        pager_row_top = pn.Row(pn.Spacer(), self._pager_top, pn.Spacer(), sizing_mode="stretch_width")
        pager_row_bot = pn.Row(pn.Spacer(), self._pager_bot, pn.Spacer(), sizing_mode="stretch_width")
        self.layout = pn.Column(
            pager_row_top,
            self._container,
            pager_row_bot,
            sizing_mode="stretch_width",
        )
        if self.sliced_df.empty:
            self._container.objects = [pn.pane.Markdown("_No samples found._")]
        else:
            self._render_page(self._current_page)

    def current_anchor(self):
        """The sample opening the current page, to come back to it later."""
        start = self._current_page * self.PAGE_SIZE
        return anchor_of(self.sliced_df.iloc[start]) if start < len(self.sliced_df) else None

    def anchors(self):
        return anchors_of(self.sliced_df)

    def show_sample(self, key):
        """Turn to the page of a sample; returns its row, None if it is gone."""
        position, status = locate(key, [], self.sliced_df)
        if status != ANCHOR_EXACT:
            return None
        self._pager_top.value = page_of(position, self.PAGE_SIZE) + 1
        return self.registry[key]

    def _render_page(self, page_index):
        self._current_page = page_index
        start = page_index * self.PAGE_SIZE
        batch = self.sliced_df.iloc[start:start + self.PAGE_SIZE]
        if batch.empty:
            return
        segments = self.controler.load_repertoire(batch)
        rows = []
        for i, (segment, (idx, row)) in enumerate(zip(segments, batch.iterrows())):
            display_num = start + i + 1
            # Stable identifier, robust to dataset re-indexing (see make_annot_key).
            key = make_annot_key(row.notated_path, row.onset_s)
            if self.registry.get(key) is None:
                self.registry[key] = SingleSampleRow(row, segment, self.parent, key, display_num)
            rows.append(self.registry[key].layout)
        self._container.objects = rows

    def _on_page_change_top(self, event):
        if self._syncing:
            return
        self._syncing = True
        self._pager_bot.value = event.new
        self._syncing = False
        self._render_page(event.new - 1)

    def _on_page_change_bot(self, event):
        if self._syncing:
            return
        self._syncing = True
        self._pager_top.value = event.new
        self._syncing = False
        self._render_page(event.new - 1)

    @property
    def corrections(self):
        return {
            i: display.correction
            for i, display in self.registry.items()
            if display.correction != ""
        }

    @property
    def bounds_corrections(self):
        return {
            i: display.bounds_correction
            for i, display in self.registry.items()
            if display.bounds_correction is not None
        }

class SingleSampleRow(SubDash):
    def __init__(self, row_data, spec, parent, idx, display_num):
        super().__init__(parent)
        self.label = row_data.label
        self.idx = idx
        self.row_data = row_data
        self.corrected = False
        self.bounds_corrected = False
        self.bounds_correction = None
        sampling_rate = round(self.controler.config.transforms.audio.sampling_rate)

        self.number_pane = pn.pane.Markdown(
            f"**#{display_num}**",
            styles={'font-size': '16px', 'color': '#9ca3af', 'text-align': 'right'},
            width=40, align='center', margin=(0, 10, 0, 0)
        )

        self.img = pn.pane.Matplotlib(
            spec[0], format="png", tight=True, height=70,
            sizing_mode="stretch_width", min_width=100, max_width=220,
            margin=(0, 0), align='center'
        )

        self.audio_col = pn.Column(
            pn.pane.Audio(spec[1], sample_rate=sampling_rate, height=30, sizing_mode="stretch_width"),
            pn.pane.Audio(spec[2], sample_rate=sampling_rate, height=30, sizing_mode="stretch_width"),
            sizing_mode="stretch_width", min_width=290, max_width=340,
            align='center', margin=(0, 0, 0, 0),
            styles={"overflow": "hidden"},
        )

        duration = row_data.offset_s - row_data.onset_s
        audio_data = spec[1]
        
        cent_str = "-"
        slope_str = "-"
        
        if audio_data is not None and len(audio_data) > 0:
            try:
                if not isinstance(audio_data, np.ndarray):
                    audio_data = np.array(audio_data)
                    
                audio_float = audio_data.astype(np.float32)
                max_val = np.max(np.abs(audio_float))
                
                if max_val > 1.0:
                     audio_float /= 32768.0

                cent_val, slope_val = compute_gated_stats(audio_float, sampling_rate)

                if cent_val > 0:
                    cent_str = f"{cent_val / 1000:.2f} kHz"
                    slope_str = f"{slope_val / 1000:.2f} kHz/s"
                    
            except Exception as e:
                cent_str = "Err"; slope_str = "Err"
                logger.error(f"Error computing sample stats: {e}")

        self.duration_pane = pn.pane.Markdown(f"**Duration:** {duration:.2f}s", margin=(2,0))
        self.stats_col = pn.Column(
            self.duration_pane,
            pn.pane.Markdown(f"**Centroid:** {cent_str}", margin=(2,0)),
            pn.pane.Markdown(f"**Slope:** {slope_str}", margin=(2,0)),
            width=120, align='center', margin=(10, 10), css_classes=['stat-box']
        )

        notated_file = pathlib.Path(row_data.notated_path).stem
        file_tooltip = custom_tooltip(
            f"File: {notated_file}\nIndex: {idx}\nTime: {row_data.onset_s:.2f}s - {row_data.offset_s:.2f}s",
            direction="right",
            margin=(10, 15),
        )

        self.text_input = pn.widgets.TextInput(placeholder="Correction", width=140, margin=(5, 0))
        self.text_input.param.watch(self.on_correction_notify, "value")
        self.label_status = pn.pane.Markdown("", styles={"font-size": "11px", "color": "orange"})

        self.edit_btn = pn.widgets.Button(
            name="Edit boundaries", button_type="primary",
            width=140, height=30, margin=(4, 0, 0, 0),
            stylesheets=["""
                button.bk-btn {
                    background-color: #2563eb !important;
                    border-color: #2563eb !important;
                    color: #ffffff !important;
                    font-weight: 600 !important;
                    font-size: 12px !important;
                    border-radius: 6px !important;
                }
                button.bk-btn:hover { background-color: #1d4ed8 !important; }
            """],
        )
        self.edit_btn.on_click(self._open_bounds_editor)
        self.bounds_status = pn.pane.HTML("", styles={"font-size": "11px"})

        input_section = pn.Column(
            pn.Row(
                pn.pane.Markdown(f"**{self.label}**", styles={'font-size': '14px'}, margin=(0, 5, 0, 0)),
                self.label_status
            ),
            self.text_input,
            self.edit_btn,
            self.bounds_status,
            width=150, align='center'
        )

        self._card = pn.Row(
            self.number_pane, file_tooltip, self.img, self.audio_col,
            pn.Spacer(width=20), self.stats_col, pn.Spacer(width=10), input_section,
            sizing_mode="stretch_width",
            align="center",
        )
        self.layout = pn.Column(
            self._card,
            css_classes=['sample-card'],
            sizing_mode="stretch_width",
        )

    def _open_bounds_editor(self, event):
        """Swap the card for the editor; Validate and Cancel swap it back."""
        try:
            editor = BoundsEditor(
                self.row_data, self.idx,
                on_validate=self._commit_bounds,
                on_cancel=self._close_bounds_editor,
                config=self.controler.config,
                neighbours=self._neighbours(),
            )
        except Exception as error:
            logger.exception("Could not open the bounds editor")
            self.bounds_status.object = (
                f"<span style='color:#dc2626;'>Editor error: {error}</span>"
            )
            return
        self.parent.open_modal(editor.layout)

    def _close_bounds_editor(self):
        self.parent.close_modal()

    def _neighbours(self):
        """The other annotations of the same file, to show and to warn about.

        Silence is left out: growing a phrase into the silence beside it is the
        correction this editor exists for, so warning about it would fire on
        almost every move.
        """
        df = self.controler.corpus.dataset
        silence_tag = self.controler.config.transforms.annots.silence_tag
        same_file = df[(df["notated_path"] == self.row_data.notated_path)
                       & (df["label"] != silence_tag)]
        others = same_file[
            (same_file["onset_s"] != self.row_data.onset_s)
            | (same_file["offset_s"] != self.row_data.offset_s)
        ]
        # as far as the editor can widen its view, so a neighbour appears
        # as soon as it comes into sight
        window = (self.row_data.onset_s - MARGIN_MAX_S,
                  self.row_data.offset_s + MARGIN_MAX_S)
        near = others[(others["offset_s"] > window[0]) & (others["onset_s"] < window[1])]
        return list(near.itertuples())


    def _refresh_thumbnail(self, onset, offset):
        """Redraw the card with the bounds just validated.

        The correction is only pending — the corpus changes on Save — so the
        card is redrawn from the new bounds directly, rather than waiting for a
        rebuild that would come several edits later.
        """
        try:
            spec = self.controler.render_segment(
                self.row_data.notated_path, onset, offset
            )
        except Exception:
            logger.exception("Could not redraw the corrected segment")
            return
        self.img.object = spec[0]
        players = [p for p in self.audio_col if isinstance(p, pn.pane.Audio)]
        for player, audio in zip(players, (spec[1], spec[2])):
            player.object = audio

    def _commit_bounds(self, key, bounds):
        self.bounds_correction = (float(bounds[0]), float(bounds[1]))
        self._refresh_thumbnail(*self.bounds_correction)
        self.duration_pane.object = f"**Duration:** {bounds[1] - bounds[0]:.2f}s"
        self.bounds_status.object = (
            f"<span style='color:#16a34a;'>bounds "
            f"{bounds[0]:.3f}–{bounds[1]:.3f} s pending</span>"
        )
        if not self.bounds_corrected:
            self.bounds_corrected = True
            self.parent.listen_correction(self.label, increment=1)
        self._close_bounds_editor()

    def set_focused(self, focused):
        self.layout.css_classes = ["sample-card", "sample-focus"] if focused else ["sample-card"]
        self.layout.styles = {"outline": "3px solid #f59e0b"} if focused else {}

    @property
    def correction(self):
        return self.text_input.value

    def on_correction_notify(self, events):
        validation = self.parent.check_correction(self.text_input.value)
        self.label_status.object = "" if validation else "New class"
        if self.text_input.value == "":
            if self.corrected:
                self.corrected = False
                self.parent.listen_correction(self.label, increment=-1)
        else:
            if not self.corrected:
                self.corrected = True
                self.parent.listen_correction(self.label, increment=1)