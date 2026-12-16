# Author: Nathan Trouvain at 18/07/2023 <nathan.trouvain<at>inria.fr>
# Licence: BSD-3-Clause
# Copyright: Nathan Trouvain
import math
from pathlib import Path

import matplotlib
import panel as pn
import pandas as pd

from canapy.plots import plot_bokeh_confusion_matrix

from ..helpers import SubDash, Registry, custom_tooltip
from ..theme import neutral_figure

pn.extension("tabulator")

MAX_SAMPLE_DISPLAY = 10

MERGE_CSS = """
:host {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
.dashboard-col {
    background-color: var(--c-surface);
    border-radius: 8px;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    padding: 15px;
    border: 1px solid var(--c-border);
    height: 100%;           
    display: flex;          
    flex-direction: column; 
    overflow: hidden;       
    box-sizing: border-box;
}
.inner-metric-card {
    background-color: var(--c-inset);
    border: 1px solid var(--c-border);
    border-radius: 6px;
    padding: 10px;
}
.col-header {
    font-size: 16px;
    font-weight: 700;
    color: var(--c-text);
    margin-bottom: 15px;
    border-bottom: 2px solid var(--c-border);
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
    background-color: var(--c-inset);
    border: 1px solid var(--c-border);
    border-radius: 6px;
    margin-bottom: 15px;
}
.corrector-input input {
    text-align: center;
    font-size: 13px;
    color: var(--c-text-soft);
    font-weight: 500;
}
"""

class ClassMergeDashboard(SubDash):
    def __init__(self, parent):
        super().__init__(parent)
        
        pn.config.raw_css.append(MERGE_CSS)

        self.metrics = MetricsView(self)
        self.repertoire = RepertoireView(self, num_panel=2, orientation="column")
        self.corrector = CorrectorView(self)
        
        self.layout = pn.Column(
            pn.Column(
                pn.Row(
                    pn.pane.HTML(
                        "<div class='col-header' style='margin-bottom:0;'>1. Evaluation Metrics</div>",
                        margin=(0, 0, 0, 0),
                    ),
                    pn.pane.HTML(
                        _f1_badges_html(self.controler),
                        margin=(0, 0, 0, 16),
                    ),
                    align="center",
                    margin=(0, 0, 15, 0),
                    sizing_mode="stretch_width",
                ),
                self.metrics.layout,
                styles={
                    "background-color": "var(--c-surface)",
                    "border-radius": "8px",
                    "box-shadow": "0 1px 3px rgba(0,0,0,0.1)",
                    "padding": "15px",
                    "border": "1px solid var(--c-border)",
                    "box-sizing": "border-box",
                    "height": "fit-content",
                },
                sizing_mode="stretch_width",
            ),
            pn.Spacer(height=15),
            pn.Row(
                pn.Column(
                    pn.pane.HTML("<div class='col-header' style='border-bottom: none;'>2. Class Correction</div>"),
                    self.corrector.layout,
                    css_classes=['dashboard-col'],
                    styles={"min-width": "300px", "max-width": "420px"},
                    sizing_mode="stretch_height",
                ),
                pn.Spacer(width=15),
                pn.Column(
                    pn.pane.HTML("<div class='col-header'>3. Audio Repertoire</div>"),
                    pn.Column(self.repertoire.layout, css_classes=['scrollable-content'], sizing_mode="stretch_both"),
                    css_classes=['dashboard-col'],
                    sizing_mode="stretch_both",
                ),
                sizing_mode="stretch_both",
                min_height=500,
            ),
            sizing_mode="stretch_both",
        )


_REPORT_TOOLTIP = (
    "<b>How to read:</b> Precision = of all predicted as X, how many were really X. "
    "Recall = of all real X, how many were found. F1 = balance between the two.<br><br>"
    "<b>Summary</b>: Accuracy = overall correct predictions. "
    "Macro avg = mean across classes (ignores class size). "
    "Weighted avg = mean weighted by number of samples per class.<br>"
    "<b>Per class</b>: same metrics broken down for each label. "
    "Colours go from red (0%) to green (100%)."
)

_CM_TOOLTIP = (
    "<b>How to read the confusion matrix:</b><br>"
    "Each <b>row</b> is a true label, each <b>column</b> is what the model predicted.<br>"
    "Cell colour = <b>recall</b>: the fraction of that true label predicted as the column label "
    "(rows sum to 100%).<br>"
    "The <b>diagonal</b> is correct classifications — a strong dark-blue diagonal is good. "
    "Off-diagonal cells show which labels get confused.<br><br>"
    "<b>Scale</b>: Linear shows recall directly; Log spreads out small off-diagonal values "
    "so rare confusions become visible. 0 stays white."
)

_SUMMARY_ROWS = {"accuracy", "macro avg", "weighted avg"}

_RATES_TOOLTIP = (
    "<b>SER</b> — syllable error rate: the "
    "Levenshtein edit distance between the predicted and the true sequence of "
    "segment labels, divided by the length of the true sequence. Insertions, "
    "deletions and substitutions all count. Normalised by the reference alone, "
    "so it is asymmetric and <b>can exceed 100%</b>.<br>"
    "Sequences hold one label per continuous run, silence removed — a segment "
    "split in two by the model costs one insertion.<br><br>"
    "<b>FER</b> — frame error rate: the share of frames whose label differs "
    "from the reference, silence frames included. It is the complement of the "
    "<i>accuracy</i> row of the Summary table.<br><br>"
    "Lower is better for both. FER weighs every frame equally, so it is "
    "dominated by long segments; SER weighs every segment equally and ignores "
    "timing entirely. They fail in different ways — read them together."
)


def _rate_badge(label, value, tooltip_note):
    display = "—" if value is None or value != value else f"{value:.1%}"
    return (
        f"<div style='background:var(--c-inset);border:1px solid var(--c-border);border-radius:8px;"
        f"padding:6px 14px;min-width:96px;'>"
        f"<div style='font-size:10px;font-weight:700;color:var(--c-muted);"
        f"text-transform:uppercase;letter-spacing:.5px;'>{label}</div>"
        f"<div style='font-size:18px;font-weight:700;color:var(--c-text);line-height:1.2;'>"
        f"{display}</div>"
        f"<div style='font-size:10px;color:var(--c-faint);'>{tooltip_note}</div>"
        f"</div>"
    )


def _rates_html(ser_df, fer):
    """SER and FER side by side."""
    ser_mean = ser_df["ser"].mean() if ser_df is not None and len(ser_df) else None
    ser_std = ser_df["ser"].std() if ser_df is not None and len(ser_df) else None

    spread = "—" if ser_std is None or ser_std != ser_std else f"± {ser_std:.1%} over files"
    return (
        "<div style='display:flex;gap:8px;align-items:stretch;'>"
        + _rate_badge("SER", ser_mean, spread)
        + _rate_badge("FER", fer, "all frames")
        + "</div>"
    )

_MODEL_COLORS = [
    ("var(--c-blue-bg)", "var(--c-blue-strong)", "var(--c-blue-border)"),   # blue  — model 0
    ("var(--c-purple-bg)", "var(--c-purple-strong)", "var(--c-purple-border)"),   # purple — model 1
    ("var(--c-green-bg)", "var(--c-green-strong)", "var(--c-green-border)"),   # green  — model 2
]


def _f1_badges_html(controler):
    metrics = controler.metrics
    model_names = []
    for split_data in metrics.values():
        model_names = list(split_data["report"].keys())
        break

    def get_f1(split, name):
        try:
            return pd.DataFrame(metrics[split]["report"][name]).T.loc["weighted avg", "f1-score"]
        except Exception:
            return None

    parts = []
    for i, name in enumerate(model_names):
        bg, fg, border = _MODEL_COLORS[i % len(_MODEL_COLORS)]
        train_f1 = get_f1("train", name)
        test_f1  = get_f1("test",  name)
        train_str = f"{train_f1:.1%}" if train_f1 is not None else "—"
        test_str  = f"{test_f1:.1%}"  if test_f1  is not None else "—"
        parts.append(
            f"<div style='background:{bg};border:1px solid {border};border-radius:8px;"
            f"padding:5px 12px;font-size:11px;min-width:80px;'>"
            f"<div style='font-weight:700;color:{fg};font-size:11px;margin-bottom:4px;"
            f"text-transform:uppercase;letter-spacing:.5px;'>{name}</div>"
            f"<div style='display:flex;justify-content:space-between;gap:10px;'>"
            f"<span style='color:var(--c-muted);'>Train</span>"
            f"<span style='font-weight:700;color:var(--c-text);'>{train_str}</span>"
            f"</div>"
            f"<div style='display:flex;justify-content:space-between;gap:10px;margin-top:2px;'>"
            f"<span style='color:var(--c-muted);'>Test</span>"
            f"<span style='font-weight:700;color:var(--c-text);'>{test_str}</span>"
            f"</div>"
            f"</div>"
        )

    return (
        "<div style='display:flex;gap:8px;align-items:center;flex-wrap:wrap;'>"
        + "".join(parts)
        + "</div>"
    )


def _make_score_table(df):
    table = pn.widgets.Tabulator(df, disabled=True, theme='site', stylesheets=[
        ":host { --c-table-header: var(--c-score-header);"
        " --c-table-header-text: var(--c-score-header-text); }"
    ])
    table.style.pipe(_format_score_df)
    return table


def _score_shade(score):
    """Red to green, see-through so that the text stays readable on both themes."""
    if score != score:
        return ""
    r, g, b, _ = matplotlib.colormaps["RdYlGn"](float(score), bytes=True)
    return f"background-color: rgba({r}, {g}, {b}, 0.35)"


def _format_score_df(styler):
    styler.format(
        {
            "recall": lambda v: f"{v:.1%}" if v == v else "—",
            "precision": lambda v: f"{v:.1%}" if v == v else "—",
            "f1-score": "{:.1%}",
            "support": "{:,.0f}",
        }
    )
    cols = [c for c in ["recall", "precision", "f1-score"] if c in styler.data.columns]
    styler.map(_score_shade, subset=cols)
    styler.set_properties(**{'font-size': '12px', 'text-align': 'center'})
    return styler


class MetricsView(SubDash):
    def __init__(self, parent):
        super().__init__(parent)
        self.layout = self.build_tabs()

    def build_tabs(self):
        tabs = pn.Tabs(dynamic=True, sizing_mode="stretch_width")
        for split, metrics in self.controler.metrics.items():
            sub_tabs = pn.Tabs(dynamic=True, sizing_mode="stretch_width")
            for name, cm in metrics["cm"].items():
                classes = self.controler.classes
                _p0 = plot_bokeh_confusion_matrix(cm, classes, title=None, scale="linear")
                _p0.min_border = 10
                neutral_figure(_p0)
                bk = pn.pane.Bokeh(_p0)

                def _update(event, cm=cm, classes=classes, bk=bk):
                    scale = "log" if event.new == "Log" else "linear"
                    p = plot_bokeh_confusion_matrix(cm, classes, title=None, scale=scale)
                    p.min_border = 10
                    bk.object = neutral_figure(p)

                scale_toggle = pn.widgets.RadioButtonGroup(
                    options=["Linear", "Log"], value="Linear", button_type="default",
                    width=140, height=30,
                )
                scale_toggle.param.watch(_update, "value")

                heatmap_card = pn.Column(
                    pn.Row(
                        pn.pane.HTML("<span style='font-size:12px;color:var(--c-muted);font-weight:600;'>Scale</span>"),
                        scale_toggle,
                        custom_tooltip(_CM_TOOLTIP, direction="right", margin=(0, 0, 0, 6)),
                        align="center", margin=(0, 0, 6, 0),
                    ),
                    bk,
                    css_classes=['inner-metric-card'],
                    width=620,
                    height=580,
                )

                df = pd.DataFrame(metrics["report"][name]).T
                summary_idx = [i for i in df.index if i in _SUMMARY_ROWS]
                class_idx   = [i for i in df.index if i not in _SUMMARY_ROWS]

                _header_style = "font-size:11px;font-weight:700;color:var(--c-muted);text-transform:uppercase;letter-spacing:.5px;display:block;margin-bottom:4px;"
                tooltip = custom_tooltip(_REPORT_TOOLTIP, direction="right", margin=(0, 0, 0, 6))

                stats_card = pn.Column(
                    pn.Row(
                        pn.pane.HTML(f"<span style='{_header_style}'>Error rates</span>"),
                        custom_tooltip(_RATES_TOOLTIP, direction="right",
                                       margin=(0, 0, 0, 6)),
                        margin=(0, 0, 4, 0),
                    ),
                    pn.pane.HTML(
                        _rates_html(metrics.get("ser", {}).get(name),
                                    metrics.get("fer", {}).get(name))
                    ),
                    pn.Spacer(height=12),
                    pn.Row(
                        pn.pane.HTML(f"<span style='{_header_style}'>Summary</span>"),
                        tooltip,
                        margin=(0, 0, 4, 0),
                    ),
                    _make_score_table(df.loc[summary_idx]),
                    pn.Spacer(height=12),
                    pn.pane.HTML(f"<span style='{_header_style}'>Per class</span>"),
                    _make_score_table(df.loc[class_idx]),
                    css_classes=['inner-metric-card'],
                )

                sub_tabs.append(
                    (
                        name,
                        pn.Row(
                            heatmap_card,
                            pn.Spacer(width=15),
                            stats_card,
                            sizing_mode="stretch_width",
                        ),
                    ),
                )

            tabs.append((split.capitalize(), sub_tabs))
        return tabs


class RepertoireView(SubDash):
    def __init__(self, parent, num_panel, orientation, num_samples=MAX_SAMPLE_DISPLAY, page_size=None):
        super().__init__(parent)
        self.orientation = orientation
        self.num_samples = num_samples
        self.page_size = page_size
        self.registry = Registry()

        self.select_left = pn.widgets.Select(
            name="Class A",
            options=sorted(lbl for lbl in self.controler.corpus.dataset["label"].unique() if lbl != self.controler.config.transforms.annots.silence_tag),
            sizing_mode="stretch_width",
        )
        self.select_left.param.watch(self.on_select_left, "value")

        _desc = pn.pane.HTML(
            "<div style='color:var(--c-muted); font-size:12px; margin-bottom:8px;'>"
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

            self._left_col = pn.Column(self.select_left, pn.Spacer(height=5), self._placeholder(), sizing_mode="stretch_width")
            self._right_col = pn.Column(self.select_right, pn.Spacer(height=5), self._placeholder(), sizing_mode="stretch_width")
            self.layout = pn.Column(
                _desc,
                pn.Row(self._left_col, pn.Spacer(width=10), self._right_col, sizing_mode="stretch_width"),
                sizing_mode="stretch_width",
            )
        else:
            self._left_col = pn.Column(self.select_left, pn.Spacer(height=5), self._placeholder(), sizing_mode="stretch_width")
            self.layout = pn.Column(_desc, self._left_col, sizing_mode="stretch_width")

    @staticmethod
    def _placeholder():
        return pn.pane.HTML(
            "<div style='color:var(--c-faint);font-size:13px;padding:20px;text-align:center;'>"
            "Select a class above to load samples."
            "</div>"
        )

    def update_classes(self):
        new_classes = sorted(lbl for lbl in self.controler.corpus.dataset["label"].unique() if lbl != self.controler.config.transforms.annots.silence_tag)
        self.registry.clean()
        self.controler.clear_repertoire_cache()
        self.select_left.options = new_classes
        self._left_col[2] = self._placeholder()
        if hasattr(self, 'select_right'):
            self.select_right.options = new_classes
            self._right_col[2] = self._placeholder()

    def on_select_left(self, events):
        label = events.new
        if len(self.registry) > 10:
            self.registry.popitem()
        self.registry[label] = SampleView(self, label=label, orientation=self.orientation, num_samples=self.num_samples, page_size=self.page_size)
        self._left_col[2] = self.registry[label].layout

    def on_select_right(self, events):
        label = events.new
        if len(self.registry) > 10:
            self.registry.popitem()
        self.registry[label] = SampleView(self, label=label, orientation=self.orientation, num_samples=self.num_samples, page_size=self.page_size)
        self._right_col[2] = self.registry[label].layout


class SampleView(SubDash):
    def __init__(self, parent, label=None, orientation="column", num_samples=MAX_SAMPLE_DISPLAY, page_size=None):
        super().__init__(parent)
        self.orientation = orientation
        self.page_size = page_size
        selected_df = self.controler.corpus.dataset.query("label == @label")
        n = min(num_samples, len(selected_df))
        self.selected_df = selected_df.sample(n) if n > 0 else selected_df.iloc[:0]

        if page_size:
            self._page = 0
            self._n_pages = max(1, math.ceil(len(self.selected_df) / page_size))
            self._updating = False
            self._content = pn.Column(sizing_mode="stretch_width")
            self._prev_btn = pn.widgets.Button(name="<", width=32, height=30, button_type="default", margin=(0, 4))
            self._next_btn = pn.widgets.Button(name=">", width=32, height=30, button_type="default", margin=(0, 4))
            self._page_input = pn.widgets.IntInput(value=1, width=48, height=30, margin=(0, 2))
            self._total_label = pn.pane.HTML(
                f"<span style='font-size:13px;color:var(--c-text-soft);'>/ {self._n_pages}</span>",
                align="center", margin=(0, 6),
            )
            self._error_msg = pn.pane.HTML("", margin=(4, 0, 0, 0))
            self._prev_btn.on_click(self._on_prev)
            self._next_btn.on_click(self._on_next)
            self._page_input.param.watch(self._on_page_input, "value")
            pager = pn.Row(
                self._prev_btn, self._page_input, self._total_label, self._next_btn,
                align="center", margin=(8, 0, 4, 0),
            )
            self.layout = pn.Column(self._content, pager, self._error_msg, sizing_mode="stretch_width")
            self._render_page(0)
        else:
            self.layout = self._build_all(self.selected_df)

    def _make_cards(self, df, offset=0):
        if df.empty:
            return [pn.pane.HTML("<div style='color:var(--c-faint);font-size:13px;padding:20px;text-align:center;'>No samples available.</div>")]
        specs = self.controler.load_repertoire(df)
        sampling_rate = self.controler.config.transforms.audio.sampling_rate
        views = []
        for i, sp in enumerate(specs):
            visual_block = pn.Row(
                pn.pane.Markdown(f"**#{offset+i+1}**", styles={'font-size': '11px', 'color': 'var(--c-muted)'}, width=30, align='center'),
                pn.pane.Matplotlib(sp[0], format="png", dpi=200, tight=True, sizing_mode="stretch_width", height=100),
                sizing_mode="stretch_width",
                styles={"min-width": "120px", "max-width": "320px"},
                margin=(0, 10, 0, 0),
            )
            audio_block = pn.Column(
                pn.pane.HTML("<span style='font-size:10px;color:var(--c-muted);'>🔊 Context window (~1s around segment)</span>"),
                pn.pane.Audio(sp[1], sample_rate=round(sampling_rate), height=35, sizing_mode="stretch_width"),
                pn.Spacer(height=3),
                pn.pane.HTML("<span style='font-size:10px;color:var(--c-muted);'>🎯 Exact segment only</span>"),
                pn.pane.Audio(sp[2], sample_rate=round(sampling_rate), height=35, sizing_mode="stretch_width"),
                sizing_mode="stretch_width",
            )
            card_content = pn.FlexBox(
                visual_block, audio_block,
                align_items='center', justify_content='start',
                flex_wrap='wrap', gap=10, sizing_mode="stretch_width",
            )
            views.append(pn.Column(card_content, css_classes=['sample-card'], padding=(12, 20), sizing_mode="stretch_width"))
        return views

    def _build_all(self, df):
        views = self._make_cards(df)
        layout_cls = pn.Column if self.orientation == "column" else pn.Row
        return layout_cls(*views, sizing_mode="stretch_width")

    def _render_page(self, page):
        self._page = page
        start = page * self.page_size
        batch = self.selected_df.iloc[start:start + self.page_size]
        self._content.objects = self._make_cards(batch, offset=start)
        self._updating = True
        try:
            self._page_input.value = page + 1
        finally:
            self._updating = False

    def _on_prev(self, event):
        self._error_msg.object = ""
        self._render_page((self._page - 1) % self._n_pages)

    def _on_next(self, event):
        self._error_msg.object = ""
        self._render_page((self._page + 1) % self._n_pages)

    def _on_page_input(self, event):
        if self._updating:
            return
        val = event.new
        if val is None:
            return
        if 1 <= val <= self._n_pages:
            self._error_msg.object = ""
            self._render_page(val - 1)
        else:
            self._error_msg.object = (
                f"<span style='color:var(--c-red);font-size:11px;'>"
                f"Please enter a page number between 1 and {self._n_pages}.</span>"
            )


class CorrectorView(SubDash):
    def __init__(self, parent):
        super().__init__(parent)
        self.layout = self.build_display()

    def build_display(self):
        info = pn.pane.Markdown("Rename classes to merge them.", styles={'font-size': '13px', 'color': 'var(--c-muted)'})
        self.grid = pn.FlexBox(justify_content='center', gap=10)
        
        silence_tag = self.controler.config.transforms.annots.silence_tag
        for l in self.controler.classes:
            if l != silence_tag:
                self.grid.append(pn.widgets.TextInput(name=l, placeholder=l, width=120, css_classes=['corrector-input']))

        self.save_btn = pn.widgets.Button(name="Apply", button_type="primary", sizing_mode="stretch_width")
        self.save_btn.on_click(self.on_click_save)
        self.save_msg = pn.pane.Alert("", alert_type="success", visible=False)

        return pn.Column(
            info, 
            pn.Column(
                self.grid, 
                scroll=True, 
                sizing_mode="stretch_both",
            ),
            pn.Column(
                self.save_msg, 
                self.save_btn,
                sizing_mode="stretch_width",
                margin=(10, 0, 0, 0)
            ),
            sizing_mode="stretch_both"
        )

    def rebuild_grid(self):
        silence_tag = self.controler.config.transforms.annots.silence_tag
        self.grid.objects = [
            pn.widgets.TextInput(name=l, placeholder=l, width=120, css_classes=['corrector-input'])
            for l in self.controler.classes
            if l != silence_tag
        ]

    def on_click_save(self, events):
        new_corrections = {text.name: text.value for text in self.grid if isinstance(text, pn.widgets.TextInput) and text.value != ""}
        if new_corrections:
            self.controler.apply_live_corrections(new_corrections, "class")
            self.rebuild_grid()
            self.parent.repertoire.update_classes()
            self.parent.parent.sample_dashboard.repertoire_view.update_classes()
            self.parent.parent.sample_dashboard.build_class_selectors()
            self.save_msg.object = "Applied!"; self.save_msg.visible = True