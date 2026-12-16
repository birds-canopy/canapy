# Author: Axel Arnaud
# Licence: BSD-3-Clause
# Copyright: Axel Arnaud
"""Light and dark colours of the dashboard.

Use these names in the CSS of the pages, ``color: var(--c-muted)``, never a hex code:
the page then follows the theme. The figures are drawn once for both themes, with
``neutral_figure`` (Bokeh) or ``neutral_axes`` (matplotlib).
"""
from urllib.parse import quote

import panel as pn
from bokeh.models import ColorBar, CustomJS

# name: (light, dark)
# In the dark, the nearer a surface, the lighter: page < surface < inset < control.
# Keep 4.5:1 between a text and its background, 3:1 for the outline of a field.
COLOURS = {
    "page": ("#f8fafc", "#0e0f11"),
    "surface": ("#ffffff", "#191a1d"),
    "inset": ("#f8fafc", "#222327"),  # a card inside a card
    "field": ("#ffffff", "#0e0f11"),  # where one types: hollow in the dark
    "stats-bg": ("#eff6ff", "#191a1d"),
    "stats-border": ("#93c5fd", "#363a3f"),
    "backdrop": ("rgba(15, 23, 42, 0.55)", "rgba(0, 0, 0, 0.7)"),
    "spinner": ("#0f0f0f", "#7cbcff"),
    "spinner-track": ("#f0f0f0", "#3a3e44"),
    "field-border": ("#e5e7eb", "#696e77"),
    "overlay": ("#ffffff", "#222327"),
    "tooltip": ("#1f2937", "#3a3e44"),
    "tooltip-border": ("#1f2937", "#5a6169"),
    "control": ("#f3f3f3", "#2e3135"),
    "hover": ("#eceef1", "#3a3e44"),
    "border": ("#e5e7eb", "#363a3f"),
    "border-strong": ("#d1d5db", "#5a6169"),
    "text": ("#111827", "#edeef0"),
    "text-soft": ("#374151", "#d3d6db"),
    "muted": ("#6b7280", "#a9aeb6"),
    "faint": ("#9ca3af", "#868c95"),
    "blue": ("#2563eb", "#7cbcff"),
    "blue-strong": ("#1d4ed8", "#a8d2ff"),
    "blue-bg": ("#eff6ff", "#12263f"),
    "blue-bg-hover": ("#dbeafe", "#173354"),
    "blue-border": ("#93c5fd", "#2c5c93"),
    "green": ("#16a34a", "#4cc98a"),
    "green-strong": ("#166534", "#8fe0b4"),
    "green-bg": ("#f0fdf4", "#14291f"),
    "green-bg-strong": ("#dcfce7", "#1a3a2a"),
    "green-bg-hover": ("#bbf7d0", "#224a36"),
    "green-border": ("#86efac", "#2f6e4d"),
    "red": ("#dc2626", "#ff9592"),
    "red-strong": ("#be123c", "#ffb3b1"),
    "red-bg": ("#fff1f2", "#35171b"),
    "red-bg-hover": ("#ffe4e6", "#4a1d24"),
    "red-border": ("#fda4af", "#8c3a42"),
    "amber": ("#d97706", "#f2b84b"),
    "amber-strong": ("#92400e", "#f8d48e"),
    "amber-bg": ("#fffbeb", "#2e2210"),
    "amber-bg-strong": ("#fef3c7", "#3f2e12"),
    "amber-border": ("#f59e0b", "#8a6420"),
    "link": ("#0072b5", "#7cbcff"),
    "purple-strong": ("#6d28d9", "#c5b5ff"),
    "purple-bg": ("#f5f3ff", "#271f3d"),
    "purple-border": ("#ddd6fe", "#54448a"),
    # of the Bokeh widgets: their own colours in the light
    "widget-border": ("#cccccc", "#696e77"),
    "widget-line": ("#e6e6e6", "#363a3f"),
    "widget-text": ("#333333", "#edeef0"),
    "alert-light": ("#fcfcfd", "#222327"),
    "table-header": ("#ffffff", "#222327"),
    "table-header-text": ("#555555", "#d3d6db"),
    "table-line": ("#dddddd", "#2e3135"),
    "score-header": ("#222222", "#222327"),
    "score-header-text": ("#ffffff", "#d3d6db"),
    "row": ("#efefef", "#1f2023"),
    "row-hover": ("#bbbbbb", "#2e3135"),
    "current": ("#111827", "#4cc98a"),  # outline of the current page in the side bar
    "primary": ("#0072b5", "#2b6fd6"),
    "load": ("#4f46e5", "#2b6fd6"),
    "load-hover": ("#4338ca", "#3d7de0"),
    "edit": ("#2563eb", "#2b6fd6"),
    "edit-hover": ("#1d4ed8", "#3d7de0"),
    "success": ("#5cb85c", "#23804a"),
    "warning": ("#f0ad4e", "#9a6410"),
}

# text and background of the pictures drawn once for both themes: readable on either
NEUTRAL = "#838992"
CLEAR = "rgba(0, 0, 0, 0)"


def _variables(index):
    return "".join(f"--c-{name}: {pair[index]};" for name, pair in COLOURS.items())


def _arrow(colour):
    """The arrow of the drop-down lists, a picture in the stylesheet of Bokeh."""
    return ("url('data:image/svg+xml;utf8,<svg version=\"1.1\" viewBox=\"0 0 25 20\" "
            "xmlns=\"http://www.w3.org/2000/svg\"><path d=\"M 0,0 25,0 12.5,20 Z\" "
            f"fill=\"{colour}\"/></svg>')")


def _icon(paths):
    """A line icon, as a mask: it takes the colour of the background of the element."""
    svg = ("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' "
           "stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'>"
           f"{paths}</svg>")
    return f'url("data:image/svg+xml,{quote(svg)}")'


_MOON = _icon("<path d='M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z'/>")
_SUN = _icon("<circle cx='12' cy='12' r='4.5'/><path d='M12 2v2M12 20v2M4.9 4.9l1.4 1.4"
             "M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4'/>")


# the alerts of Panel: its variable, then the colour it takes in the dark
_ALERTS = "".join(
    f"--{alert}-{part}: var(--c-{colour}{suffix}) !important;"
    for alert, colour in (("primary", "blue"), ("info", "blue"), ("success", "green"),
                          ("warning", "amber"), ("danger", "red"))
    for part, suffix in (("text-color", "-strong"), ("bg-subtle", "-bg"),
                         ("border-subtle", "-border"))
)

THEME_CSS = f"""
:root {{
    {_variables(0)}
    --c-icon: {_MOON};
    --c-arrow: {_arrow("black")};
    --c-in-light: block;
    --c-in-dark: none;
    --c-preset-fill: 100%;
    --design-background-color: var(--c-surface);
    --design-background-text-color: var(--c-text);
    --design-surface-color: var(--c-control);
    --design-surface-text-color: var(--c-text);
    --design-primary-color: var(--c-primary);
    color-scheme: light;
}}
:root.canapy-dark {{
    {_variables(1)}
    --c-icon: {_SUN};
    --c-arrow: {_arrow("silver")};
    --c-in-light: none;
    --c-in-dark: block;
    --c-preset-fill: 20%;
    color-scheme: dark;
}}
html, body {{ background-color: var(--c-page); color: var(--c-text); }}
:host {{
    {_ALERTS}
    --light-text-color: var(--c-muted) !important;
    --light-bg-subtle: var(--c-alert-light) !important;
    --light-border-subtle: var(--c-border) !important;
}}
.theme-light-only {{ display: var(--c-in-light) !important; }}
.theme-dark-only {{ display: var(--c-in-dark) !important; }}
a[href]:not([class]):not([style]) {{ color: var(--c-link); }}
"""

# the colours written in the stylesheets of Bokeh and Tabulator
_WIDGETS_CSS = """
.bk-input, .bk-menu { border-color: var(--c-widget-border); }
.bk-input { background-color: var(--c-field) !important; }
.bk-menu { background-color: var(--c-surface); }
.bk-menu > :not(.bk-divider):hover, .bk-menu > :not(.bk-divider).bk-active {
    background-color: var(--c-widget-line);
}
.bk-input-group > .bk-spin-wrapper > .bk-spin-btn.bk-spin-btn-up:before {
    border-bottom-color: var(--c-text);
}
.bk-input-group > .bk-spin-wrapper > .bk-spin-btn.bk-spin-btn-down:before {
    border-top-color: var(--c-text);
}
.bk-btn-success, .bk-active.bk-btn-success {
    background-color: var(--c-success);
    border-color: var(--c-success);
}
.bk-btn-warning, .bk-active.bk-btn-warning {
    background-color: var(--c-warning);
    border-color: var(--c-warning);
}
select:not([multiple]).bk-input { background-image: var(--c-arrow); }
.bk-btn-light { color: var(--c-widget-text); background-color: var(--c-surface); }
.bk-btn-light:hover, .bk-active.bk-btn-light { background-color: var(--c-control); }
.bk-header { border-color: var(--c-widget-line) !important; }
.bk-tab:hover { background-color: var(--c-control); }
.bk-tab.bk-active {
    color: var(--c-widget-text);
    background-color: var(--c-surface);
    border-color: var(--c-widget-line);
}
:host(.loader) div::after { background: var(--c-spinner-track) !important; }
:host(.loader.spin) div::after {
    background: linear-gradient(135deg, var(--c-spinner-track) 50%, transparent 50%),
        linear-gradient(45deg, var(--c-spinner-track) 50%, var(--c-spinner) 50%) !important;
}
.noUi-target { background: var(--c-control); border-color: var(--c-widget-border); box-shadow: none; }
/* (loaded after this one, hence the !important) */
.tabulator, .tabulator .tabulator-tableholder .tabulator-table {
    background-color: var(--c-surface) !important;
    color: var(--c-widget-text) !important;
}
.tabulator .tabulator-header, .tabulator .tabulator-header .tabulator-col {
    background-color: var(--c-table-header) !important;
    color: var(--c-table-header-text) !important;
}
.tabulator-row, .tabulator-row .tabulator-cell, .tabulator .tabulator-header .tabulator-col {
    border-color: var(--c-table-line) !important;
}
.tabulator-row { background-color: var(--c-surface) !important; }
.tabulator-row.tabulator-row-even { background-color: var(--c-row) !important; }
.tabulator-row.tabulator-selectable:hover { background-color: var(--c-row-hover) !important; }
"""

_TOGGLE_CSS = """
:host { position: absolute !important; top: 10px; right: 10px; width: auto !important; }
button.bk-btn {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 4px 6px !important;
    font-size: 0 !important;
}
button.bk-btn::before {
    content: "";
    display: block;
    width: 18px;
    height: 18px;
    margin: auto;
    background-color: var(--c-muted);
    mask: var(--c-icon) center / contain no-repeat;
    -webkit-mask: var(--c-icon) center / contain no-repeat;
}
button.bk-btn:hover { background: var(--c-hover) !important; }
button.bk-btn:hover::before { background-color: var(--c-text); }
"""

pn.config.raw_css += [THEME_CSS, _WIDGETS_CSS]


def theme_toggle():
    """The sun / moon button; the choice lasts as long as the browser tab."""
    button = pn.widgets.Button(name="Light / dark mode", width=32, height=28, margin=0, stylesheets=[_TOGGLE_CSS])
    button.js_on_click(code="""
        const dark = document.documentElement.classList.toggle("canapy-dark");
        sessionStorage.setItem("canapy-theme", dark ? "dark" : "light");
    """)
    return button


def restore_theme():
    """Put back the theme chosen in this tab when its page is reloaded; light otherwise."""
    if pn.state.curdoc is not None:
        pn.state.curdoc.js_on_event("document_ready", CustomJS(code="""
            if (sessionStorage.getItem("canapy-theme") === "dark")
                document.documentElement.classList.add("canapy-dark");
        """))


def neutral_figure(fig):
    """Make a Bokeh figure readable on both themes: no background, grey text."""
    fig.background_fill_color = fig.border_fill_color = None
    fig.outline_line_color = None
    if fig.title is not None:
        fig.title.text_color = NEUTRAL
    for axis in fig.axis:
        axis.update(axis_label_text_color=NEUTRAL, major_label_text_color=NEUTRAL,
                    axis_line_color=NEUTRAL, major_tick_line_color=NEUTRAL,
                    minor_tick_line_color=NEUTRAL)
    for grid in fig.grid:
        grid.update(grid_line_color=NEUTRAL, grid_line_alpha=0.2)
    for bar in fig.select({"type": ColorBar}):
        bar.update(background_fill_color=None, major_label_text_color=NEUTRAL)
    return fig


def neutral_axes(fig):
    """Make a matplotlib figure readable on both themes: no background, grey text."""
    fig.patch.set_alpha(0)
    for ax in fig.axes:
        ax.patch.set_alpha(0)
        ax.tick_params(colors=NEUTRAL)
        ax.xaxis.label.set_color(NEUTRAL)
        ax.yaxis.label.set_color(NEUTRAL)
        for spine in ax.spines.values():
            spine.set_color(NEUTRAL)
    return fig
