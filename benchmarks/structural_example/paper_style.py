"""One figure style for a whole paper.

Copy this file next to the paper's figure scripts, set the values in PAPER once, and use it in every
script so that no script sets fonts, sizes or colours on its own:

    import paper_style as ps

    ps.apply()                                   # once, before any figure is made
    fig, ax = ps.figure("single", aspect=0.72)   # drawn at the width it will be printed at
    ax.plot(x, y, label="Model")
    ax.set_xlabel("Flow velocity (m/s)")           # quantity and unit on every axis
    ps.panel_labels(fig.axes)                    # (a), (b), ... for multi-panel figures
    ps.save(fig, "figures/fig03_scaling")        # writes .pdf (vector) and .png, and audits the figure

Only Matplotlib is required.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib import font_manager

# ----------------------------------------------------------------------------- per-paper settings
PAPER = {
    # Print widths of the target journal in millimetres. Check the journal's current guide for authors.
    # SoftwareX/Elsevier: 90 mm single column. "full" is the manuscript text width
    # (elsarticle preprint, 12pt: 390 pt = 137.2 mm); figures are included at these widths.
    "widths_mm": {"single": 90.0, "full": 137.2, "double": 190.0},
    # Width of the text block in the manuscript as compiled now (used for widths given as a fraction).
    "textwidth_mm": 137.2,
    # "sans" or "serif". Use the same family in every figure, including diagrams drawn in LaTeX.
    "family": "sans",
    "sans_fonts": ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "TeX Gyre Heros", "DejaVu Sans"],
    "serif_fonts": ["Times New Roman", "Times", "Liberation Serif", "Nimbus Roman", "TeX Gyre Termes", "STIXGeneral",
                    "DejaVu Serif"],
    # Text sizes in points at the printed width.
    "base_pt": 8.0,      # axis labels, legend titles, panel labels
    "small_pt": 7.0,     # tick labels, legend entries, annotations
    "min_pt": 6.0,       # nothing smaller than this
    "line_pt": 1.2,      # data lines
    "frame_pt": 0.6,     # axes, ticks, grid
    "raster_dpi": 300,   # for .png copies and rasterized layers; use 600 for line art that must be raster
}

# Okabe-Ito palette: distinguishable with the common forms of colour-vision deficiency.
OKABE_ITO = {
    "blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "orange": "#E69F00",
    "sky": "#56B4E9", "purple": "#CC79A7", "black": "#000000", "yellow": "#F0E442",
}
CATEGORICAL = [OKABE_ITO[k] for k in ("blue", "vermillion", "green", "orange", "sky", "purple", "black")]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1))]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]
SEQUENTIAL = "viridis"      # ordered data, low to high. "cividis" is an alternative.
DIVERGING = "RdBu_r"        # data with a meaningful midpoint; centre the norm on that midpoint
INK = "#222222"             # text and axes
MUTED = "#8a8a8a"           # context, reference lines, secondary annotation

MM = 1.0 / 25.4


def _resolve_font(names: list[str]) -> str:
    for name in names:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except Exception:
            continue
    return names[-1]


def font_name() -> str:
    """The font family in use, after falling back to what is installed."""
    key = "sans_fonts" if PAPER["family"] == "sans" else "serif_fonts"
    return _resolve_font(PAPER[key])


def apply(**overrides) -> dict:
    """Set Matplotlib's defaults from PAPER. Call once per script. Keyword arguments override PAPER."""
    PAPER.update(overrides)
    font = font_name()
    sans = PAPER["family"] == "sans"
    rc = {
        "font.family": "sans-serif" if sans else "serif",
        "font.sans-serif": [font] + PAPER["sans_fonts"],
        "font.serif": [font] + PAPER["serif_fonts"],
        "font.size": PAPER["base_pt"],
        "axes.labelsize": PAPER["base_pt"], "axes.titlesize": PAPER["base_pt"],
        "figure.titlesize": PAPER["base_pt"], "figure.labelsize": PAPER["base_pt"],
        "xtick.labelsize": PAPER["small_pt"], "ytick.labelsize": PAPER["small_pt"],
        "legend.fontsize": PAPER["small_pt"], "legend.title_fontsize": PAPER["small_pt"],
        # math in the same font as the text, so a figure embeds one family
        "mathtext.fontset": "custom", "mathtext.rm": font, "mathtext.it": f"{font}:italic",
        "mathtext.bf": f"{font}:bold", "mathtext.sf": font, "mathtext.cal": f"{font}:italic",
        "mathtext.fallback": "stixsans" if sans else "stix",
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.linewidth": PAPER["frame_pt"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.prop_cycle": cycler(color=CATEGORICAL),
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": True,
        "lines.linewidth": PAPER["line_pt"], "lines.markersize": 3.5, "lines.markeredgewidth": 0.0,
        "patch.linewidth": PAPER["frame_pt"], "hatch.linewidth": 0.4,
        "xtick.major.width": PAPER["frame_pt"], "ytick.major.width": PAPER["frame_pt"],
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.direction": "out", "ytick.direction": "out",
        "grid.linewidth": 0.4, "grid.color": "#d0d0d0",
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.3,
        "image.cmap": SEQUENTIAL,
        "figure.dpi": 150, "savefig.dpi": PAPER["raster_dpi"], "figure.constrained_layout.use": True,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",   # real, editable text in vector files
    }
    mpl.rcParams.update(rc)
    return rc


def width_in(width="single") -> float:
    """Figure width in inches from a name ("single", "onehalf", "double"), a fraction of the text
    width (0 < value <= 1), or a number of millimetres (value > 1)."""
    if isinstance(width, str):
        return PAPER["widths_mm"][width] * MM
    if 0 < width <= 1:
        return width * PAPER["textwidth_mm"] * MM
    return float(width) * MM


def figure(width="single", aspect: float = 0.72, height_mm: float | None = None, nrows: int = 1, ncols: int = 1, **kw):
    """plt.subplots at the printed width. `aspect` is height / width of the whole figure."""
    w = width_in(width)
    h = height_mm * MM if height_mm else w * aspect
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), **kw)
    fig._paper_width_in = w
    return fig, axes


def panel_labels(axes, style: str = "({})", start: str = "a", x: float = 0.0, y: float = 1.03, **kw):
    """Label panels (a), (b), ... above the top-left corner of each axes."""
    import numpy as np
    for i, ax in enumerate(np.ravel(axes)):
        ax.text(x, y, style.format(chr(ord(start) + i)), transform=ax.transAxes, ha="left", va="bottom",
                fontsize=PAPER["base_pt"], fontweight="bold", **kw)


def series_style(i: int) -> dict:
    """Colour, line style and marker for series i, so series differ by more than colour."""
    return {"color": CATEGORICAL[i % len(CATEGORICAL)], "linestyle": LINESTYLES[i % len(LINESTYLES)],
            "marker": MARKERS[i % len(MARKERS)]}


def audit(fig) -> list[str]:
    """Problems that can be found without looking at the figure. An empty list is not a pass:
    render the file and look at it as well."""
    problems = []
    from matplotlib.text import Text
    small = {}
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < PAPER["min_pt"] - 1e-6:
            small[t.get_text().strip()[:25]] = t.get_fontsize()
    if small:
        problems.append(f"text below {PAPER['min_pt']} pt: " + ", ".join(f"'{k}' ({v:.1f} pt)" for k, v in list(small.items())[:6]))
    w = fig.get_figwidth()
    widest = max(list(PAPER["widths_mm"].values()) + [PAPER["textwidth_mm"]]) * MM
    if w > widest + 0.02:
        problems.append(f"width {w / MM:.0f} mm is wider than the widest printed width ({widest / MM:.0f} mm); "
                        "draw the figure at the size it is printed at (ps.figure or ps.width_in)")
    for ax in fig.axes:
        if not ax.axison or ax.get_label() == "<colorbar>":
            continue
        if ax.xaxis.get_visible() and ax.get_xticks().size and not ax.get_xlabel() and not ax.get_shared_x_axes().get_siblings(ax)[1:]:
            problems.append("an x axis has no label (quantity and unit)")
        if ax.yaxis.get_visible() and ax.get_yticks().size and not ax.get_ylabel() and not ax.get_shared_y_axes().get_siblings(ax)[1:]:
            problems.append("a y axis has no label (quantity and unit)")
    return sorted(set(problems))


def save(fig, stem, formats=("pdf", "png"), tight: bool = False, strict: bool = False, close: bool = True) -> list[Path]:
    """Save `stem`.pdf (vector) and `stem`.png, after auditing the figure.

    The figure keeps its exact printed width unless tight=True, which crops to the ink and so changes
    the size. Maps and images are usually saved with formats=("png",) or with rasterized layers inside
    a PDF. strict=True raises on audit problems instead of warning.
    """
    problems = audit(fig)
    if problems:
        msg = f"{stem}: " + "; ".join(problems)
        if strict:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=2)
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for ext in formats:
        path = stem.with_suffix("." + ext)
        kw = {"bbox_inches": "tight", "pad_inches": 0.02} if tight else {}
        fig.savefig(path, dpi=PAPER["raster_dpi"], **kw)
        out.append(path)
    if close:
        plt.close(fig)
    return out
