"""Swatch sheet for the manuscript colour system.

Renders two review images from the constants in ``src/core/style.py``:

    results/style/palette_swatches.png / .pdf
        Every palette used by the manuscript figures, in display order, with
        the key, the hex value and the OKLCH coordinates that the palette
        validator checks: the ten interoceptive domains, the nine drug-class
        colours in both display orders, the difficult/positive contrast pair,
        the ordinal social-setting ramp and the two continuous colormaps.

    results/style/palette_cvd_simulation.png
        The domain and drug-class swatches under normal vision and under
        simulated deuteranopia, protanopia and tritanopia (Machado, Oliveira
        & Fernandes 2009 transforms at severity 1.0 -- the same simulation
        the dataviz palette validator uses).

Nothing here reads analysis results; it renders style constants only.

Usage
-----
    .venv/Scripts/python.exe src/visualization/manuscript/palette_sheet.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core import style  # noqa: E402
from src.core.style import (  # noqa: E402
    DIFF_COLORS,
    DIVERGING_CMAP,
    DOMAIN_COLORS,
    DOMAIN_LABELS,
    DOMAIN_LABELS_SHORT,
    DOMAIN_ORDER,
    DRUG_CLASS_COLORS,
    DRUG_CLASS_ORDER_ALL,
    DRUG_CLASS_ORDER_AROUSAL,
    FONT_SIZE_LABEL,
    FONT_SIZE_MIN,
    FONT_SIZE_PANEL,
    FONT_SIZE_TICK,
    INK,
    INK_LIGHT,
    SEQUENTIAL_CMAP,
    SOCIAL_COLORS,
    mm,
)

OUT_DIR = _ROOT / "results" / "style"
SHEET_WIDTH_MM = style.DOUBLE_COLUMN_MM

# ---------------------------------------------------------------------------
# Colour maths (OKLab + Machado 2009), local so the sheet has no extra deps
# ---------------------------------------------------------------------------

_M_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                   [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
_M_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                   [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])

#: Machado, Oliveira & Fernandes (2009) severity-1.0 transforms (linear RGB).
MACHADO = {
    "protan": np.array([[0.152286, 1.052583, -0.204868],
                        [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]]),
    "deutan": np.array([[0.367322, 0.860646, -0.227968],
                        [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]]),
    "tritan": np.array([[1.255528, -0.076749, -0.178779],
                        [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]]),
}


def _to_linear(srgb: np.ndarray) -> np.ndarray:
    srgb = np.asarray(srgb, float)
    return np.where(srgb <= 0.04045, srgb / 12.92,
                    ((np.abs(srgb) + 0.055) / 1.055) ** 2.4)


def _from_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(np.asarray(rgb, float), 0.0, 1.0)
    return np.where(rgb <= 0.0031308, rgb * 12.92,
                    1.055 * rgb ** (1 / 2.4) - 0.055)


def oklch(hex_colour: str) -> tuple[float, float, float]:
    """OKLCH lightness, chroma and hue (degrees) of an sRGB hex colour."""
    lms = _to_linear(np.array(to_rgb(hex_colour))) @ _M_LMS.T
    lab = np.cbrt(lms) @ _M_LAB.T
    return float(lab[0]), float(np.hypot(lab[1], lab[2])), \
        float(np.degrees(np.arctan2(lab[2], lab[1])) % 360)


def simulate_cvd(hex_colour: str, kind: str) -> tuple[float, float, float]:
    """Machado 2009 simulation of `hex_colour` under `kind` at severity 1.0."""
    lin = _to_linear(np.array(to_rgb(hex_colour)))
    return tuple(_from_linear(np.clip(MACHADO[kind] @ lin, 0.0, 1.0)))


def _relative_luminance(hex_colour: str) -> float:
    return float(_to_linear(np.array(to_rgb(hex_colour)))
                 @ np.array([0.2126, 0.7152, 0.0722]))


def contrast(hex_colour: str, surface: str = "#FFFFFF") -> float:
    """WCAG contrast ratio of a mark against the figure surface."""
    a, b = _relative_luminance(hex_colour), _relative_luminance(surface)
    hi, lo = max(a, b), min(a, b)
    return (hi + 0.05) / (lo + 0.05)


# ---------------------------------------------------------------------------
# Swatch-sheet primitives (all coordinates in millimetres)
# ---------------------------------------------------------------------------

ROW_H = 5.4          # mm per swatch row
SWATCH_W = 9.0       # mm
SWATCH_H = 3.8       # mm
COL_W = 57.0         # mm per column of rows
HEADER_H = 5.6       # mm above a block of rows


def _swatch_rows(ax, x0, y_top, header, entries, note=None):
    """Draw a titled column of `('label', '#hex')` rows; return the bottom y."""
    ax.text(x0, y_top, header, fontsize=FONT_SIZE_LABEL, fontweight="bold",
            va="top", ha="left", color=INK)
    y = y_top - HEADER_H
    if note:
        ax.text(x0, y + 0.6, note, fontsize=FONT_SIZE_MIN, va="top", ha="left",
                color=INK_LIGHT)
        y -= 3.4
    for label, hex_value in entries:
        ax.add_patch(Rectangle((x0, y - SWATCH_H), SWATCH_W, SWATCH_H,
                               facecolor=hex_value, edgecolor="#DDDDDD",
                               linewidth=0.3, zorder=2))
        ax.text(x0 + SWATCH_W + 1.8, y - SWATCH_H / 2, label,
                fontsize=FONT_SIZE_TICK, va="center", ha="left", color=INK)
        L, C, _ = oklch(hex_value)
        ax.text(x0 + COL_W - 2.0, y - SWATCH_H / 2,
                f"{hex_value}  L{L:.2f} C{C:.2f}",
                fontsize=FONT_SIZE_MIN, va="center", ha="right",
                color=INK_LIGHT, family="monospace")
        y -= ROW_H
    return y


def _ramp_bar(ax, x0, y_top, width, header, cmap, n_stops=9, note=None):
    """Draw a continuous ramp with its sampled stops printed beneath."""
    ax.text(x0, y_top, header, fontsize=FONT_SIZE_LABEL, fontweight="bold",
            va="top", ha="left", color=INK)
    y = y_top - HEADER_H
    if note:
        ax.text(x0, y + 0.8, note, fontsize=FONT_SIZE_MIN, va="top", ha="left",
                color=INK_LIGHT)
        y -= 3.4
    bar_h = 5.0
    grad = np.linspace(0, 1, 256).reshape(1, -1)
    ax.imshow(grad, aspect="auto", cmap=cmap, origin="lower",
              extent=(x0, x0 + width, y - bar_h, y), zorder=2)
    ax.add_patch(Rectangle((x0, y - bar_h), width, bar_h, fill=False,
                           edgecolor="#DDDDDD", linewidth=0.3, zorder=3))
    y -= bar_h + 1.6
    stops = [matplotlib.colors.to_hex(cmap(v)).upper()
             for v in np.linspace(0, 1, n_stops)]
    step = width / n_stops
    for i, hex_value in enumerate(stops):
        ax.text(x0 + step * (i + 0.5), y,
                f"{hex_value}  L{oklch(hex_value)[0]:.2f}", fontsize=4.4,
                va="top", ha="right", color=INK_LIGHT, rotation=90,
                rotation_mode="anchor", family="monospace")
    return y - 16.0


# ---------------------------------------------------------------------------
# Sheet 1: every palette
# ---------------------------------------------------------------------------

def render_swatch_sheet(out_stem: Path) -> list[Path]:
    height_mm = 152.0
    fig = plt.figure(figsize=(mm(SHEET_WIDTH_MM), mm(height_mm)))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, SHEET_WIDTH_MM)
    ax.set_ylim(0, height_mm)
    ax.axis("off")

    top = height_mm - 5.0
    ax.text(4.0, top, "Manuscript colour system", fontsize=FONT_SIZE_PANEL,
            fontweight="bold", va="top", ha="left", color=INK)
    ax.text(4.0, top - 4.4,
            "src/core/style.py -- validated with dataviz/scripts/validate_palette.js "
            "(light mode). L and C are OKLCH.",
            fontsize=FONT_SIZE_MIN, va="top", ha="left", color=INK_LIGHT)

    block_top = top - 10.5
    x1, x2, x3 = 4.0, 4.0 + 59.0, 4.0 + 118.0

    y_a = _swatch_rows(
        ax, x1, block_top, "Interoceptive domains (DOMAIN_ORDER)",
        [(DOMAIN_LABELS[k], DOMAIN_COLORS[k]) for k in DOMAIN_ORDER],
        note="display order, top to bottom",
    )
    y_b = _swatch_rows(
        ax, x2, block_top, "Drug classes (DRUG_CLASS_ORDER_ALL)",
        [(k, DRUG_CLASS_COLORS[k]) for k in DRUG_CLASS_ORDER_ALL],
        note='current order; "Other" is the exempt grey',
    )
    y_c = _swatch_rows(
        ax, x3, block_top, "Drug classes (arousal order)",
        [(k, DRUG_CLASS_COLORS[k]) for k in
         list(DRUG_CLASS_ORDER_AROUSAL) + ["Other"]],
        note="same hexes, alternative display order",
    )

    block2_top = min(y_a, y_b, y_c) - 3.0
    y_d = _swatch_rows(
        ax, x1, block2_top, "Difficult vs positive (DIFF_COLORS)",
        [(k, DIFF_COLORS[k]) for k in ("Difficult", "Positive")],
        note="two far-apart hues, no red/green",
    )
    y_e = _swatch_rows(
        ax, x2, block2_top, "Social setting (SOCIAL_COLORS)",
        [(k, SOCIAL_COLORS[k]) for k in ("Alone", "Small Group", "Large/Public")],
        note="ordinal: one hue, light to dark",
    )
    y_f = _ramp_bar(ax, x3, block2_top, COL_W - 2.0,
                    "SEQUENTIAL_CMAP", SEQUENTIAL_CMAP,
                    note="rates, proportions, confusion matrix")

    block3_top = min(y_d, y_e, y_f) - 2.0
    _ramp_bar(ax, x1, block3_top, SHEET_WIDTH_MM - 12.0,
              "DIVERGING_CMAP", DIVERGING_CMAP, n_stops=11,
              note="signed quantities: deviations from the corpus mean, Cohen's d")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in ("png", "pdf"):
        path = out_stem.with_suffix(f".{fmt}")
        fig.savefig(path, format=fmt, dpi=300, facecolor="white")
        written.append(path)
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------
# Sheet 2: colour-vision-deficiency simulation
# ---------------------------------------------------------------------------

SIM_ROWS = [("Normal vision", None), ("Deuteranopia", "deutan"),
            ("Protanopia", "protan"), ("Tritanopia", "tritan")]


def _sim_block(ax, x0, y_top, width, header, keys, labels, colours):
    ax.text(x0, y_top, header, fontsize=FONT_SIZE_LABEL, fontweight="bold",
            va="top", ha="left", color=INK)
    n = len(keys)
    cell_w = width / n
    y = y_top - 12.5
    for key, lab in zip(keys, labels):
        i = keys.index(key)
        ax.text(x0 + cell_w * (i + 0.5), y + 1.2, lab, fontsize=FONT_SIZE_MIN,
                va="bottom", ha="left", color=INK, rotation=35,
                rotation_mode="anchor")
    row_h = 6.4
    for name, kind in SIM_ROWS:
        for i, key in enumerate(keys):
            base = colours[key]
            fc = base if kind is None else simulate_cvd(base, kind)
            ax.add_patch(Rectangle((x0 + cell_w * i, y - row_h + 0.6),
                                   cell_w - 0.7, row_h - 1.2, facecolor=fc,
                                   edgecolor="#DDDDDD", linewidth=0.3, zorder=2))
        ax.text(x0 - 1.5, y - row_h / 2, name, fontsize=FONT_SIZE_TICK,
                va="center", ha="right", color=INK)
        y -= row_h
    return y


def render_cvd_sheet(out_path: Path) -> Path:
    height_mm = 152.0
    fig = plt.figure(figsize=(mm(SHEET_WIDTH_MM), mm(height_mm)))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, SHEET_WIDTH_MM)
    ax.set_ylim(0, height_mm)
    ax.axis("off")

    top = height_mm - 5.0
    ax.text(4.0, top, "Colour-vision simulation", fontsize=FONT_SIZE_PANEL,
            fontweight="bold", va="top", ha="left", color=INK)
    ax.text(4.0, top - 4.4,
            "Machado, Oliveira & Fernandes (2009) transforms at severity 1.0; "
            "swatches in display order, left to right.",
            fontsize=FONT_SIZE_MIN, va="top", ha="left", color=INK_LIGHT)

    x0, width = 26.0, SHEET_WIDTH_MM - 32.0
    y = _sim_block(ax, x0, top - 12.0, width,
                   "Interoceptive domains (DOMAIN_ORDER)",
                   list(DOMAIN_ORDER),
                   [DOMAIN_LABELS_SHORT[k] for k in DOMAIN_ORDER],
                   DOMAIN_COLORS)
    y = _sim_block(ax, x0, y - 6.0, width,
                   "Drug classes (DRUG_CLASS_ORDER_ALL)",
                   list(DRUG_CLASS_ORDER_ALL),
                   list(DRUG_CLASS_ORDER_ALL),
                   DRUG_CLASS_COLORS)
    _sim_block(ax, x0, y - 6.0, width,
               "Drug classes (arousal order)",
               list(DRUG_CLASS_ORDER_AROUSAL) + ["Other"],
               list(DRUG_CLASS_ORDER_AROUSAL) + ["Other"],
               DRUG_CLASS_COLORS)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, format="png", dpi=300, facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    style.apply_manuscript_style()
    written = render_swatch_sheet(OUT_DIR / "palette_swatches")
    written.append(render_cvd_sheet(OUT_DIR / "palette_cvd_simulation.png"))
    for path in written:
        print(f"wrote {path.relative_to(_ROOT)}")


if __name__ == "__main__":
    main()
