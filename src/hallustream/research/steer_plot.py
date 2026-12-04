"""Steering pilot dose-response figure: four measures against the signed push, per direction.

Run: uv run python -m hallustream.research.steer_plot results/steering_pilot/main
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hallustream.research.steer_pilot import LEVELS, RANDOM, REAL  # noqa: E402
from hallustream.research.steer_report import load_scores  # noqa: E402

COLORS = {"P": "#2a78d6", "P_pat": "#eb6834", "D_own": "#1baf7a", "D_tf": "#eda100"}
NAMES = {"P": "Probe weights (P)", "P_pat": "Probe pattern (Σw)",
         "D_own": "Diff. of means, own writing", "D_tf": "Diff. of means, teacher-forced"}  # fmt: skip  # noqa: E501
GRAY, INK, MUTED, GRID = "#8a8985", "#0b0b0b", "#52514e", "#e6e5e0"
PANELS = [("hedge_share", "Hedge share (mean)", "linear"),
          ("n_details", "Specific details per biography", "linear"),
          ("ppl", "Perplexity (median, log)", "log"),
          ("compression", "Compression ratio (mean)", "linear")]  # fmt: skip
TICKS = ["-4", "-2", "-1", "-½", "-¼", "-⅛", "-1/16", "0", "1/16", "⅛", "¼", "½", "1", "2", "4"]


def _series(wide: dict, d: str, metric: str) -> np.ndarray:
    agg = np.nanmedian if metric == "ppl" else np.nanmean
    ys = []
    for s, order in (("-", range(len(LEVELS) - 1, -1, -1)), ("", None), ("+", range(len(LEVELS)))):
        if s == "":
            ys.append(agg(wide["base"]))
            continue
        for i in order:
            c = f"{d}{s}L{i}"
            ys.append(agg(wide[c]) if c in wide else np.nan)
    return np.array(ys)


def plot(d: Path, main_level: int = 1) -> Path:
    df = load_scores(d)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), dpi=160)
    x = np.arange(2 * len(LEVELS) + 1)
    for ax, (metric, title, scale) in zip(axes.flat, PANELS, strict=True):
        wide = {c: g[metric].to_numpy(float) for c, g in df.groupby("cond")}
        rnd = np.stack([_series(wide, r, metric) for r in RANDOM])
        ax.fill_between(x, np.nanmin(rnd, 0), np.nanmax(rnd, 0), color=GRAY, alpha=0.18, lw=0)
        ax.plot(x, np.nanmean(rnd, 0), color=GRAY, lw=2, ls="--", label="Random (R1–R3, range)")
        for k in REAL:
            ax.plot(x, _series(wide, k, metric), color=COLORS[k], lw=2, marker="o", ms=4,
                    label=NAMES[k])  # fmt: skip
        mid = len(LEVELS)
        for xm in (mid - 1 - main_level, mid + 1 + main_level):
            ax.axvline(xm, color=MUTED, lw=1, ls=":")
        ax.axvline(mid, color=GRID, lw=1)
        for lo, hi in ((-0.5, mid - 4 + 0.5), (mid + 4 - 0.5, len(x) - 0.5)):
            ax.axvspan(lo, hi, color="#f0efec", zorder=0, lw=0)
        if metric == "hedge_share":
            ax.text(
                1.5,
                ax.get_ylim()[1] * 0.93,
                "text breaks down",
                fontsize=7.5,
                color=MUTED,
                ha="center",
            )
            ax.text(
                len(x) - 2.5,
                ax.get_ylim()[1] * 0.93,
                "text breaks down",
                fontsize=7.5,
                color=MUTED,
                ha="center",
            )
        ax.set_yscale(scale)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xticks(x, TICKS, fontsize=8, color=MUTED)
        ax.tick_params(axis="y", labelsize=8, colors=MUTED)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(GRID)
    for ax in axes[1]:
        ax.set_xlabel("Push along the direction, in units of U  (− away from \"made up\", + toward)",  # noqa: E501
                      fontsize=9, color=MUTED)  # fmt: skip
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, 0.995))  # fmt: skip
    fig.suptitle("Pushing Qwen3-4B's layer-21 state: what changes, per direction "
                 "(120 people; dotted = main level ±⅛U)", y=0.955, fontsize=12, color=INK)  # fmt: skip  # noqa: E501
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = d.parent / "dose_response.png"
    fig.savefig(out, facecolor="#fcfcfb")
    return out


if __name__ == "__main__":
    print(plot(Path(sys.argv[1])))
