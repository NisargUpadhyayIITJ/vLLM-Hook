"""Look shared by all figures: the validated colour set, thin marks, hairline grid, text in ink colours only."""
import os
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW, PINK, GREEN, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#b4b4b4"
GOOD, BAD = BLUE, ORANGE  # answers where the model held, and where it gave in
# Second-stage decision models: file name, label, color
DECIDERS = [("gliguard", "GLiGuard", GREEN), ("opir", "Opir", VIOLET), ("deberta", "DeBERTa", BLUE), ("laya", "Laya", ORANGE)]
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#1b64be", "#84b9f3", "#efefef", "#f4a37c", "#c2410c"])
NAMES = {"qwen2.5-1.5b-it": "Qwen2.5 1.5B", "gemma-3-4b-it": "Gemma 3 4B", "llama-3.1-8b-it": "Llama 3.1 8B",
         "mistral-7b-it-v0.3": "Mistral 7B", "domyn-edge-sft": "Domyn Edge"}
SPLITS = {"val": "Validation", "test_id": "Same sources", "test_ood_family": "New attack families",
          "test_ood_time": "Later attacks", "test_hard": "Hard cases"}
plt.rcParams.update({
    "font.family": ["Noto Sans", "Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 2, "lines.solid_capstyle": "round",
    "figure.dpi": 110, "savefig.dpi": 200, "pdf.fonttype": 42})


def finish(fig, path, title, sub="", legend=None):
    """Title, how to read it, an optional legend row above the plots (taken from the given axes), then PNG and PDF."""
    w, h = fig.get_size_inches()
    sub = textwrap.fill(sub, int(w * 15.5)) if sub else ""
    top = 0.42 + 0.17 * (sub.count("\n") + 1 if sub else 0)
    if legend is not None:
        hd, lb = legend.get_legend_handles_labels()
        fig.legend(hd, lb, loc="upper left", ncol=len(lb), bbox_to_anchor=(0.005, 1 - (top + 0.02) / h), fontsize=9, handlelength=1.6, columnspacing=1.6)
        top += 0.32
    fig.tight_layout(rect=(0, 0, 1, 1 - (top + 0.08) / h))
    fig.text(0.012, 1 - 0.10 / h, title, fontsize=13, fontweight="bold", va="top")
    if sub:
        fig.text(0.012, 1 - 0.39 / h, sub, fontsize=9, color=INK2, va="top", linespacing=1.35)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path + ".png")
    fig.savefig(path + ".pdf")
    plt.close(fig)
    print("saved", os.path.relpath(path), flush=True)
