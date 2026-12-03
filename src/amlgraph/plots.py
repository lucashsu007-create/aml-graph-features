"""Figures. Colors: validated two-slot categorical palette (blue = baseline, orange = graph)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

ARM_COLOR = {"baseline": "#2a78d6", "graph": "#eb6834"}
ARM_LABEL = {"baseline": "Transaction features", "graph": "Transaction + graph features"}
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def pr_curves(y, scores: dict, budget_points: dict, aps: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.6), facecolor=SURFACE)
    _style(ax)
    for arm, s in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=ARM_COLOR[arm], linewidth=2, label=f"{ARM_LABEL[arm]} (PR-AUC {aps[arm]:.3f})")
        br, bp = budget_points[arm]
        ax.scatter([br], [bp], s=64, color=ARM_COLOR[arm], edgecolor=SURFACE, linewidth=2, zorder=5)
    ax.axhline(float(np.mean(y)), color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.99, float(np.mean(y)) + 0.012, f"base rate {np.mean(y):.2%}", color=MUTED, fontsize=8,
            ha="right", va="bottom", transform=ax.get_yaxis_transform())
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall", color=INK2)
    ax.set_ylabel("Precision", color=INK2)
    ax.set_title("Precision–recall on the test days (9–10)\ndots = operating point at the top-0.5% alert budget",
                 color=INK, fontsize=11, loc="left")
    leg = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def recall_bars(boot_txn: dict, boot_clu: dict, budget: float, path) -> None:
    """Left: recall at budget per arm with 95% CI. Right: difference (graph - baseline)
    with 95% CI under both bootstrap units."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.8), facecolor=SURFACE,
                                   gridspec_kw={"width_ratios": [1.2, 1]})
    for ax in (ax1, ax2):
        _style(ax)
    rec = boot_txn["rec"]
    arms = ["baseline", "graph"]
    vals = [rec["a"], rec["b"]]
    cis = [rec["a_ci"], rec["b_ci"]]
    x = np.arange(2)
    ax1.bar(x, vals, width=0.5, color=[ARM_COLOR[a] for a in arms], edgecolor=SURFACE, linewidth=2)
    ax1.errorbar(x, vals, yerr=np.clip(np.array([[v - lo, hi - v] for v, (lo, hi) in zip(vals, cis)]).T, 0, None),
                 fmt="none", ecolor=INK, elinewidth=1.2, capsize=4)
    for xi, v in zip(x, vals):
        ax1.text(xi, v / 2, f"{v:.1%}", ha="center", va="center", color="#ffffff", fontsize=10, fontweight="bold")
    ax1.set_xticks(x, [ARM_LABEL[a].replace(" + ", "\n+ ") for a in arms], color=INK2, fontsize=9)
    ax1.set_ylim(0, 1)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax1.set_title(f"Recall at top {budget:.1%} of test transactions\n(95% CI, transaction bootstrap)",
                  color=INK, fontsize=10, loc="left")

    rows = [("transactions", boot_txn["rec"]), ("sender accounts", boot_clu["rec"])]
    for i, (name, r) in enumerate(rows):
        lo, hi = r["diff_ci"]
        ax2.plot([lo, hi], [i, i], color=INK2, linewidth=2)
        ax2.scatter([r["diff"]], [i], s=64, color=ARM_COLOR["graph"], edgecolor=SURFACE, linewidth=2, zorder=5)
        ax2.text(hi, i + 0.18, f"{r['diff']:+.1%} [{lo:+.1%}, {hi:+.1%}]", color=INK, fontsize=8, ha="right")
    ax2.axvline(0, color=MUTED, linewidth=1)
    ax2.set_yticks([0, 1], [f"resample\n{n}" for n, _ in rows], color=INK2, fontsize=9)
    ax2.set_ylim(-0.6, 1.6)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax2.set_title("Difference in recall\n(graph − baseline, paired, 95% CI)", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
