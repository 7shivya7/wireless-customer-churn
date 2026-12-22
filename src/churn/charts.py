"""Figures for the README. The app draws its own interactive ones."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator

INK, SOFT, PAPER, TEAL, CORAL, SAND = (
    "#12302f", "#5d7472", "#f6f3ec", "#0f766e", "#e4572e", "#c9d3cb",
)  # fmt: skip

STYLE = {
    "font.family": ["Inter", "DejaVu Sans"],
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": SOFT,
    "xtick.color": SOFT,
    "ytick.color": SOFT,
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "axes.edgecolor": SAND,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "savefig.dpi": 180,
}


def anniversary(holdout: pd.DataFrame, path: Path) -> None:
    """Churn rate for each month of tenure, with the one year cliff marked."""
    by_month = holdout[holdout["months"] <= 30].groupby("months")["churn"].mean() * 100
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 4.6))
        ax.axvspan(10.5, 12.5, color=CORAL, alpha=0.13, lw=0)
        ax.vlines(by_month.index, 0, by_month, color=SAND, lw=3)
        peak = by_month.idxmax()
        dots = [CORAL if m in (11, 12) else TEAL for m in by_month.index]
        ax.scatter(by_month.index, by_month, s=70, color=dots, zorder=3)
        ax.annotate(
            f"Month {peak}: {by_month[peak]:.1f}%",
            (peak, by_month[peak]), xytext=(16, -3), textcoords="offset points", weight="bold",
        )  # fmt: skip
        average = holdout["churn"].mean() * 100
        ax.axhline(average, color=INK, lw=1, ls=(0, (4, 3)))
        ax.text(30.6, average + 0.08, f"average {average:.1f}%", ha="right", color=SOFT)
        ax.set(xlabel="Months as a customer", ylim=(0, None), xlim=(5, 31))
        ax.yaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_major_formatter("{x:.0f}%")
        fig.suptitle(
            "Customers leave at the one year mark", x=0.045, ha="left", size=17, weight="bold"
        )
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def predicted_vs_actual(groups: pd.DataFrame, path: Path) -> None:
    """Dumbbell chart: how close predicted churn is to the real rate in each risk group."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 4.6))
        y = groups.index
        ax.hlines(y, groups["predicted"] * 100, groups["actual"] * 100, color=SAND, lw=5)
        ax.scatter(groups["predicted"] * 100, y, s=85, color=TEAL, label="Predicted", zorder=3)
        ax.scatter(groups["actual"] * 100, y, s=85, color=CORAL, label="Actual", zorder=3)
        ax.set_yticks(y, ["Riskiest 10%", *[f"Group {g}" for g in y[1:-1]], "Safest 10%"])
        ax.invert_yaxis()
        ax.set(xlabel="Share who left", xlim=(0, None))
        ax.xaxis.set_major_formatter("{x:.0f}%")
        ax.legend(frameon=False, loc="lower right")
        fig.suptitle("The scores match what happened", x=0.02, ha="left", size=17, weight="bold")
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
