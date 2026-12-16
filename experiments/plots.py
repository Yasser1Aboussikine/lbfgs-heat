"""Plot helpers shared by several experiments."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIGURES


def boxplot_by(ax, table: pd.DataFrame, param: str, column: str, log: bool = True) -> None:
    """One box per value of `param` (over seeds). Runs that never reached a target (inf) are left out and counted."""
    values = sorted(table[param].unique())
    data, labels = [], []
    for v in values:
        col = table.loc[table[param] == v, column].to_numpy(dtype=float)
        finite = col[np.isfinite(col)]
        data.append(finite if len(finite) else [np.nan])
        missed = len(col) - len(finite)
        labels.append(f"{v:g}" + (f"\n({missed} missed)" if missed else ""))
    ax.boxplot(data, tick_labels=labels)
    if log:
        ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)


def parameter_sweep_figure(table: pd.DataFrame, param: str, label: str, name: str) -> None:
    """Three panels: cost to reach loss 1e-5, final test RMSE, and the loss curves of seed 0."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    boxplot_by(axes[0], table, param, "evals_to_loss_1e-05")
    axes[0].set(xlabel=label, ylabel="gradient evaluations to loss ≤ 1e-5")
    boxplot_by(axes[1], table, param, "rmse_c")
    axes[1].set(xlabel=label, ylabel="final test RMSE (°C)")

    for _, row in table[table["seed"] == 0].sort_values(param).iterrows():
        history = pd.DataFrame(row["history"])
        axes[2].semilogy(history["n_evals"], history["loss"], label=f"{label} = {row[param]:g}")
    axes[2].set(xlabel="gradient evaluations", ylabel="training loss (seed 0)")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)
