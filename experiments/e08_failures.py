"""E08: challenging cases that expose how and why the method fails.

1. No line search, fixed step η: nothing enforces decrease or sᵀy > 0.
2. Armijo line search with the curvature safeguard switched off: pairs with sᵀy ≤ 0 enter the memory,
   H stops being positive definite, and p = −Hg can point uphill.
   On the heat network sᵀy ≤ 0 never happens, so the safeguard is also tested on a non-convex
   double-well f(z) = Σ z⁴/4 − z²/2 started in its concave region, with and without restarts.
3. Unscaled inputs (x in m, t in s): the Hessian becomes badly conditioned.
4. Mini-batch gradients: y_k mixes curvature with sampling noise.

Run:  uv run python experiments/e08_failures.py
      uv run python experiments/e08_failures.py double_well   (only the double-well safeguard test)
      uv run python experiments/e08_failures.py plot          (redraw the figure from saved CSVs)
"""

import sys

import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import (FIGURES, RESULTS, gd_best_step, heat_problem, iqr_summary, run_parallel, status_counts,
                    train_and_measure)
from lbfgs_heat import setup_torch
from lbfgs_heat.curvature import hessian_spectrum_summary
from lbfgs_heat.gd import GDConfig, gradient_descent
from lbfgs_heat.lbfgs import LBFGSConfig, lbfgs
from lbfgs_heat.metrics import errors
from lbfgs_heat.model import MiniBatchObjective

SEEDS = range(5)
BUDGET = 20_000
# 64 random points out of 1000 for each evaluation.
BATCH = 64


def minibatch_run(method: str, seed: int) -> dict:
    """Train on random batches, then judge the result with the FULL loss and the test error."""
    p = heat_problem(seed)
    obj = MiniBatchObjective(p.obj.model, p.train.inputs, p.train.targets, BATCH, seed=seed)
    # L-BFGS subtracts two gradients to get y. Here they come from two different batches, so y contains
    # sampling noise, and the line search compares losses that are not about the same points.
    if method == "minibatch L-BFGS":
        result = lbfgs(obj, p.theta0, LBFGSConfig(max_evals=BUDGET))
    else:
        result = gradient_descent(obj, p.theta0, GDConfig(step=gd_best_step(), max_evals=BUDGET))
    return {"method": method, "seed": seed, "status": result.status, "n_evals": result.n_evals,
            # one evaluation on 64 points costs 64/1000 of a full one
            "full_batch_equivalents": result.n_evals * BATCH / len(p.train),
            "full_loss": p.obj(result.x)[0], **errors(p.obj, result.x, p.test, p.scaler),
            "history": result.frame()[["n_evals", "loss"]].to_dict("records") if seed == 0 else None}


def double_well(z: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Σ z⁴/4 − z²/2: concave for |z| < 1/√3, minima at z = ±1 with f* = −n/4."""
    return (z**4 / 4 - z**2 / 2).sum().item(), z**3 - z


def double_well_section() -> None:
    """Show on a non-convex function what happens to L-BFGS when its two protections are removed."""
    # The same algorithm with: both protections, only the restarts, no protection at all.
    variants = {
        "safeguard on": {"curvature_guard": True, "restarts": True},
        "safeguard off, restarts on": {"curvature_guard": False, "restarts": True},
        "safeguard off, restarts off": {"curvature_guard": False, "restarts": False},
    }
    rows, histories = [], []
    for name, cfg in variants.items():
        for seed in SEEDS:
            # Small values: the start is in the region where the function curves downwards.
            z0 = 0.3 * torch.randn(337, generator=torch.Generator().manual_seed(seed))
            # Armijo, because the Wolfe conditions would already guarantee sᵀy > 0 and hide the problem.
            result = lbfgs(double_well, z0, LBFGSConfig(line_search="armijo", max_evals=5_000, **cfg))
            steps = result.frame().iloc[1:]
            # Keep one full curve per variant for the figure.
            if seed == 0:
                histories.append(result.frame()[["n_evals", "loss"]].assign(variant=name))
            rows.append({"variant": name, "seed": seed, "status": result.status, "n_evals": result.n_evals,
                         "f_final": result.f, "f_star": -337 / 4, "grad_norm": result.grad_norm,
                         # number of harmful pairs that entered the memory
                         "nonpositive_sy_stored": int(((steps["sy"] <= 0) & steps["stored"]).sum()) if len(steps) else 0,
                         "restarts": int(steps["restarted"].sum()) if len(steps) else 0})
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "e08_double_well.csv", index=False)
    pd.concat(histories).to_csv(RESULTS / "e08_double_well_history.csv", index=False)
    summary = iqr_summary(table, "variant", ["f_final", "grad_norm", "n_evals", "nonpositive_sy_stored", "restarts"])
    summary["statuses"] = summary["variant"].map(status_counts(table, "variant"))
    summary.to_csv(RESULTS / "e08_double_well_summary.csv", index=False)
    print(summary[["variant", "f_final_median", "grad_norm_median", "n_evals_median", "nonpositive_sy_stored_median",
                   "restarts_median", "statuses"]].to_string(index=False))


def main():
    """Run the four failure cases one after the other, save the tables, then draw the figure."""
    setup_torch()
    double_well_section()
    alpha = gd_best_step()

    # 1 + 2: line search and safeguard switched off.
    # Only the settings listed here differ from the normal L-BFGS.
    variants = {
        "Wolfe (default)": {},
        "fixed η=1, no line search": {"line_search": "none", "initial_step": 1.0},
        "fixed η=4, no line search": {"line_search": "none", "initial_step": 4.0},
        "Armijo, safeguard on": {"line_search": "armijo"},
        "Armijo, safeguard off": {"line_search": "armijo", "curvature_guard": False},
    }
    jobs = [{"method": "lbfgs", "seed": s, "config": cfg | {"max_evals": BUDGET}, "keep_history": s == 0}
            for cfg in variants.values() for s in SEEDS]
    safeguards = run_parallel(train_and_measure, jobs)
    # run_parallel keeps the order of the jobs, so the names can be attached afterwards.
    safeguards["variant"] = [name for name in variants for _ in SEEDS]
    seed0_histories(safeguards, "variant").to_csv(RESULTS / "e08_safeguards_history.csv", index=False)
    summary = iqr_summary(safeguards, "variant", ["loss", "rmse_c", "n_evals", "nonpositive_sy", "skipped_updates", "restarts"])
    summary["statuses"] = summary["variant"].map(status_counts(safeguards, "variant"))
    summary.to_csv(RESULTS / "e08_safeguards_summary.csv", index=False)
    print(summary.to_string(index=False))

    # 3: unscaled inputs. GD needs its own step sweep because the curvature is completely different.
    spectra = pd.DataFrame([
        {"inputs": name, **hessian_spectrum_summary(p.obj, p.theta0)}
        for name, p in {"scaled": heat_problem(0), "unscaled": heat_problem(0, scale_inputs=False)}.items()
    ])
    spectra.to_csv(RESULTS / "e08_unscaled_spectrum.csv", index=False)
    print(spectra.to_string(index=False))
    # L-BFGS with and without scaling, with exactly the same settings.
    unscaled_jobs = [{"method": "lbfgs", "seed": s, "config": {"max_evals": BUDGET}, "problem": {"scale_inputs": scale}}
                     for scale in (True, False) for s in SEEDS]
    # GD without scaling, with four different steps: the best one is the fair comparison.
    unscaled_jobs += [{"method": "gd", "seed": s, "config": {"step": step, "max_evals": BUDGET}, "problem": {"scale_inputs": False}, "log_every": 10}
                      for step in (1e-5, 1e-4, 1e-3, 1e-2) for s in SEEDS]
    # GD with scaling and its usual step, as a reference.
    unscaled_jobs += [{"method": "gd", "seed": s, "config": {"step": alpha, "max_evals": BUDGET}, "log_every": 10} for s in SEEDS]
    unscaled = run_parallel(train_and_measure, unscaled_jobs)
    unscaled["step"] = unscaled["step"].fillna(0.0)  # L-BFGS rows have no fixed step
    unscaled["scale_inputs"] = unscaled["scale_inputs"].fillna(True).astype(bool)
    unscaled_summary = iqr_summary(unscaled, ["method", "scale_inputs", "step"], ["loss", "rmse_c", "n_evals"])
    unscaled_summary.to_csv(RESULTS / "e08_unscaled_summary.csv", index=False)
    print(unscaled_summary[["method", "scale_inputs", "step", "loss_median", "rmse_c_median", "n_evals_median"]].to_string(index=False))

    # 4: mini-batches.
    minibatch = run_parallel(minibatch_run, [{"method": m, "seed": s} for m in ("minibatch L-BFGS", "minibatch SGD") for s in SEEDS])
    minibatch.drop(columns="history").to_csv(RESULTS / "e08_minibatch.csv", index=False)
    seed0_histories(minibatch, "method").to_csv(RESULTS / "e08_minibatch_history.csv", index=False)
    mb_summary = iqr_summary(minibatch, "method", ["full_loss", "rmse_c", "n_evals", "full_batch_equivalents"])
    mb_summary["statuses"] = mb_summary["method"].map(status_counts(minibatch, "method"))
    mb_summary.to_csv(RESULTS / "e08_minibatch_summary.csv", index=False)
    print(mb_summary.to_string(index=False))

    plot()


def seed0_histories(table: pd.DataFrame, label: str) -> pd.DataFrame:
    """Per-iteration n_evals and loss of every seed-0 run, stacked, with a column naming the run."""
    # assign adds a column with the name of the run, so that all the curves fit in one CSV file.
    rows = table[table["seed"] == 0]
    return pd.concat(pd.DataFrame(r["history"])[["n_evals", "loss"]].assign(**{label: r[label]}) for _, r in rows.iterrows())


def plot() -> None:
    """Drawn from the saved CSVs, so the figure can be restyled without retraining."""
    safeguards = pd.read_csv(RESULTS / "e08_safeguards_history.csv")
    well = pd.read_csv(RESULTS / "e08_double_well_history.csv")
    minibatch = pd.read_csv(RESULTS / "e08_minibatch_history.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for name, history in safeguards.groupby("variant", sort=False):
        style = "--" if "off" in name else "-"  # "safeguard off" lies exactly on "safeguard on" here
        axes[0].semilogy(history["n_evals"], history["loss"].clip(upper=1e3), style, label=name)
    axes[0].set(xlabel="gradient evaluations", ylabel="training loss (seed 0, clipped at 1e3)", title="Heat network")
    axes[0].legend(fontsize=7)

    # Lowest possible value: 337 coordinates, each with a minimum of -1/4.
    f_star = -337 / 4
    styles = {"safeguard on": "o-", "safeguard off, restarts on": "s--", "safeguard off, restarts off": "x-"}
    for name, history in well.groupby("variant", sort=False):
        axes[1].semilogy(history["n_evals"], history["loss"] - f_star + 1e-16, styles.get(name, "o-"), ms=4, label=name)
        if "restarts off" in name:
            last = history.iloc[-1]
            axes[1].annotate("line search fails:\nuphill direction", (last["n_evals"], last["loss"] - f_star),
                             xytext=(40, -60), textcoords="offset points", fontsize=8, arrowprops={"arrowstyle": "->"})
    axes[1].set(xlabel="gradient evaluations", ylabel="f − f*  (seed 0)", title="Double well: curvature safeguard")
    axes[1].legend(fontsize=7)

    for name, history in minibatch.groupby("method", sort=False):
        # An epoch is one pass over the 1000 points.
        epochs = history["n_evals"] * BATCH / 1000
        axes[2].loglog(epochs, history["loss"], label=name, alpha=0.8)
        if "L-BFGS" in name:
            axes[2].plot(epochs.iloc[-1], history["loss"].iloc[-1], "kx", ms=8)
            axes[2].annotate("line search fails", (epochs.iloc[-1], history["loss"].iloc[-1]),
                             xytext=(5, -25), textcoords="offset points", fontsize=8)
    axes[2].set(xlabel="full-batch equivalents (epochs)", ylabel="mini-batch loss (seed 0)", title="Mini-batch gradients")
    axes[2].legend(fontsize=8)

    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "e08_failures.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    if sys.argv[1:] == ["double_well"]:
        setup_torch()
        double_well_section()
    elif sys.argv[1:] == ["plot"]:
        plot()
    else:
        main()
