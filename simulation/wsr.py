"""Exchangeable-data comparison: three SCoRE variants and two binarized baselines.

Run from any directory; see simulation/README.md for examples and definitions.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from SCoRE import CS, SCoRE_WSR
from common.selection import boosted_selection
from simulation.cli import parse_comparison_args, run_comparison
from simulation.data import SETTINGS, cost_metadata, make_data, with_cost_design


METHODS = ("score_dtm", "score_hete", "score_homo", "binarized_half", "binarized_quarter")
# Binarization threshold u is alpha divided by this number.
BASELINES = {"binarized_half": 2, "binarized_quarter": 4}
CONFIG_COLUMNS = [
    "setting", "source_setting", "case", "dgp", "sigma", "dim", "tau", "clip",
    "ntrain", "ncalib", "ntest", "trees", "target", "cost_mode", "cost_design", "cost_features", "score",
]


def compare_methods(Lc, Sc, St, alpha, seed, setting, cc=None, ct=None):
    """Return selections without access to test losses, using common loss scores."""
    with_cost = cc is not None or ct is not None
    cc = np.ones(len(Lc)) if cc is None else np.asarray(cc)
    ct = np.ones(len(St)) if ct is None else np.asarray(ct)
    selected, evalues = SCoRE_WSR((Lc, Sc, cc), (None, St, ct), alpha, alpha,
                                 Lbar_t=ct, return_evals=True)
    selections = {"score_dtm": selected}
    # Use a level-derived seed so changing the alpha grid/order does not change
    # existing results. Independent method streams do not depend on call order.
    level_key = list(np.float64(alpha).tobytes())
    for method_id, method in enumerate(("score_hete", "score_homo"), start=1):
        rng = np.random.default_rng(np.random.SeedSequence([seed, setting, method_id, *level_key]))
        uniform = rng.uniform(size=len(St) if method == "score_hete" else None)
        selections[method] = boosted_selection(evalues, uniform, alpha, costs=ct)
    for method in BASELINES:
        u, beta = binarization_level(method, alpha)
        if with_cost:
            # L/c <= u + (1-u) * 1{L/c > u}. Control the cost-normalized
            # binary loss at beta; this controls the original WSR at alpha.
            binary_loss = cc * (Lc / cc > u)
            selections[method] = SCoRE_WSR((binary_loss, Sc, cc), (None, St, ct),
                                            beta, beta, finite_t=ct)
        else:
            selections[method] = CS(((Lc > u).astype(int), Sc), (None, St), alpha=beta)
    return selections


def binarization_level(method, alpha):
    """Loss threshold (NaN for SCoRE) and the level at which the method tests."""
    if method not in BASELINES:
        return np.nan, alpha
    u = alpha / BASELINES[method]
    return u, (alpha - u) / (1 - u)


def run_replication(setting, seed, alphas, **data_options):
    source_setting, cost_mode = SETTINGS[setting]
    Lc, Sc, Lt, St, cc, ct = make_data(source_setting, seed, cost_mode=cost_mode, **data_options)
    costs = {} if cost_mode == "unit" else dict(cc=cc, ct=ct)
    rows = []
    for alpha in alphas:
        for method, selected in compare_methods(Lc, Sc, St, alpha, seed, setting, **costs).items():
            n_selected = len(selected)
            wsr = float(np.sum(Lt[selected]) / np.sum(ct[selected])) if n_selected else 0.0
            u, level = binarization_level(method, alpha)
            rows.append(dict(seed=seed, alpha=alpha, method=method,
                             gamma=level if method.startswith("score_") or cost_mode != "unit" else np.nan,
                             u=u, testing_level=level,
                             wsr=wsr, n_selected=n_selected,
                             fraction_selected=n_selected / len(Lt),
                             nonempty=int(n_selected > 0), violation=int(wsr > alpha)))
    return rows


def summarize(raw):
    """Unconditional Monte Carlo means and standard errors over replications."""
    raw = with_cost_design(raw)
    keys = CONFIG_COLUMNS + ["alpha", "method"]
    grouped = raw.groupby(keys, dropna=False, sort=True)
    summary = grouped.agg(
        nrep=("seed", "size"), wsr_mean=("wsr", "mean"), wsr_sd=("wsr", "std"),
        fraction_selected_mean=("fraction_selected", "mean"),
        fraction_selected_sd=("fraction_selected", "std"),
        nonempty_mean=("nonempty", "mean"), violation_mean=("violation", "mean"),
    ).reset_index()
    for metric in ("wsr", "fraction_selected"):
        summary[f"{metric}_se"] = summary[f"{metric}_sd"] / np.sqrt(summary.nrep)
    return summary


def parse_args(argv=None):
    return parse_comparison_args(
        argv, __doc__, "results_wsr",
        "Include known c(X) alongside X in the loss/reward predictors for every score")


def main(argv=None):
    run_comparison(parse_args(argv), run_replication,
                   lambda mode: dict(target="WSR", **cost_metadata(mode), score="loss"))


if __name__ == "__main__":
    main()
