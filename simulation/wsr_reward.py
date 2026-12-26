"""Compare four SCoRE scores with reward Y**2 across the six WSR settings.

Uses homogeneous boosting, gamma=alpha, and paired data/model/random draws.
Data and command line are shared with wsr.py; only the reward model is new.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from SCoRE import SCoRE_WSR
from common.selection import REWARD_FLOOR, score_functions
from simulation.cli import parse_comparison_args, run_comparison
from simulation.data import cost_metadata, make_reward_data, with_cost_design


SCORES = ("loss", "cost", "reward", "cost_reward")
CONFIG_COLUMNS = ["setting", "source_setting", "case", "dgp", "cost_mode", "cost_design", "cost_features",
                  "sigma", "dim", "tau", "clip", "ntrain", "ncalib", "ntest",
                  "trees", "reward", "reward_floor", "boosting"]
METRICS = ("wsr", "percent_selected", "avg_reward")


def compare_scores(Lc, lc, lt, cc, ct, rc, rt, alpha, seed, setting):
    """Select with four scores; takes no realized test loss or reward."""
    calibration_scores = score_functions(lc, cc, rc, alpha)
    test_scores = score_functions(lt, ct, rt, alpha)
    # Reset the generator to the same seed for each score, so all four receive
    # exactly the same homogeneous uniform draw. Alpha order is irrelevant.
    key = [seed, setting, 92, *np.float64(alpha).tobytes()]
    return {
        name: SCoRE_WSR((Lc, calibration_scores[name], cc), (None, test_scores[name], ct),
                         alpha, alpha, prune="homo", Lbar_t=ct,
                         random_state=np.random.default_rng(np.random.SeedSequence(key)))
        for name in SCORES
    }


def evaluate(Lt, ct, reward, selected):
    """Average reward is sum of selected rewards / m, not / number selected."""
    return dict(wsr=float(Lt[selected].sum() / ct[selected].sum()) if len(selected) else 0.0,
                percent_selected=100 * len(selected) / len(Lt),
                avg_reward=float(reward[selected].sum() / len(Lt)), n_selected=len(selected))


def run_replication(setting, seed, alphas, **options):
    data = make_reward_data(setting, seed, **options)
    selection_data = {key: data[key] for key in ("Lc", "lc", "lt", "cc", "ct", "rc", "rt")}
    rows = []
    for alpha in alphas:
        for name, selected in compare_scores(**selection_data, alpha=alpha, seed=seed, setting=setting).items():
            rows.append(dict(seed=seed, alpha=alpha, gamma=alpha, score=name,
                             **evaluate(data["Lt"], data["ct"], data["reward"], selected)))
    return rows


def summarize(raw):
    raw = with_cost_design(raw)
    grouped = raw.groupby(CONFIG_COLUMNS + ["alpha", "score"], dropna=False, sort=True)
    specs = {"nrep": ("seed", "size")}
    for metric in METRICS:
        specs[f"{metric}_mean"] = (metric, "mean")
        specs[f"{metric}_sd"] = (metric, "std")
    summary = grouped.agg(**specs).reset_index()
    for metric in METRICS:
        summary[f"{metric}_se"] = summary[f"{metric}_sd"] / np.sqrt(summary.nrep)
    return summary


def parse_args(argv=None):
    return parse_comparison_args(
        argv, __doc__, "results_wsr_reward",
        "Include known c(X) alongside X in the loss/reward predictors for every score")


def main(argv=None):
    run_comparison(parse_args(argv), run_replication,
                   lambda mode: dict(**cost_metadata(mode), reward="Y_squared",
                                     reward_floor=REWARD_FLOOR, boosting="homo"),
                   stem="reward_setting", label="Reward setting")


if __name__ == "__main__":
    main()
