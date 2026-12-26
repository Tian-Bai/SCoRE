"""Marginal-risk comparison on the same six DGPs as simulation/wsr.py.

MSR is expected total selected loss divided by the full test size m.
Settings 4--6 retain L=c(X)*B and the known bound c(X); costs do not
normalize MSR. All methods use the same independently trained loss score.

With gamma=alpha, every positive marginal SCoRE e-value is at least 1/alpha,
so homogeneous and heterogeneous boosting give the deterministic selection.
We therefore compare one SCoRE curve and binarization at u=alpha/2, alpha/4.
For each binarized baseline, L <= u + (c-u)*1{L>u}. Control the marginal
risk of the residual (c-u)*1{L>u} at alpha-u. In unit-cost settings this is
ordinary conformal testing at (alpha-u)/(1-u), without BH.

Only raw replication CSVs are saved. Plot with simulation/plot_msr.R.
"""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from SCoRE import SCoRE_MSR
from simulation.cli import parse_comparison_args, run_comparison
from simulation.data import SETTINGS, cost_metadata, make_data


METHODS = ("score_dtm", "binarized_half", "binarized_quarter")


def compare_methods(Lc, Sc, St, alpha, cc=None, ct=None):
    """Selections depend on calibration outcomes and test scores/bounds only."""
    cc = np.ones(len(Lc)) if cc is None else np.asarray(cc)
    ct = np.ones(len(St)) if ct is None else np.asarray(ct)
    selections = {"score_dtm": SCoRE_MSR((Lc, Sc), (None, St),
                                        alpha, alpha, Lbar_t=ct)}
    for method, divisor in (("binarized_half", 2), ("binarized_quarter", 4)):
        u = alpha / divisor
        # All six designs have c >= 1 and the alpha grid lies in (0,1),
        # so c-u is strictly positive. This is an absolute loss threshold.
        if np.any(cc <= u) or np.any(ct <= u):
            raise ValueError("Binarization requires all loss bounds to exceed u.")
        residual = (cc-u) * (Lc > u)
        level = alpha-u
        selections[method] = SCoRE_MSR((residual, Sc), (None, St),
                                        level, level, finite_t=ct-u)
    return selections


def run_replication(setting, seed, alphas, **data_options):
    source_setting, cost_mode = SETTINGS[setting]
    Lc, Sc, Lt, St, cc, ct = make_data(source_setting, seed,
                                      cost_mode=cost_mode, **data_options)
    rows = []
    for alpha in alphas:
        for method, selected in compare_methods(Lc, Sc, St, alpha, cc, ct).items():
            msr = float(np.sum(Lt[selected]) / len(Lt))
            u = alpha/2 if method == "binarized_half" else alpha/4 if method == "binarized_quarter" else np.nan
            level = alpha if np.isnan(u) else alpha-u
            rows.append(dict(seed=seed, alpha=alpha, method=method, gamma=level,
                             u=u, testing_level=level, msr=msr,
                             n_selected=len(selected), fraction_selected=len(selected)/len(Lt),
                             nonempty=int(len(selected)>0), violation=int(msr>alpha)))
    return rows


def parse_args(argv=None):
    return parse_comparison_args(argv, __doc__, "results_msr",
                                 "Include known c(X) alongside X in the loss predictor")


def main(argv=None):
    run_comparison(parse_args(argv), run_replication,
                   lambda mode: dict(target="MSR", risk_denominator="ntest",
                                     binarization="absolute_loss_residual",
                                     **cost_metadata(mode), score="loss"))


if __name__ == "__main__":
    main()
