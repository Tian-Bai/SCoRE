"""Sigmoid-temperature sweep for WSR tightness, with unit or independent costs.

Both panels use the main-text sigmoid DGP (source setting 6), with
tau=1,2,5,10,30, n=100,300,1000, fixed m=100 and alpha=gamma=0.2.
Compare the three SCoRE boosting methods and two binarized baselines.
Each temperature refits the loss forest on the same training X,Y. Calibration
and test draws and boosting uniforms are shared across temperatures. Smaller
calibration samples are prefixes of the largest pool. Finite temperatures
always use interval support (0,c(X)], even if base losses round to 0/1.

    python simulation/wsr_temperature.py --jobs 4
    Rscript simulation/plot_wsr_temperature.R

Only raw replication CSVs are saved; the plotter writes PDF and LaTeX.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.runner import (
    raw_frame, require_positive, require_unique, require_unit_interval, run_tasks,
    save_csv, seed_label, seed_range,
)
from simulation.cli import check_design
from simulation.data import SETTINGS as BASE_SETTINGS, cost_metadata, make_data
from simulation.wsr import binarization_level, compare_methods


# Match the panel IDs in the main WSR comparison.
SETTINGS = {setting: BASE_SETTINGS[setting] for setting in (3, 4)}
TEMPERATURES = (1., 2., 5., 10., 30.)
CALIB_SIZES = (100, 300, 1000)


def run_replication(setting, seed, alpha=.2, temperatures=TEMPERATURES,
                    calib_sizes=CALIB_SIZES, ntest=100, **data_options):
    """Return a paired sweep; test losses enter evaluation only."""
    nmax = max(calib_sizes)
    source_setting, cost_mode = SETTINGS[setting]
    rows = []
    for tau in temperatures:
        # make_data seeds the underlying X,Y and forest independently of tau.
        # Keeping pool sizes fixed pairs observations across the entire sweep.
        Lc, Sc, Lt, St, cc, ct = make_data(source_setting, seed, tau=tau, ncalib=nmax,
                                        ntest=ntest, cost_mode=cost_mode,
                                        cost_features=False, **data_options)
        for n in calib_sizes:
            costs = {} if cost_mode == "unit" else dict(cc=cc[:n], ct=ct)
            # The source ID also pairs boosting draws between cost cases.
            selections = compare_methods(Lc[:n], Sc[:n], St, alpha, seed, source_setting, **costs)
            for method, selected in selections.items():
                wsr = float(Lt[selected].sum()/ct[selected].sum()) if len(selected) else 0.
                u, level = binarization_level(method, alpha)
                rows.append(dict(setting=setting, seed=seed, tau=float(tau),
                                 ncalib=n, ntest=ntest, alpha=alpha,
                                 gamma=alpha if method.startswith("score_") else level if costs else np.nan,
                                 method=method, u=u, testing_level=level, wsr=wsr,
                                 n_selected=len(selected), fraction_selected=len(selected)/ntest,
                                 nonempty=int(len(selected)>0), violation=int(wsr>alpha)))
    return rows


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", nargs="+", type=int, choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument("--temperatures", nargs="+", type=float, default=list(TEMPERATURES))
    parser.add_argument("--calib-sizes", nargs="+", type=int, default=list(CALIB_SIZES))
    parser.add_argument("--alpha", type=float, default=.2)
    parser.add_argument("--ntest", type=int, default=100)
    parser.add_argument("--ntrain", type=int, default=1000)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--sigma", type=float, default=.1)
    parser.add_argument("--dim", type=int, default=20)
    parser.add_argument("--nrep", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=1,
                        help="Independent replication workers; results do not depend on worker count")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent/"results_wsr_temperature")
    args = parser.parse_args(argv)
    require_unit_interval(parser, "alpha", [args.alpha])
    if any(not np.isfinite(t) or t <= 0 for t in args.temperatures):
        parser.error("temperatures must be finite and positive.")
    if any(n <= 0 for n in args.calib_sizes):
        parser.error("calib-sizes must be positive.")
    require_positive(parser, args, ("ntest", "ntrain", "trees", "nrep", "jobs"))
    require_unique(parser, args, ("settings", "temperatures", "calib_sizes"))
    check_design(parser, args, [SETTINGS[setting][0] for setting in args.settings])
    return args


def main(argv=None):
    args = parse_args(argv)
    options = {key: getattr(args, key) for key in ("ntrain", "trees", "sigma", "dim")}
    for setting in args.settings:
        source_setting, cost_mode = SETTINGS[setting]
        rows = run_tasks(run_replication,
                         [dict(options, setting=setting, seed=seed, alpha=args.alpha,
                               temperatures=args.temperatures, calib_sizes=args.calib_sizes,
                               ntest=args.ntest) for seed in seed_range(args)],
                         desc=f"Temperature setting {setting}", jobs=args.jobs)
        metadata = dict(options, source_setting=source_setting, case=3, dgp=2,
                        pool_ncalib=max(args.calib_sizes), target="WSR", **cost_metadata(cost_mode),
                        cost_features=False, score="loss",
                        loss_support="interval", training="refit_per_temperature",
                        pairing="same_xy_nested_calibration_v1")
        for n, group in raw_frame(rows, metadata).groupby("ncalib", sort=False):
            save_csv(group, args.output
                     / f"temperature_setting_{setting}_n{n}_m{args.ntest}_{seed_label(args)}.csv")
    print(f"Saved raw temperature-sweep replications to {args.output.resolve()}")


if __name__ == "__main__":
    main()
