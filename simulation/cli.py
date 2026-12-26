"""Command line and main loop of the six-setting comparisons.

wsr.py, msr.py, and wsr_reward.py use everything here. The parameter sweeps
have their own options and reuse only the checks.
"""

import argparse
from pathlib import Path

from common.runner import (
    raw_frame, require_finite, require_positive, require_unique, require_unit_interval,
    run_tasks, save_csv, seed_label, seed_range,
)
from simulation.data import CLIP_LOOKUP, SETTINGS, clip_value, source_design


HERE = Path(__file__).resolve().parent
DATA_OPTIONS = ("ntrain", "ncalib", "ntest", "sigma", "dim", "tau", "trees", "clip", "cost_features")


def check_design(parser, args, source_settings):
    """Checks on the DGP options, for whichever of them the script defines."""
    if args.seed_start < 0 or args.dim < 4:
        parser.error("seed-start must be nonnegative and dim must be at least 4.")
    if 4 in args.settings and args.dim < 10:
        parser.error("The unrelated-cost setting requires dim >= 10 (uses X_9 and X_10).")
    require_finite(parser, "sigma", args.sigma, allow_zero=True)
    if hasattr(args, "tau"):
        require_finite(parser, "tau", args.tau)
    if hasattr(args, "clip"):
        if args.clip is not None:
            require_finite(parser, "clip", args.clip)
        for source in source_settings:
            case, dgp = source_design(source)
            if case == 2 and args.clip is None and (dgp, args.sigma) not in CLIP_LOOKUP:
                parser.error("Specify --clip for squared-error settings at this sigma.")


def parse_comparison_args(argv, description, output, cost_features_help):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--settings", nargs="+", type=int, choices=range(1, 7), default=list(range(1, 7)))
    parser.add_argument("--nrep", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--ntrain", type=int, default=1000)
    parser.add_argument("--ncalib", type=int, default=1000)
    parser.add_argument("--ntest", type=int, default=100)
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--dim", type=int, default=20)
    parser.add_argument("--tau", type=float, default=10.0)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--clip", type=float, default=None)
    parser.add_argument("--cost-features", action="store_true", help=cost_features_help)
    parser.add_argument("--alphas", nargs="+", type=float, default=[i / 20 for i in range(1, 11)])
    parser.add_argument("--output", type=Path, default=HERE / output)
    args = parser.parse_args(argv)
    require_positive(parser, args, ("nrep", "ntrain", "ncalib", "ntest", "trees"))
    check_design(parser, args, [SETTINGS[setting][0] for setting in args.settings])
    require_unit_interval(parser, "alphas", args.alphas)
    require_unique(parser, args, ("settings", "alphas"))
    return args


def run_comparison(args, run_replication, metadata, stem="setting", label="Setting"):
    """Run and save each setting; metadata(cost_mode) gives the extra columns."""
    options = {key: getattr(args, key) for key in DATA_OPTIONS}
    for setting in args.settings:
        source_setting, cost_mode = SETTINGS[setting]
        case, dgp = source_design(source_setting)
        rows = run_tasks(run_replication,
                         [dict(options, setting=setting, seed=seed, alphas=args.alphas)
                          for seed in seed_range(args)], desc=f"{label} {setting}")
        columns = dict(options, clip=clip_value(source_setting, args.sigma, args.clip),
                       setting=setting, source_setting=source_setting, case=case, dgp=dgp,
                       **metadata(cost_mode))
        # Save each completed setting, so an interrupted later setting does
        # not discard earlier results. Seed ranges support separate run chunks.
        save_csv(raw_frame(rows, columns), args.output / f"{stem}_{setting}_{seed_label(args)}.csv")
    print(f"Saved raw replications to {args.output.resolve()}")
