"""Covariate shift sweep for WSR control, with true, estimated, and no weights.

Calibration data come from P and test data from Q with dQ/dP(x) proportional
to a shift function w(x), drawn by rejection sampling so that the test units
are i.i.d. from Q. Panels pair each of two shifts with the main-text settings
3 and 4 of wsr.py (sigmoid loss with unit and with independent costs). Both shifts
move loss mass into the region that a threshold rule selects, so that
calibration data from P understate the loss of the selected test units; this
is the regime in which ignoring the shift is harmful. All three methods use homogeneous boosting and gamma=alpha
and share the loss score, the data, and the boosting draws within a
replication, so the curves differ only through the weights they use.

    python simulation/wsr_shift.py --jobs 4
    Rscript simulation/plot_wsr_shift.R

Only raw replication CSVs are saved; the plotter writes PDF and LaTeX.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from SCoRE import SCoRE_WSR, SCoRE_WSR_w, eBH, gen_data_1, gen_data_Jin2023, loss_1, loss_Jin2023

if __package__:
    from .wsr import COST_DESIGNS, SETTINGS as WSR_SETTINGS, prediction_features, unit_costs
else:
    from wsr import COST_DESIGNS, SETTINGS as WSR_SETTINGS, prediction_features, unit_costs


METHODS = ("oracle", "balanced", "estimated", "unweighted")
# "balanced_oracle" repeats the balancing with the exact l(x) in place of the
# fitted one; it is available through --methods as a diagnostic.
ALL_METHODS = ("oracle", "balanced_oracle", "balanced", "estimated", "unweighted")
# Gauss-Hermite nodes for the exact conditional loss of the sigmoid settings.
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(41)
# Panel IDs reuse those of wsr.py: sigmoid loss with unit costs, and with
# observed costs that are independent of the loss.
SETTINGS = {k: WSR_SETTINGS[k] for k in (3, 4)}
PROBABILITY_CLIP = 1e-3
CONFIG_COLUMNS = [
    "setting", "source_setting", "case", "dgp", "shift", "cost_mode", "cost_design",
    "sigma", "dim", "tau", "ntrain", "ncalib", "ntest", "nshift", "trees", "target",
    "loss_support", "weight_model", "sampling",
]


def exponential_tilt(X):
    """Log-linear tilt toward the coordinate that lowers the loss."""
    return np.exp(2 * X[:, 3])


def nonlinear_shift(X):
    """A quadratic, an interaction and an oscillation, in three coordinates."""
    return np.exp(X[:, 2] ** 2 - X[:, 0] * X[:, 1] + np.sin(3 * X[:, 0]))


SHIFTS = {"exponential": exponential_tilt, "nonlinear": nonlinear_shift}
# Suprema of the shift functions on [-1,1]^dim, used by rejection sampling.
SHIFT_BOUNDS = {"exponential": np.exp(2.0), "nonlinear": np.exp(3.0)}  # suprema on [-1,1]^dim


def draw_source(generator, dgp, size, sigma, dim, stream):
    X, _, _, Y = generator(dgp, size, sigma, dim, random_state=np.random.default_rng(stream))
    return X, Y


def draw_target(generator, dgp, size, sigma, dim, shift, stream, batch=4096, tries=200):
    """Rejection sampling from Q with density proportional to w(x) times that of P."""
    weight, bound = SHIFTS[shift], SHIFT_BOUNDS[shift]
    rng = np.random.default_rng(stream)
    Xs, Ys, kept = [], [], 0
    for _ in range(tries):
        X, Y = draw_source(generator, dgp, batch, sigma, dim, rng.bit_generator)
        accept = rng.uniform(size=len(X)) <= weight(X) / bound
        Xs.append(X[accept])
        Ys.append(Y[accept])
        kept += int(accept.sum())
        if kept >= size:
            return np.concatenate(Xs)[:size], np.concatenate(Ys)[:size]
    raise RuntimeError(f"Rejection sampling for shift '{shift}' did not reach {size} draws.")


def estimate_weights(Xsource, Xtarget, Xcalib, Xtest, stream, trees):
    """Density ratio from a classifier that separates unlabeled P and Q features.

    The procedure is invariant to a common rescaling of the weights, so the
    class-size correction is unnecessary when the two samples have equal size.
    """
    features = np.concatenate([Xsource, Xtarget])
    labels = np.r_[np.zeros(len(Xsource)), np.ones(len(Xtarget))]
    classifier = RandomForestClassifier(n_estimators=trees, n_jobs=1,
                                        random_state=int(stream.generate_state(1)[0]))
    classifier.fit(features, labels)
    probability = classifier.predict_proba(np.concatenate([Xcalib, Xtest]))[:, 1]
    probability = np.clip(probability, PROBABILITY_CLIP, 1 - PROBABILITY_CLIP)
    ratio = probability / (1 - probability)
    return ratio[:len(Xcalib)], ratio[len(Xcalib):]


def conditional_loss(X, sigma, tau):
    """Exact l(x)=E[L | X=x] for the sigmoid loss of the Jin2023 design.

    Only available in simulation; it is used as the balancing feature of an
    oracle variant that isolates the second branch of double robustness.
    """
    mu = (X[:, 0] * X[:, 1] + X[:, 2] ** 2 + np.exp(X[:, 3] - 1) - 1) * 2
    sd = (5.5 - np.abs(mu)) / 2 * sigma
    y = mu[:, None] + sd[:, None] * _NODES[None, :]
    return (_WEIGHTS[None, :] / (1 + np.exp(tau * y))).sum(axis=1) / _WEIGHTS.sum()


def balancing_cutoff(w, lhat_calib, s_calib, c_test, s_test, alpha, order=None):
    """Largest grid cutoff at which the reweighted loss prediction is below alpha.

    This is the cutoff in Assumption~\\ref{assump:balance_sdr}: the numerator is
    the reweighted calibration average of the predicted loss, and the
    denominator is the average selected cost in the test sample. Sorting once
    turns both into prefix sums; pass the cached order to reuse it.
    """
    grid, calib_index, test_cost = order if order is not None else cutoff_grid(s_calib, s_test, c_test)
    numerator = np.concatenate([[0.0], np.cumsum((w * lhat_calib)[calib_index])])
    numerator = numerator[np.searchsorted(s_calib[calib_index], grid, side="right")] / len(s_calib)
    denominator = np.maximum(test_cost, c_test.min()) / len(s_test)
    feasible = np.flatnonzero(numerator <= alpha * denominator)
    return grid[feasible[-1]] if len(feasible) else -np.inf


def cutoff_grid(s_calib, s_test, c_test):
    """Candidate cutoffs with the sort order and selected test cost at each."""
    grid = np.unique(np.concatenate([s_calib, s_test]))
    calib_index = np.argsort(s_calib, kind="stable")
    test_index = np.argsort(s_test, kind="stable")
    cost = np.concatenate([[0.0], np.cumsum(c_test[test_index])])
    test_cost = cost[np.searchsorted(s_test[test_index], grid, side="right")]
    return grid, calib_index, test_cost


def _tilt(w0, h, lam):
    """Exponentially tilted weights, normalized to have calibration mean one."""
    tilted = w0 * np.exp(lam * (h - h.mean()))
    return tilted / tilted.mean()


def _solve_tilt(w0, h, target, bound=50.0, iters=80):
    """Tilting parameter matching a target moment; the moment increases in lam."""
    moment = lambda lam: float(np.mean(_tilt(w0, h, lam) * h))
    low, high = -bound, bound
    if moment(low) >= target:
        return low
    if moment(high) <= target:
        return high
    for _ in range(iters):
        mid = 0.5 * (low + high)
        if moment(mid) < target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def balance_weights(w0_calib, w0_test, lhat_calib, lhat_test, s_calib, s_test,
                    c_test, alpha, max_iter=10, tol=1e-6):
    """Covariate-balancing calibration of preliminary weights.

    Starting from the preliminary estimate, the weights are tilted along the
    balancing feature l-hat(x) 1{s(x) <= t-hat} until their reweighted
    calibration average matches the test-sample average, as required by
    Assumption~\ref{assump:balance_sdr}; the normalization makes the
    calibration weights average to one. The cutoff t-hat depends on the
    weights, so the two steps alternate from the preliminary weights until the
    cutoff stops moving.
    """
    w0_calib = np.asarray(w0_calib, dtype=float) / np.mean(w0_calib)
    order = cutoff_grid(s_calib, s_test, c_test)
    weights, cutoff = w0_calib, None
    for _ in range(max_iter):
        new_cutoff = balancing_cutoff(weights, lhat_calib, s_calib, c_test, s_test, alpha, order)
        if cutoff is not None and new_cutoff == cutoff:
            break
        cutoff = new_cutoff
        feature = lhat_calib * (s_calib <= cutoff)
        target = float(np.mean(lhat_test * (s_test <= cutoff)))
        lam = _solve_tilt(w0_calib, feature, target)
        updated = _tilt(w0_calib, feature, lam)
        if np.max(np.abs(updated - weights)) < tol:
            weights = updated
            break
        weights = updated
    shift_feature = lhat_test * (s_test <= cutoff)
    centre = (lhat_calib * (s_calib <= cutoff)).mean()
    scale = np.mean(w0_calib * np.exp(lam * (lhat_calib * (s_calib <= cutoff) - centre)))
    test_weights = w0_test * np.exp(lam * (shift_feature - centre)) / scale
    return weights, test_weights


def make_data(setting, shift, seed, ntrain=5000, ncalib=1000, ntest=100, nshift=1000,
              sigma=0.1, dim=20, tau=10.0, trees=100):
    """Fit the loss score on independent source data; test losses are for evaluation.

    Streams are keyed by the source setting only, so that the training data,
    the calibration data and the fitted score are shared across shifts.
    """
    source_setting, cost_mode = SETTINGS[setting]
    case, dgp = (source_setting - 1) // 2 + 1, (source_setting - 1) % 2 + 1
    if case != 3:
        raise ValueError("The exact conditional loss is only implemented for the sigmoid design.")
    generator = {1: gen_data_1, 3: gen_data_Jin2023}[case]
    loss = (lambda Y: loss_1(Y)) if case == 1 else (lambda Y: loss_Jin2023(Y, tau))  # noqa: E731
    streams = np.random.SeedSequence([seed, source_setting, 7]).spawn(4)
    shift_streams = np.random.SeedSequence([seed, source_setting, 8, len(shift)]).spawn(3)

    Xtrain, Ytrain = draw_source(generator, dgp, ntrain, sigma, dim, streams[0])
    Xcalib, Ycalib = draw_source(generator, dgp, ncalib, sigma, dim, streams[1])
    Xtest, Ytest = draw_target(generator, dgp, ntest, sigma, dim, shift, shift_streams[0])

    model = RandomForestRegressor(n_estimators=trees, n_jobs=1,
                                  random_state=int(streams[2].generate_state(1)[0]))
    features = lambda X: prediction_features(X, cost_mode, False)
    model.fit(features(Xtrain), loss(Ytrain))
    # A separate, more flexible fit of l(x) serves as the balancing feature; the
    # score and this nuisance play different roles and need not be the same model.
    loss_model = HistGradientBoostingRegressor(max_iter=400,
                                               random_state=int(streams[2].generate_state(1)[0]))
    loss_model.fit(features(Xtrain), loss(Ytrain))
    cc, ct = unit_costs(Xcalib, cost_mode), unit_costs(Xtest, cost_mode)

    # Unlabeled features from each distribution, independent of the data above.
    Xsource, _ = draw_source(generator, dgp, nshift, sigma, dim, streams[3])
    Xtarget, _ = draw_target(generator, dgp, nshift, sigma, dim, shift, shift_streams[1])
    hat_wc, hat_wt = estimate_weights(Xsource, Xtarget, Xcalib, Xtest,
                                      shift_streams[2], trees)
    true_wc, true_wt = SHIFTS[shift](Xcalib), SHIFTS[shift](Xtest)
    # The fitted score is the loss prediction, so it also serves as l-hat.
    Sc, St = cc * model.predict(features(Xcalib)), ct * model.predict(features(Xtest))
    return dict(Lc=cc * loss(Ycalib), Sc=Sc, Lt=ct * loss(Ytest), St=St, cc=cc, ct=ct,
                lhat_c=cc * loss_model.predict(features(Xcalib)),
                lhat_t=ct * loss_model.predict(features(Xtest)),
                l_c=cc * conditional_loss(Xcalib, sigma, tau),
                l_t=ct * conditional_loss(Xtest, sigma, tau),
                weights=dict(oracle=(true_wc, true_wt), estimated=(hat_wc, hat_wt),
                             balanced=(hat_wc, hat_wt), balanced_oracle=(hat_wc, hat_wt),
                             unweighted=None))


def compare_methods(data, alpha, seed, setting, methods=METHODS):
    """Selections without access to test losses, using a common loss score."""
    Lc, Sc, St = data["Lc"], data["Sc"], data["St"]
    cc, ct = data["cc"], data["ct"]
    # One boosting draw per level, shared by the three methods.
    level_key = list(np.float64(alpha).tobytes())
    uniform = np.random.default_rng(np.random.SeedSequence([seed, setting, 9, *level_key])).uniform()
    selections = {}
    for method in methods:
        weights = data["weights"][method]
        if method in ("balanced", "balanced_oracle"):
            feature = ("lhat_c", "lhat_t") if method == "balanced" else ("l_c", "l_t")
            weights = balance_weights(*weights, data[feature[0]], data[feature[1]],
                                      Sc, St, ct, alpha)
        if weights is None:
            _, evalues = SCoRE_WSR((Lc, Sc, cc), (None, St, ct), alpha, alpha,
                                   Lbar_t=ct, return_evals=True)
        else:
            _, evalues = SCoRE_WSR_w((Lc, Sc, cc), (None, St, ct), *weights, alpha, alpha,
                                     Lbar_t=ct, return_evals=True)
        with np.errstate(divide="ignore"):
            boosted = np.divide(evalues, uniform, out=np.zeros_like(evalues), where=evalues > 0)
        selections[method] = eBH(boosted, alpha, costs=ct)
    return selections


def run_replication(setting, shift, seed, alphas, methods=METHODS, **data_options):
    data = make_data(setting, shift, seed, **data_options)
    Lt, ct = data["Lt"], data["ct"]
    rows = []
    for alpha in alphas:
        for method, selected in compare_methods(data, alpha, seed, setting, methods).items():
            nsel = len(selected)
            wsr = float(Lt[selected].sum() / ct[selected].sum()) if nsel else 0.0
            rows.append(dict(setting=setting, shift=shift, seed=seed, alpha=float(alpha),
                             gamma=float(alpha), method=method, wsr=wsr, n_selected=nsel,
                             fraction_selected=nsel / len(Lt),
                             nonempty=int(nsel > 0), violation=int(wsr > alpha)))
    return rows


def _worker(task):
    setting, shift, seed, alphas, methods, options = task
    return run_replication(setting, shift, seed, alphas, methods, **options)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", nargs="+", type=int, choices=sorted(SETTINGS), default=sorted(SETTINGS))
    parser.add_argument("--shifts", nargs="+", choices=sorted(SHIFTS), default=sorted(SHIFTS))
    parser.add_argument("--nrep", type=int, default=100)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--ntrain", type=int, default=5000)
    parser.add_argument("--ncalib", type=int, default=1000)
    parser.add_argument("--ntest", type=int, default=100)
    parser.add_argument("--nshift", type=int, default=1000,
                        help="Unlabeled features drawn from each distribution to fit the weights")
    parser.add_argument("--sigma", type=float, default=0.1)
    parser.add_argument("--dim", type=int, default=20)
    parser.add_argument("--tau", type=float, default=10.0)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--alphas", nargs="+", type=float, default=[i / 20 for i in range(1, 11)])
    parser.add_argument("--methods", nargs="+", choices=ALL_METHODS, default=list(METHODS))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "results_wsr_shift")
    args = parser.parse_args(argv)
    if any(getattr(args, k) <= 0 for k in ("nrep", "ntrain", "ncalib", "ntest", "nshift", "trees", "jobs")):
        parser.error("Sample sizes, nrep, trees, and jobs must be positive.")
    if args.seed_start < 0 or args.dim < 10:
        parser.error("seed-start must be nonnegative and dim must be at least 10.")
    if not np.isfinite(args.sigma) or args.sigma < 0 or not np.isfinite(args.tau) or args.tau <= 0:
        parser.error("sigma must be finite and nonnegative; tau must be finite and positive.")
    if any(not 0 < a < 1 for a in args.alphas):
        parser.error("alphas must lie strictly between 0 and 1.")
    for name in ("settings", "shifts", "alphas", "methods"):
        if len(set(getattr(args, name))) != len(getattr(args, name)):
            parser.error(f"{name} must not contain duplicates.")
    return args


def main(argv=None):
    args = parse_args(argv)
    options = dict(ntrain=args.ntrain, ncalib=args.ncalib, ntest=args.ntest,
                   nshift=args.nshift, sigma=args.sigma, dim=args.dim,
                   tau=args.tau, trees=args.trees)
    seeds = range(args.seed_start, args.seed_start + args.nrep)
    args.output.mkdir(parents=True, exist_ok=True)
    for setting in args.settings:
        source_setting, cost_mode = SETTINGS[setting]
        for shift in args.shifts:
            tasks = [(setting, shift, seed, args.alphas, tuple(args.methods), options) for seed in seeds]
            label = f"WSR under covariate shift: setting {setting}, {shift}"
            pool = ProcessPoolExecutor(args.jobs) if args.jobs > 1 else None
            with (pool if pool is not None else nullcontext()):
                mapper = pool.map(_worker, tasks) if pool is not None else map(_worker, tasks)
                rows = [row for chunk in tqdm(mapper, total=len(tasks), desc=label) for row in chunk]
            frame = pd.DataFrame(rows)
            metadata = dict(source_setting=source_setting,
                            case=(source_setting - 1) // 2 + 1, dgp=(source_setting - 1) % 2 + 1,
                            cost_mode=cost_mode, cost_design=COST_DESIGNS[cost_mode],
                            sigma=args.sigma, dim=args.dim, tau=args.tau, ntrain=args.ntrain,
                            ncalib=args.ncalib, ntest=args.ntest, nshift=args.nshift,
                            trees=args.trees, target="WSR", loss_support="interval",
                            weight_model="rf_classifier_density_ratio",
                            sampling="rejection_from_source")
            for key, value in metadata.items():
                frame[key] = value
            path = args.output / f"shift_{shift}_setting_{setting}_seeds_{seeds[0]}_{seeds[-1]}.csv"
            frame.to_csv(path, index=False)
            print(f"Saved {len(frame)} raw replication rows to {path.resolve()}")


if __name__ == "__main__":
    main()
