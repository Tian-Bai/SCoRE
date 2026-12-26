"""Data-generating processes, costs, and fitted predictions for the simulations.

Shared by the simulation/wsr*.py and msr.py scripts; not a script itself.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from SCoRE import gen_data_1, gen_data_2, gen_data_Jin2023, loss_1, loss_2, loss_Jin2023


# Panel ID -> (original manuscript setting, cost relationship).
SETTINGS = {1: (1, "unit"), 2: (4, "unit"), 3: (6, "unit"),
            4: (6, "unrelated"), 5: (6, "increasing"), 6: (6, "decreasing")}
COST_DESIGNS = {"unit": "unit", "unrelated": "interaction_sigmoid_v1",
                "increasing": "interaction_sigmoid_v1", "decreasing": "interaction_sigmoid_v1"}
CLIP_LOOKUP = {
    (1, 0.05): 0.4, (1, 0.1): 0.6, (1, 0.2): 1.4, (1, 0.3): 2.6,
    (2, 0.05): 0.3, (2, 0.1): 0.4, (2, 0.2): 0.7, (2, 0.3): 1.2,
}


def unit_costs(X, mode):
    """Observable nonlinear costs in (1, 4); no regression function is needed.

    The sigmoid DGP's response signal increases with X_1*X_2, so decreasing
    cost in this interaction gives a positive cost-risk association. X_9*X_10
    is independent of the response. All three costs have the same marginal law.
    """
    if mode == "unit":
        return np.ones(len(X))
    if mode == "unrelated":
        index = 3 * X[:, 8] * X[:, 9]
    elif mode in ("increasing", "decreasing"):
        index = 3 * X[:, 0] * X[:, 1]
        if mode == "increasing":
            index = -index
    else:
        raise ValueError(f"Unknown cost mode: {mode}")
    return 1 + 3 / (1 + np.exp(-index))


def prediction_features(X, mode, cost_features):
    """Optionally expose the known cost to every competing prediction model."""
    return np.column_stack((X, unit_costs(X, mode))) if cost_features else X


def with_cost_design(raw):
    """Normalize legacy cost and prediction metadata before combining results."""
    legacy = raw.cost_mode.map({"unit": "unit", "unrelated": "x10_linear",
                                "increasing": "mu_sigmoid", "decreasing": "mu_sigmoid"})
    design = raw.cost_design.fillna(legacy) if "cost_design" in raw else legacy
    features = raw.cost_features.fillna(False) if "cost_features" in raw else False
    return raw.assign(cost_design=design, cost_features=features)


def source_design(source_setting):
    """Map an original manuscript setting (1-6) to its loss case and DGP."""
    return (source_setting - 1) // 2 + 1, (source_setting - 1) % 2 + 1


def clip_value(source_setting, sigma, clip=None):
    """Clipping constant of the squared-error loss; NaN for the other losses."""
    case, dgp = source_design(source_setting)
    if case != 2:
        return np.nan
    clip = CLIP_LOOKUP.get((dgp, sigma)) if clip is None else clip
    if clip is None or not np.isfinite(clip) or clip <= 0:
        raise ValueError("Specify --clip for squared-error settings at this sigma.")
    return clip


def cost_metadata(cost_mode):
    return dict(cost_mode=cost_mode, cost_design=COST_DESIGNS[cost_mode])


def _simulate(source_setting, seed, ntrain, ncalib, ntest, sigma, dim, tau, trees,
              clip, cost_mode, cost_features, reward):
    """Fit predictions on independent training data and return all quantities.

    The predictor f for squared error is fitted on another independent sample.
    Separate seeded streams keep data/model randomness independent of boosting.
    The reward model uses its own stream, so adding it changes nothing else.
    """
    case, dgp = source_design(source_setting)
    generator = {1: gen_data_1, 2: gen_data_2, 3: gen_data_Jin2023}[case]
    streams = np.random.SeedSequence([seed, source_setting, 0]).spawn(7)

    def draw(size, stream):
        X, _, _, Y = generator(dgp, size, sigma, dim,
                               random_state=np.random.default_rng(stream))
        return X, Y

    def forest(stream):
        return RandomForestRegressor(n_estimators=trees, n_jobs=1,
                                     random_state=int(stream.generate_state(1)[0]))

    if case == 2:
        clip = clip_value(source_setting, sigma, clip)
        Xprep, Yprep = draw(ntrain, streams[0])
        predictor = forest(streams[1]).fit(Xprep, Yprep)

    def loss(X, Y):
        if case == 1:
            return loss_1(Y)
        if case == 2:
            return loss_2(Y, predictor, X, clip)
        return loss_Jin2023(Y, tau)

    def features(X):
        return prediction_features(X, cost_mode, cost_features)

    Xtrain, Ytrain = draw(ntrain, streams[2])
    Xc, Yc = draw(ncalib, streams[3])
    Xt, Yt = draw(ntest, streams[4])
    model = forest(streams[5]).fit(features(Xtrain), loss(Xtrain, Ytrain))
    cc, ct = unit_costs(Xc, cost_mode), unit_costs(Xt, cost_mode)
    # Predict the base loss, then use known costs to predict cost-scaled loss.
    data = dict(Lc=cc * loss(Xc, Yc), Lt=ct * loss(Xt, Yt), cc=cc, ct=ct,
                lc=cc * model.predict(features(Xc)), lt=ct * model.predict(features(Xt)))
    if reward:
        reward_model = forest(streams[6]).fit(features(Xtrain), Ytrain ** 2)
        data.update(rc=reward_model.predict(features(Xc)), rt=reward_model.predict(features(Xt)),
                    reward=Yt ** 2)
    return data


def make_data(setting, seed, ntrain=1000, ncalib=1000, ntest=100,
              sigma=0.1, dim=20, tau=10.0, trees=100, clip=None, cost_mode="unit",
              cost_features=False):
    """Return (Lc, Sc, Lt, St, cc, ct); test losses are for evaluation only.

    Here setting is the original source setting, not the panel ID.
    """
    data = _simulate(setting, seed, ntrain, ncalib, ntest, sigma, dim, tau, trees,
                     clip, cost_mode, cost_features, reward=False)
    return tuple(data[key] for key in ("Lc", "lc", "Lt", "lt", "cc", "ct"))


def make_reward_data(setting, seed, ntrain=1000, ncalib=1000, ntest=100,
                     sigma=0.1, dim=20, tau=10.0, trees=100, clip=None, cost_features=False):
    """Data of make_data plus observed and predicted rewards Y**2, as a dict.

    Here setting is the panel ID. No test labels enter a fitted model or score.
    """
    source_setting, cost_mode = SETTINGS[setting]
    return _simulate(source_setting, seed, ntrain, ncalib, ntest, sigma, dim, tau, trees,
                     clip, cost_mode, cost_features, reward=True)
