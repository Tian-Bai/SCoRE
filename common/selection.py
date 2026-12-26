"""Boosting and score formulas used by several experiments.

Random draws are deliberately left to the calling script: each experiment has
its own seed keys, and changing them would change the saved results.
"""

import numpy as np

from SCoRE import eBH


REWARD_FLOOR = 1e-8


def boosted_selection(evalues, uniform, alpha, costs=None):
    """Select by (cost-aware) e-BH after dividing the e-values by uniform.

    A scalar uniform gives homogeneous boosting and a vector heterogeneous
    boosting. Zero e-values stay zero, even if a uniform draw is zero.
    """
    with np.errstate(divide="ignore"):
        boosted = np.divide(evalues, uniform, out=np.zeros_like(evalues), where=evalues > 0)
    return eBH(boosted, alpha, costs=costs)


def score_functions(loss_prediction, cost, reward_prediction, alpha):
    """Four selection scores; "cost" means subtracting alpha*cost."""
    reward = np.maximum(reward_prediction, REWARD_FLOOR)
    excess = loss_prediction - alpha * cost
    return dict(loss=loss_prediction, cost=excess,
                reward=loss_prediction / reward, cost_reward=excess / reward)
