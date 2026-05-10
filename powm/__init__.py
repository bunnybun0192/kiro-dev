"""Proof of Weighted Merit (PoWM) — core algorithm package.

Formula inti:
    W_i = alpha*S_hat_i + beta*R_hat_i + gamma*U_hat_i + delta*(1 - L_hat_i)
    dengan alpha + beta + gamma + delta = 1
"""

from .scoring import ScoringWeights, compute_composite_scores, normalize
from .reputation import ReputationTracker
from .validator import Validator, ValidatorMetrics
from .leader import WeightedLeaderSelector

__all__ = [
    "ScoringWeights",
    "compute_composite_scores",
    "normalize",
    "ReputationTracker",
    "Validator",
    "ValidatorMetrics",
    "WeightedLeaderSelector",
]
