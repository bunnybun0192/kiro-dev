"""Reputation dengan exponential moving average + reward/penalty.

R_new = lambda * R_old + (1 - lambda) * delta_event

- delta_event ∈ { +r_good, -r_miss, -r_byz }
- lambda kontrol "memori": makin tinggi, makin lambat reputasi berubah.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ReputationParams:
    decay: float = 0.97        # lambda
    reward_valid: float = 1.0
    penalty_miss: float = 2.0
    penalty_byzantine: float = 10.0
    floor: float = -20.0       # batas bawah
    ceiling: float = 20.0      # batas atas


@dataclass
class ReputationTracker:
    params: ReputationParams = field(default_factory=ReputationParams)
    scores: dict[str, float] = field(default_factory=dict)

    def ensure(self, vid: str) -> None:
        if vid not in self.scores:
            self.scores[vid] = 0.0

    def _apply(self, vid: str, delta: float) -> None:
        self.ensure(vid)
        p = self.params
        new = p.decay * self.scores[vid] + (1 - p.decay) * delta
        self.scores[vid] = max(p.floor, min(p.ceiling, new))

    def on_valid_block(self, vid: str) -> None:
        self._apply(vid, self.params.reward_valid)

    def on_missed_slot(self, vid: str) -> None:
        self._apply(vid, -self.params.penalty_miss)

    def on_byzantine(self, vid: str) -> None:
        self._apply(vid, -self.params.penalty_byzantine)

    def get(self, vid: str) -> float:
        return self.scores.get(vid, 0.0)

    def snapshot(self, ids: list[str]) -> list[float]:
        return [self.get(v) for v in ids]
