"""Composite scoring for PoWM.

W_i = alpha * S_hat_i
    + beta  * R_hat_i
    + gamma * U_hat_i
    + delta * (1 - L_hat_i)

Semua komponen dinormalisasi ke [0, 1] lewat min-max atau sum-scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class ScoringWeights:
    alpha: float = 0.40   # stake
    beta: float = 0.25    # reputation
    gamma: float = 0.20   # uptime
    delta: float = 0.15   # latency (lebih kecil = lebih baik)

    def __post_init__(self) -> None:
        total = self.alpha + self.beta + self.gamma + self.delta
        if not np.isclose(total, 1.0):
            raise ValueError(f"Bobot harus berjumlah 1.0, dapat {total}")
        for name, v in (("alpha", self.alpha), ("beta", self.beta),
                        ("gamma", self.gamma), ("delta", self.delta)):
            if v < 0:
                raise ValueError(f"{name} harus >= 0, dapat {v}")

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.alpha, self.beta, self.gamma, self.delta)


def _sum_normalize(x: np.ndarray) -> np.ndarray:
    """Normalisasi ke distribusi probabilitas (jumlah = 1)."""
    s = x.sum()
    if s <= 0:
        return np.full_like(x, 1.0 / len(x), dtype=float)
    return x / s


def _minmax_normalize(x: np.ndarray) -> np.ndarray:
    """Skala min-max ke [0, 1]. Jika semua sama, kembalikan nol."""
    lo, hi = x.min(), x.max()
    if hi - lo < 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - lo) / (hi - lo)


def normalize(
    stakes: Sequence[float],
    reputations: Sequence[float],
    uptimes: Sequence[float],
    latencies_ms: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kembalikan (Ŝ, R̂, Û, L̂) yang siap pakai di formula.

    - Stake: sum-scale (mencerminkan share ekonomi)
    - Reputation: min-max ke [0,1] (karena bisa negatif)
    - Uptime: sudah rasio 0..1, di-clip
    - Latency: min-max (0 = tercepat). Pada formula kita pakai (1 - L̂).
    """
    s = np.asarray(stakes, dtype=float)
    r = np.asarray(reputations, dtype=float)
    u = np.asarray(uptimes, dtype=float)
    l = np.asarray(latencies_ms, dtype=float)

    s_hat = _sum_normalize(s)
    r_hat = _minmax_normalize(r)
    u_hat = np.clip(u, 0.0, 1.0)
    l_hat = _minmax_normalize(l)
    return s_hat, r_hat, u_hat, l_hat


def compute_composite_scores(
    stakes: Sequence[float],
    reputations: Sequence[float],
    uptimes: Sequence[float],
    latencies_ms: Sequence[float],
    weights: ScoringWeights = ScoringWeights(),
    min_stake: float = 0.0,
) -> np.ndarray:
    """Hitung bobot komposit W_i per validator.

    Validator dengan stake < min_stake diberi bobot 0 (anti-sybil).
    Kembalian SUDAH dinormalisasi menjadi distribusi probabilitas.
    """
    s_hat, r_hat, u_hat, l_hat = normalize(
        stakes, reputations, uptimes, latencies_ms
    )
    a, b, g, d = weights.as_tuple()

    w = a * s_hat + b * r_hat + g * u_hat + d * (1.0 - l_hat)

    # Anti-sybil: drop validator di bawah minimum stake
    stakes_arr = np.asarray(stakes, dtype=float)
    w = np.where(stakes_arr >= min_stake, w, 0.0)

    # Jangan biarkan bobot nol total (fallback uniform)
    if w.sum() <= 0:
        return np.full_like(w, 1.0 / len(w))
    return w / w.sum()
