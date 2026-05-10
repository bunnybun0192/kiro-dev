"""Weighted random leader selection dengan seed VRF-lite.

Untuk simulasi/offline kita pakai hash(seed || round) sebagai pengganti VRF.
Dalam versi libp2p nyata, seed diambil dari previous block hash.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np


def _seed_to_uint64(seed: bytes, round_idx: int) -> int:
    h = hashlib.sha256(seed + round_idx.to_bytes(8, "big")).digest()
    return int.from_bytes(h[:8], "big")


class WeightedLeaderSelector:
    """Pilih leader dengan probabilitas sebanding weights, deterministik by seed."""

    def __init__(self, seed: bytes = b"powm-v1"):
        self.seed = seed

    def select(
        self,
        validator_ids: Sequence[str],
        weights: np.ndarray,
        round_idx: int,
    ) -> str:
        if len(validator_ids) != len(weights):
            raise ValueError("validator_ids & weights panjangnya beda")
        rng_seed = _seed_to_uint64(self.seed, round_idx)
        rng = np.random.default_rng(rng_seed)
        # Inverse-CDF sampling deterministik
        cdf = np.cumsum(weights)
        u = rng.random() * cdf[-1]
        idx = int(np.searchsorted(cdf, u, side="right"))
        idx = min(idx, len(validator_ids) - 1)
        return validator_ids[idx]

    def select_committee(
        self,
        validator_ids: Sequence[str],
        weights: np.ndarray,
        round_idx: int,
        k: int,
    ) -> list[str]:
        """Pilih k leader unik (tanpa pengulangan) untuk komite finality."""
        if k > len(validator_ids):
            raise ValueError("k melebihi jumlah validator")
        rng_seed = _seed_to_uint64(self.seed, round_idx)
        rng = np.random.default_rng(rng_seed)
        idx = rng.choice(
            len(validator_ids), size=k, replace=False, p=weights
        )
        return [validator_ids[i] for i in idx]
