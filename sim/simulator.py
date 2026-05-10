"""Offline simulator untuk PoWM.

N validator virtual, R ronde. Tiap ronde:
 1. Setiap validator memancarkan heartbeat (sukses ~ true_uptime)
 2. Setiap validator memancarkan ping RTT ~ N(true_latency, sigma)
 3. Hitung bobot komposit W_i
 4. Pilih leader via WeightedLeaderSelector
 5. Leader "produce block":
       - valid  -> reputation +
       - miss   -> reputation -
       - byz    -> reputation -- (slashing)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from powm import (
    ScoringWeights,
    WeightedLeaderSelector,
    compute_composite_scores,
)
from powm.reputation import ReputationTracker, ReputationParams
from powm.validator import Validator, ValidatorMetrics


@dataclass
class SimConfig:
    n_validators: int = 50
    n_rounds: int = 5000
    weights: ScoringWeights = field(default_factory=ScoringWeights)
    min_stake: float = 0.0
    seed: int = 42
    latency_sigma_ms: float = 10.0
    rep_params: ReputationParams = field(default_factory=ReputationParams)


@dataclass
class SimResult:
    validator_ids: list[str]
    leader_counts: dict[str, int]
    final_weights: np.ndarray
    avg_weights: np.ndarray            # rata-rata bobot sepanjang simulasi
    final_reputation: dict[str, float]
    stakes: np.ndarray
    true_uptimes: np.ndarray
    true_latencies: np.ndarray
    byzantine_mask: np.ndarray


def _spawn_validators(cfg: SimConfig, rng: np.random.Generator) -> list[Validator]:
    """Buat validator heterogen: stake Pareto, uptime Beta, latency LogNormal."""
    vs = []
    stakes = rng.pareto(2.0, cfg.n_validators) * 500 + 100
    true_uptimes = np.clip(rng.beta(9, 1, cfg.n_validators), 0.5, 1.0)
    true_lats = np.clip(rng.lognormal(3.5, 0.6, cfg.n_validators), 10, 500)
    for i in range(cfg.n_validators):
        vs.append(
            Validator(
                vid=f"v{i:03d}",
                metrics=ValidatorMetrics(stake=float(stakes[i])),
                true_uptime=float(true_uptimes[i]),
                true_latency_ms=float(true_lats[i]),
                byzantine=False,
            )
        )
    return vs


def run(
    cfg: SimConfig,
    validators: list[Validator] | None = None,
) -> SimResult:
    rng = np.random.default_rng(cfg.seed)
    if validators is None:
        validators = _spawn_validators(cfg, rng)
    ids = [v.vid for v in validators]
    rep = ReputationTracker(params=cfg.rep_params)
    for v in validators:
        rep.ensure(v.vid)
    selector = WeightedLeaderSelector(seed=b"powm-sim")
    leader_counts: dict[str, int] = {v.vid: 0 for v in validators}
    avg_weights_accum = np.zeros(len(validators), dtype=float)

    for r in range(cfg.n_rounds):
        # 1. Heartbeat & latency sampling
        for v in validators:
            present = rng.random() < v.true_uptime
            v.metrics.record_heartbeat(present)
            rtt = max(1.0, rng.normal(v.true_latency_ms, cfg.latency_sigma_ms))
            v.metrics.record_latency(rtt)

        # 2. Bobot komposit
        stakes = [v.metrics.stake for v in validators]
        reps = rep.snapshot(ids)
        uptimes = [v.metrics.uptime for v in validators]
        lats = [v.metrics.median_latency_ms for v in validators]
        weights = compute_composite_scores(
            stakes, reps, uptimes, lats,
            weights=cfg.weights, min_stake=cfg.min_stake,
        )
        avg_weights_accum += weights

        # 3. Pilih leader
        leader = selector.select(ids, weights, r)
        leader_counts[leader] += 1

        # 4. Update reputasi dari heartbeat (semua validator diamati peer)
        for v in validators:
            hb_last = v.metrics.heartbeat_window[-1]
            if hb_last == 1:
                rep.on_valid_block(v.vid)  # "passive" reward: node hidup & cepat
            else:
                rep.on_missed_slot(v.vid)

        # 5. Hasil produksi block: probabilitas sukses ~ true_uptime leader
        v_leader = next(v for v in validators if v.vid == leader)
        if v_leader.byzantine and rng.random() < 0.5:
            rep.on_byzantine(leader)
        elif rng.random() >= v_leader.true_uptime:
            rep.on_missed_slot(leader)
        # sukses -> sudah mendapat passive reward di atas

    final_weights = compute_composite_scores(
        [v.metrics.stake for v in validators],
        rep.snapshot(ids),
        [v.metrics.uptime for v in validators],
        [v.metrics.median_latency_ms for v in validators],
        weights=cfg.weights, min_stake=cfg.min_stake,
    )

    return SimResult(
        validator_ids=ids,
        leader_counts=leader_counts,
        final_weights=final_weights,
        avg_weights=avg_weights_accum / cfg.n_rounds,
        final_reputation={v: rep.get(v) for v in ids},
        stakes=np.array([v.metrics.stake for v in validators]),
        true_uptimes=np.array([v.true_uptime for v in validators]),
        true_latencies=np.array([v.true_latency_ms for v in validators]),
        byzantine_mask=np.array([v.byzantine for v in validators]),
    )
