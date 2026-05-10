"""Eksperimen pembuktian formula PoWM.

Jalankan: `python -m sim.prove`

Menghasilkan:
 - Laporan numerik di stdout (chi-square, korelasi, dll)
 - Plot PNG di artifacts/*.png
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from powm import ScoringWeights
from powm.validator import Validator, ValidatorMetrics
from sim.simulator import SimConfig, run as run_sim


ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


def banner(t: str) -> None:
    print("\n" + "=" * 70)
    print(t)
    print("=" * 70)


# ---------------------------------------------------------------------------
# EKSPERIMEN 1 - Fairness: frekuensi empiris ≈ bobot teoretis
# ---------------------------------------------------------------------------
def exp1_fairness() -> None:
    banner("EXP 1 - Fairness: leader-frequency ≈ composite weight")
    cfg = SimConfig(n_validators=30, n_rounds=20_000, seed=1)
    res = run_sim(cfg)
    n = cfg.n_rounds
    counts = np.array([res.leader_counts[v] for v in res.validator_ids])
    # Bandingkan dengan rata-rata bobot sepanjang simulasi
    # (karena bobot bergerak tiap ronde akibat reputasi & uptime)
    expected = res.avg_weights * n

    # Uji chi-square
    mask = expected >= 5  # syarat uji
    chi2, p = stats.chisquare(counts[mask], expected[mask])
    print(f"  chi2 = {chi2:.2f}   dof = {mask.sum() - 1}   p-value = {p:.4f}")
    print("  (p-value > 0.05 berarti distribusi TIDAK BEDA signifikan "
          "dengan bobot teoretis => formula FAIR)")

    # Korelasi Pearson
    r, pr = stats.pearsonr(res.avg_weights, counts / n)
    print(f"  Pearson corr = {r:.4f} (p={pr:.2e})")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(res.avg_weights, counts / n, alpha=0.7)
    lim = max(res.avg_weights.max(), (counts / n).max()) * 1.05
    ax.plot([0, lim], [0, lim], "r--", label="y = x (ideal)")
    ax.set_xlabel("Rata-rata bobot komposit W_i (teoretis)")
    ax.set_ylabel("Frekuensi empiris terpilih leader")
    ax.set_title(f"Exp1 Fairness — chi2 p={p:.3f}, r={r:.3f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "exp1_fairness.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# EKSPERIMEN 2 - Quality: komposit vs stake-only
# ---------------------------------------------------------------------------
def exp2_quality() -> None:
    banner("EXP 2 - Kualitas pemilihan: composite vs stake-only")
    rng = np.random.default_rng(7)
    # Bangun populasi: validator "kaya tapi buruk" vs "modest tapi bagus"
    vs: list[Validator] = []
    for i in range(50):
        if i < 10:
            stake = rng.uniform(5000, 10000)
            up = rng.uniform(0.55, 0.70)      # sering offline
            lat = rng.uniform(200, 400)       # lambat
        else:
            stake = rng.uniform(200, 1500)
            up = rng.uniform(0.95, 1.00)      # handal
            lat = rng.uniform(20, 80)
        vs.append(Validator(
            vid=f"v{i:03d}",
            metrics=ValidatorMetrics(stake=stake),
            true_uptime=up, true_latency_ms=lat,
        ))

    def quality_metric(result) -> float:
        """Rata-rata tertimbang uptime leader (makin tinggi makin baik)."""
        total = sum(result.leader_counts.values())
        q = 0.0
        for vid, cnt in result.leader_counts.items():
            v = next(v for v in vs if v.vid == vid)
            q += (cnt / total) * v.true_uptime
        return q

    # Komposit
    cfg_comp = SimConfig(
        n_validators=len(vs), n_rounds=8000, seed=2,
        weights=ScoringWeights(alpha=0.4, beta=0.25, gamma=0.20, delta=0.15),
    )
    res_comp = run_sim(cfg_comp, validators=[
        Validator(v.vid, ValidatorMetrics(stake=v.metrics.stake),
                  v.true_uptime, v.true_latency_ms) for v in vs
    ])
    # Stake-only
    cfg_stake = SimConfig(
        n_validators=len(vs), n_rounds=8000, seed=2,
        weights=ScoringWeights(alpha=1.0, beta=0.0, gamma=0.0, delta=0.0),
    )
    res_stake = run_sim(cfg_stake, validators=[
        Validator(v.vid, ValidatorMetrics(stake=v.metrics.stake),
                  v.true_uptime, v.true_latency_ms) for v in vs
    ])

    q_comp = quality_metric(res_comp)
    q_stake = quality_metric(res_stake)
    print(f"  avg leader-uptime  composite = {q_comp:.4f}")
    print(f"  avg leader-uptime  stake-only= {q_stake:.4f}")
    print(f"  improvement = +{(q_comp - q_stake) * 100:.2f} percentage points")

    # Plot: berapa % leader diambil 10 "bad actor"
    bad_ids = {v.vid for v in vs[:10]}
    bad_comp = sum(res_comp.leader_counts[v] for v in bad_ids) / cfg_comp.n_rounds
    bad_stake = sum(res_stake.leader_counts[v] for v in bad_ids) / cfg_stake.n_rounds
    print(f"  share leader oleh 10 high-stake-low-quality:")
    print(f"    composite = {bad_comp * 100:.1f}%")
    print(f"    stake-only= {bad_stake * 100:.1f}%")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["Stake-only", "Composite"], [bad_stake, bad_comp], color=["#cc5555", "#55a855"])
    ax.set_ylabel("Share leader oleh 10 validator buruk")
    ax.set_title("Exp2 — komposit menyaring validator buruk")
    for i, v in enumerate([bad_stake, bad_comp]):
        ax.text(i, v + 0.01, f"{v * 100:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "exp2_quality.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# EKSPERIMEN 3 - Byzantine resistance
# ---------------------------------------------------------------------------
def exp3_byzantine() -> None:
    banner("EXP 3 - Byzantine: attacker dengan stake tinggi kehilangan pengaruh")
    rng = np.random.default_rng(11)
    vs = []
    for i in range(30):
        if i < 3:
            vs.append(Validator(
                vid=f"A{i}",
                metrics=ValidatorMetrics(stake=8000),
                true_uptime=0.95, true_latency_ms=50,
                byzantine=True,
            ))
        else:
            vs.append(Validator(
                vid=f"h{i:03d}",
                metrics=ValidatorMetrics(stake=float(rng.uniform(500, 2500))),
                true_uptime=float(rng.uniform(0.95, 0.999)),
                true_latency_ms=float(rng.uniform(20, 80)),
            ))

    cfg = SimConfig(n_validators=len(vs), n_rounds=10_000, seed=3)
    res = run_sim(cfg, validators=vs)
    atk = [f"A{i}" for i in range(3)]
    share_early = 0.0  # diukur dari final_weights vs awal
    total = cfg.n_rounds
    atk_share = sum(res.leader_counts[a] for a in atk) / total
    atk_stake_share = sum(v.metrics.stake for v in vs if v.vid in atk) / \
                      sum(v.metrics.stake for v in vs)
    print(f"  stake attacker = {atk_stake_share * 100:.1f}% dari total")
    print(f"  leader-share attacker akhir simulasi = {atk_share * 100:.2f}%")
    print("  reputasi attacker:", {a: round(res.final_reputation[a], 2) for a in atk})
    assert atk_share < atk_stake_share, "reputation system gagal menurunkan pengaruh attacker"

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(["Stake share", "Leader share"], [atk_stake_share, atk_share],
           color=["#888", "#c0392b"])
    ax.set_title("Exp3 — attacker kehilangan pengaruh via reputation decay")
    for i, v in enumerate([atk_stake_share, atk_share]):
        ax.text(i, v + 0.005, f"{v * 100:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "exp3_byzantine.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# EKSPERIMEN 4 - Konvergensi reputasi
# ---------------------------------------------------------------------------
def exp4_convergence() -> None:
    banner("EXP 4 - Reputation tracker konvergen ke ground-truth quality")
    # Populasi heterogen uptime: dari 0.50 s/d 0.999
    rng = np.random.default_rng(5)
    vs = []
    for i in range(40):
        up = float(rng.uniform(0.50, 0.999))
        vs.append(Validator(
            vid=f"v{i:03d}",
            metrics=ValidatorMetrics(stake=float(rng.uniform(500, 2000))),
            true_uptime=up,
            true_latency_ms=float(rng.uniform(20, 100)),
        ))
    cfg = SimConfig(n_validators=40, n_rounds=8000, seed=5)
    res = run_sim(cfg, validators=vs)
    reps = np.array([res.final_reputation[v] for v in res.validator_ids])
    # Ground-truth = uptime (yang memang disinyal oleh heartbeat)
    gt = np.array([v.true_uptime for v in vs])
    r, p = stats.spearmanr(reps, gt)
    print(f"  Spearman(reputation, true_uptime) = {r:.3f} (p={p:.2e})")
    assert r > 0.8, "reputasi tidak berkorelasi dengan kualitas sebenarnya"

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(gt, reps, alpha=0.7)
    ax.set_xlabel("Ground-truth true_uptime")
    ax.set_ylabel("Reputation (EMA)")
    ax.set_title(f"Exp4 — Spearman r = {r:.3f}")
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "exp4_convergence.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# EKSPERIMEN 5 - Sybil resistance via min_stake threshold
# ---------------------------------------------------------------------------
def exp5_sybil() -> None:
    banner("EXP 5 - Sybil: threshold min_stake mematikan akun kecil")
    rng = np.random.default_rng(9)
    vs = []
    # 20 validator wajar + 200 sybil stake kecil
    for i in range(20):
        vs.append(Validator(f"h{i:03d}", ValidatorMetrics(stake=1000.0),
                            0.98, 40.0))
    for i in range(200):
        vs.append(Validator(f"s{i:03d}", ValidatorMetrics(stake=1.0),
                            0.95, 60.0))
    cfg_no = SimConfig(n_validators=len(vs), n_rounds=2000, seed=6, min_stake=0.0)
    cfg_th = SimConfig(n_validators=len(vs), n_rounds=2000, seed=6, min_stake=100.0)
    r0 = run_sim(cfg_no, validators=[Validator(v.vid, ValidatorMetrics(stake=v.metrics.stake),
                                               v.true_uptime, v.true_latency_ms) for v in vs])
    r1 = run_sim(cfg_th, validators=[Validator(v.vid, ValidatorMetrics(stake=v.metrics.stake),
                                               v.true_uptime, v.true_latency_ms) for v in vs])
    sybil_ids = {f"s{i:03d}" for i in range(200)}
    s0 = sum(r0.leader_counts[v] for v in sybil_ids) / cfg_no.n_rounds
    s1 = sum(r1.leader_counts[v] for v in sybil_ids) / cfg_th.n_rounds
    print(f"  sybil leader-share tanpa threshold  = {s0 * 100:.2f}%")
    print(f"  sybil leader-share dengan min_stake = {s1 * 100:.2f}%")
    assert s1 < s0 * 0.1, "threshold gagal menekan sybil"


if __name__ == "__main__":
    exp1_fairness()
    exp2_quality()
    exp3_byzantine()
    exp4_convergence()
    exp5_sybil()
    print(f"\nSemua plot disimpan di: {ARTIFACTS}")
