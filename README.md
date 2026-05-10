# PoWM — Proof of Weighted Merit

Konsensus blockchain eksperimental dengan **skor komposit**:

```
W_i = α·Ŝ_i + β·R̂_i + γ·Û_i + δ·(1 − L̂_i)
      stake   reputasi  uptime   latensi
α + β + γ + δ = 1   (default 0.40 / 0.25 / 0.20 / 0.15)
```

Leader per ronde dipilih dengan **weighted random selection** (seed VRF-lite).

## Struktur

```
powm/         inti algoritma (scoring, reputation, validator, leader)
sim/          simulator offline + 5 eksperimen pembuktian
node/         node real di atas py-libp2p (gossipsub)
scripts/      orkestrasi multi-node
tests/        unit tests
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Jalankan bukti formula (offline, cepat)

```bash
python -m sim.prove
```

Output:
1. **Exp1 Fairness** — chi-square: frekuensi leader ≈ bobot teoretis.
2. **Exp2 Quality** — komposit > stake-only dalam menyaring validator buruk.
3. **Exp3 Byzantine** — attacker high-stake kehilangan leader-share.
4. **Exp4 Convergence** — reputasi (EMA) berkorelasi kuat dengan ground-truth.
5. **Exp5 Sybil** — `min_stake` threshold memblok 200 akun palsu.

Plot PNG → `artifacts/`.

## Jalankan multi-node libp2p (simulasi beberapa VM)

```bash
python scripts/run_multinode.py --n 4 --duration 60
```

Tiap node adalah proses Python terpisah, berkomunikasi via TCP + gossipsub,
menghitung bobot komposit lokal, dan memilih leader tiap slot 2 detik.

Log per node → `artifacts/node_v*.log`.

## Unit test

```bash
pytest -q
```
