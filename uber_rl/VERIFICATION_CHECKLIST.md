# Chapter 4 & 5 — Numeric Verification Checklist

Every numeric claim in the drafted Methodology (Ch. 4) and Results (Ch. 5),
cross-checked against the committed source. Status legend:

- ✅ **JSON** — verified against a committed `results/metrics/*.json` (exact).
- 🟡 **TERMINAL** — taken from terminal output pasted during development; the
  source JSON is **not committed** to any branch. Re-evaluate to lock if needed.
- ⚙️ **CONFIG/CODE** — verified against `config.py` / `train.py` / source code.
- 📝 **ARTICLE** — taken from the published article (Phase 1).

---

## Chapter 4 — Methodology

### 4.2 Environment (⚙️ config.py)
| Claim | Value | Status |
|-------|-------|--------|
| Grid side N | 10 | ⚙️ |
| Passenger / parcel slots | 2 / 2 | ⚙️ |
| Passenger spawn prob | 0.02/step | ⚙️ |
| Parcel spawn prob | 0.10/step | ⚙️ |
| Shift budget T | 300 | ⚙️ |
| Traffic multipliers | 1 / 2 / 3 | ⚙️ |
| Corridor spacing | every 5 cells | ⚙️ |
| Max passengers / parcels on board | 1 / unbounded | ⚙️ |
| 20×20 explored then dropped | qualitative | ⚙️ (commit history) |

### 4.3 Observation & Action (⚙️ code)
| Claim | Value | Status |
|-------|-------|--------|
| Observation size (baseline) | 130 | ⚙️ |
| Observation size (patience on) | 134 | ⚙️ |
| Per-slot dims (baseline / patience) | 7 / 8 | ⚙️ |
| Traffic grid dims | 100 | ⚙️ |
| Action space | 4 (up/down/left/right) | ⚙️ |

### 4.4 Reward (⚙️ config.py)
| Claim | Value | Status |
|-------|-------|--------|
| Passenger delivery reward | 20 | ⚙️ |
| Parcel delivery reward (stochastic) | 15 | ⚙️ |
| Tiered step penalties | −0.40 / −0.20 / −0.10 | ⚙️ |
| Flat penalty (ablation) | −0.20 | ⚙️ |
| Passenger cancelled penalty | −10 | ⚙️ |
| Parcel expired penalty (final) | −5 | ⚙️ |
| Passenger patience (final) | 30 | ⚙️ |
| Parcel carry deadline (final) | 80 | ⚙️ |

### 4.5 PPO (⚙️ train.py)
| Claim | Value | Status |
|-------|-------|--------|
| Net arch | MLP [512, 512] | ⚙️ |
| Parallel envs | 64 | ⚙️ |
| Rollout length | 4096 | ⚙️ |
| Epochs | 10 | ⚙️ |
| Minibatch | 1024 | ⚙️ |
| Learning rate | 3e-4 | ⚙️ |
| Gamma | 0.99 | ⚙️ |
| Entropy coef | 0.01 | ⚙️ |
| Budget (single / mixed) | 50M / 100M | ⚙️ |

### 4.7 Economic model (⚙️ config.py)
| Claim | Value | Status |
|-------|-------|--------|
| Passenger base fare | 5.0 | ⚙️ |
| Passenger per-distance fare | 1.0 | ⚙️ |
| Parcel flat fee | 6.0 | ⚙️ |
| Operating cost per tile | 0.3 | ⚙️ |
| Eval episodes | 100 | ⚙️ |
| Bootstrap resamples | 10,000 | ⚙️ |

---

## Chapter 5 — Results

### 5.2 Reward sweep (📝 ARTICLE — Phase 1)
| Claim | Value | Status |
|-------|-------|--------|
| Sweep grid | 3×3×3 → 24 valid | 📝 |
| Seeds per config / total runs | 3 / 72 | 📝 |
| Delivery-rate range | 93.0–97.1% | 📝 |
| Passenger-shielding (n, R, E, δpax, δpar) | 6, 47.10, 24.9%, 198.0%, 69.2% | 📝 |
| Parcel-hoarding | 11, 43.43, 31.4%, 5.0%, 181.8% | 📝 |
| Balanced co-modal | 7, 43.26, 40.2%, 0.6%, 82.3% | 📝 |
| NOTE: parcel reward in article = **10** (vs 15 stochastic) | | 📝 ⚠️ flag in methodology |

### 5.3 Viability (✅ JSON + significance_report.json)
| Claim | Value | Status |
|-------|-------|--------|
| People: Random | −91.15 ± 27.84 | ✅ |
| People: Greedy | 16.32 ± 41.59 | ✅ |
| People: PPO | 45.94 ± 39.87 | ✅ |
| People: PPO vs Greedy | +29.6, p<0.01, d=0.72 | ✅ |
| Parcels: Random | −89.82 ± 23.78 | ✅ |
| Parcels: Greedy | 111.01 ± 23.97 | ✅ |
| Parcels: PPO | 132.73 ± 50.86 | ✅ |
| Parcels: PPO vs Greedy | +21.7, p<0.01, d=0.54 | ✅ |
| Mixed: Random | −68.32 ± 27.30 | ✅ |
| Mixed: Greedy | 167.54 ± 28.76 | ✅ |
| Mixed: PPO | 171.52 ± 59.52 | ✅ |
| Mixed: PPO vs Greedy | +4.0, p=0.50, d=0.09 | ✅ |
| People delivery rate | 89.6% | ✅ |
| Parcels delivery rate | 80.6% | ✅ |
| Mixed pax / parc / comb rate | 86.7% / 70.6% / 78.7% | ✅ |
| PPO mixed std vs greedy | 59.5 vs 28.8 | ✅ |

### 5.4 Fleet comparison (✅ JSON)
| Claim | Value | Status |
|-------|-------|--------|
| Mixed passengers delivered | 5.89 | ✅ |
| Mixed parcels delivered | 7.20 | ✅ |
| Mixed total deliveries | 13.09 | ✅ |
| Dedicated total (6.94 + 12.83) | 19.77 | ✅ |
| Dedicated per vehicle | 9.88 | ✅ (19.77/2) |
| Per-vehicle advantage | +32.4% | ✅ (13.09/9.88−1) |
| Mixed empty driving | 29.1% | ✅ |
| Dedicated empty avg (73.0+37.2)/2 | 55.1% | ✅ |
| Mixed emissions/delivery | 21.16 | ✅ |
| Dedicated emissions/delivery | 24.23 | ✅ recomputed |
| Emissions advantage | −12.7% | ✅ recomputed |
| Mixed profit | 44.61 | ✅ |
| Dedicated profit (6.36 + 8.15) | 14.50 | ✅ recomputed |
| Dedicated profit per vehicle | 7.25 | ✅ recomputed |
| Profit advantage | +515.1% | ✅ recomputed |

> **Dedicated emissions/delivery (24.23) confirmed:** recomputed as
> (people 249.5 + parcels 229.4 dist/shift) / (6.94 + 12.83 deliv) = 24.23,
> giving a −12.7% advantage for mixed (21.16). Profit: dedicated 6.36 + 8.15 =
> 14.50 total, 7.25/vehicle; mixed 44.61 → +515.1%. All reproduce exactly.

### 5.5 Mechanism / detour (✅ JSON)
| Claim | Value | Status |
|-------|-------|--------|
| Parcels-only parcel detour | 155% (155.3) | ✅ |
| Mixed parcel detour | 279% (279.4) | ✅ |
| Mixed passenger detour | 58% (57.8) | ✅ |

### 5.6 Tiered vs Flat ablation
| Claim | Tiered | Flat | Status |
|-------|--------|------|--------|
| Parcel detour | 279% | 190% | tiered ✅ / flat 🟡 |
| Empty driving | 29.1% | 35.7% | tiered ✅ / flat 🟡 |
| Passenger wait | 12.6 | 16.3 | tiered ✅ / flat 🟡 |
| Passenger detour | 58% | 51% | tiered ✅ / flat 🟡 |
| Passenger delivery | 86.7% | 87.8% | tiered ✅ / flat 🟡 |
| Parcel delivery | 70.6% | 72.3% | tiered ✅ / flat 🟡 |
| Combined delivery | 78.7% | 80.0% | tiered ✅ / flat 🟡 |

> **⚠️ ACTION REQUIRED:** the flat-penalty JSON (`g10_p2_par2_flat_mixed_*.json`)
> is **not committed on any branch**. The flat column rests on pasted terminal
> output. Re-run with `USE_FLAT_PENALTY=True` → `python evaluate.py`, then commit
> the resulting JSON, to lock these seven numbers.

### 5.7 Patience journey (✅ JSON — all 10 runs committed)
| Run | Config | Parcel rate | Detour | Expiry | Cancel | Reward | Status |
|-----|--------|-------------|--------|--------|--------|--------|--------|
| Baseline (off) | carry40/exp−8 | 68.5% | 302% | — | — | 165.19 | ✅ |
| 1. carry40/exp−8 | 50M | 31.9% | 655% | 28.1% | 9.7% | 27.36 | ✅ |
| 2. carry60/exp−8 (10M) | partial | 30.8% | 928% | 23.5% | 9.8% | 33.54 | ✅ |
| 2b. carry60/exp−8 (50M) | | 29.9% | 946% | 23.8% | 4.4% | 47.05 | ✅ |
| 3. locker50/carry200/exp−2 | 50M | 22.2% | 2026% | 56.3% | 9.2% | 67.53 | ✅ |
| 4. locker50/carry200/exp−5 | 100M | 67.6% | 601% | 10.2% | 8.2% | 158.70 | ✅ |
| 5. +stay tiered | 100M | 13.0% | 2203% | 69.8% | 4.7% | 88.62 | ✅ |
| 5b. +stay flat | 100M | 12.1% | 2012% | 71.2% | 6.6% | 80.74 | ✅ |
| 6. FINAL pax30/carry80 | 100M | 28.1% | 1329% | 21.2% | 4.0% | 107.63 | ✅ |
| 7. variant pax50/carry80 | 100M | 30.7% | 1346% | 22.7% | 0.9% | 113.73 | ✅ |

> Note: 5.7 prose quotes empty-driving 64.0% (run 1) and 59.4% (run 2b) — both ✅.
> The stay-action main-results run (107.84, parc 15.4%, detour 1454%) is ✅ JSON.

---

## Summary of actions needed

1. **🟡 Flat-penalty ablation (5.6):** re-run `USE_FLAT_PENALTY=True` + `evaluate.py`,
   commit `g10_p2_par2_flat_mixed_*.json` to lock the 7 flat numbers. This is the
   **only** remaining unverified group.
2. **⚠️ Methodology note:** state explicitly that the article (Phase 1) used a
   parcel delivery reward of 10, while the stochastic system uses 15.
3. Everything else (✅) is locked to committed JSON / config / code, including all
   fleet-comparison derived figures (recomputed) and the full 10-run patience journey.
