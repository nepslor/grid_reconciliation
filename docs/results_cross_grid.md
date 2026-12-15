# Cross-grid study with realistic loads: 27 sampled grids and 3 first-study grids

## Setup

**Loads** (`data-summer3`):
- Each building holds several real EKZ households. The household count is calibrated so that each grid's
  expected coincident peak equals its Swiss-PDGs design peak (`exp/assign_loads.py`).
- PV is installed on half of the buildings and sized for 42% self-consumption of the whole building.
- The root voltage is fixed at 1.0 pu.

**Grids:**
- 27 grids drawn by `exp/select_grids.py`: 3 per region × type, 15–45 loads each, all passing the consistency check.
- The 3 first-study grids that pass the same check. Jura-Urban 6421-119 is excluded.

**Forecasting setup:** as in `results_jnlr.md`.
- Observability: 50% of loads metered, transformer P/Q, and PMUs at the repo's 20% buses.
- Cross-validation: 4 folds of 2 weeks, giving 56 test days.
- Each arm draws 200 samples, and R3c is trained for 1000 steps.

**Arms:**
- **B1**: Gaussian bottom-up.
- **B2**: quantile-regression bottom-up.
- **R3a**: linearised projection.
- **R3e**: exact projection (`kkt_solver`, 2 iterations).
- **R3c**: CRPS-trained manifold map.

**Tables:** `exp/summarise_grids.py exp/results8-strat` (and `results8-first`).

## Main result

Gains are the mean daily change in voltage CRPS, as % of the base arm (negative = better). The CI comes from a bootstrap over grids, and p is a two-sided sign test.

| Comparison | Grids | Mean | 95% CI | Median | Grids improved | p |
|---|---|---|---|---|---|---|
| R3a vs B2 | 27 | −9.8 | [−13.1, −6.8] | −7.0 | 26/27 | 4e-7 |
| R3e vs R3a | 27 | 0.0 | [−0.0, +0.0] | 0.0 | 12/27 | 0.70 |
| **R3c vs R3a** | 27 | **−12.6** | [−15.9, −9.8] | −11.4 | **27/27** | 1.5e-8 |
| **R3c vs B2** | 27 | **−20.9** | [−25.5, −16.4] | −18.2 | **27/27** | 1.5e-8 |

The result is the same for the 18 grids whose summer |V| range is at least 2%: R3c vs R3a −12.6%, 18/18 grids. It also holds across every type and region. Mean R3c vs R3a by type: periurban −11.8%, rural −11.7%, urban −14.4%. By region: Alps −15.0%, Jura −10.5%, Midlands −12.5%.

**Main findings:**
- **Exact vs linearised projection:** the exact projection (R3e) adds nothing over the linearised one (R3a). With realistic loads, voltages stay within a few percent of nominal, where the power flow is close to linear.
- **R3c:** the CRPS-trained map gains about twice as much as the projection itself, and it never loses.

## Other scores (27 grids)

Each cell gives the median change in %, the 10–90% range over grids, and the number of grids improved.

| Score | R3c vs R3a | R3a vs B2 | R3c vs B2 |
|---|---|---|---|
| CRPS, all buses | −11.4 [−21.7, −3.1] 27/27 | −7.0 [−20.6, −1.0] 26/27 | −18.2 [−38.6, −7.6] 27/27 |
| CRPS, PMU buses | −10.8 [−20.1, −2.4] 27/27 | −6.8 [−26.2, −0.8] 27/27 | −18.9 [−39.2, −8.0] 27/27 |
| CRPS, other buses | −11.4 [−22.4, −3.3] 27/27 | −6.3 [−19.9, −1.0] 26/27 | −17.6 [−38.5, −7.5] 27/27 |
| Energy score | −11.4 [−22.3, −3.1] 27/27 | −7.8 [−21.1, −1.0] 26/27 | −18.5 [−40.3, −8.4] 27/27 |
| Variogram score | −13.2 [−30.7, −4.1] 27/27 | −19.5 [−40.1, −3.6] 27/27 | −29.7 [−55.8, −13.0] 27/27 |
| RMSE of the mean | −12.7 [−22.9, −4.0] 27/27 | −6.0 [−17.1, +0.1] 24/27 | −17.1 [−37.2, −9.3] 27/27 |
| 1% quantile loss | −6.0 [−16.6, +5.0] 20/27 | −7.5 [−20.2, +0.5] 24/27 | −15.7 [−35.5, +3.7] 23/27 |
| 99% quantile loss | −14.8 [−53.0, +7.0] 23/27 | −24.1 [−69.7, −4.1] 25/27 | −39.1 [−78.0, −11.1] 25/27 |
| Brier, low-voltage event | −17.3 [−39.3, +0.9] 23/27 | −1.0 [−12.5, +15.8] 14/27 | −12.2 [−42.7, +2.4] 23/27 |
| Brier, high-voltage event | −4.2 [−23.7, +3.2] 18/27 | −9.0 [−33.4, +0.8] 22/27 | −17.1 [−43.8, +0.9] 23/27 |

The event thresholds are grid-specific: the 5% quantile of the training-period minimum |V| for low voltage, and the 95% quantile of the maximum for high voltage. Projection alone does not improve the low-voltage Brier score (14/27); R3c does (23/27).

**Coverage of central intervals:** the mean over the 27 grids is shown, with the range in brackets. R3c is the closest to nominal and the most consistent across grids. All other arms are too narrow.

| Interval | B1 | B2 | R3a | R3e | R3c |
|---|---|---|---|---|---|
| 50% | 0.40 [0.27, 0.49] | 0.38 [0.26, 0.46] | 0.40 [0.30, 0.43] | 0.40 [0.30, 0.43] | **0.46** [0.42, 0.49] |
| 90% | 0.80 [0.62, 0.87] | 0.76 [0.58, 0.86] | 0.79 [0.65, 0.86] | 0.79 [0.65, 0.85] | **0.86** [0.83, 0.88] |

## Per grid (voltage CRPS, 1e-4 pu; gains in %)

| grid | loads | \|V\| range (%) | B2 | R3a | R3c | R3a vs B2 | R3c vs R3a | R3c vs B2 |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Alps-Periurban 5203-1_0_3 | 44 | 1.9 | 4.71 | 4.74 | 4.08 | +0.7 | −13.8 | −13.2 |
| Alps-Periurban 6011-1_0_4 | 34 | 2.9 | 4.00 | 3.72 | 3.36 | −7.0 | −9.7 | −16.0 |
| Alps-Periurban 617-1_1_3 | 33 | 2.1 | 6.62 | 4.40 | 3.90 | −33.5 | −11.4 | −41.1 |
| Jura-Periurban 6413-2_0_4 | 42 | 4.4 | 12.87 | 12.04 | 10.86 | −6.4 | −9.8 | −15.6 |
| Jura-Periurban 6437-1_1_4 | 34 | 0.7 | 1.54 | 1.31 | 1.20 | −14.9 | −8.4 | −22.1 |
| Jura-Periurban 6487-17_2_2 | 21 | 4.2 | 7.39 | 7.19 | 5.69 | −2.8 | −20.8 | −23.0 |
| Midlands-Periurban 177-20_0_4 | 28 | 1.9 | 5.54 | 4.16 | 3.49 | −24.9 | −16.1 | −37.0 |
| Midlands-Periurban 2206-5_0_5 | 43 | 3.5 | 7.42 | 6.30 | 5.39 | −15.1 | −14.5 | −27.4 |
| Midlands-Periurban 5746-1_2_3 | 25 | 3.1 | 10.16 | 9.68 | 9.49 | −4.7 | −2.1 | −6.7 |
| Alps-Rural 1098-13_1_2 | 30 | 2.4 | 6.58 | 6.56 | 6.30 | −0.4 | −3.9 | −4.2 |
| Alps-Rural 1098-9_0_2 | 38 | 3.1 | 7.83 | 7.37 | 6.74 | −5.8 | −8.6 | −13.9 |
| Alps-Rural 1132-3_0_5 | 20 | 2.3 | 9.47 | 7.93 | 6.10 | −16.3 | −23.1 | −35.6 |
| Jura-Rural 446-13_0_2 | 18 | 0.9 | 2.32 | 1.94 | 1.72 | −16.3 | −11.5 | −26.0 |
| Jura-Rural 6745-2_0_1 | 35 | 1.4 | 3.32 | 3.14 | 3.05 | −5.5 | −3.0 | −8.3 |
| Jura-Rural 6784-5_0_2 | 32 | 3.8 | 7.38 | 7.19 | 6.71 | −2.6 | −6.7 | −9.1 |
| Midlands-Rural 1085-13_0_3 | 30 | 1.3 | 3.15 | 2.90 | 2.49 | −8.1 | −14.0 | −20.9 |
| Midlands-Rural 2406-6_0_2 | 22 | 2.7 | 6.86 | 6.79 | 6.13 | −1.1 | −9.7 | −10.6 |
| Midlands-Rural 4282-8_0_4 | 15 | 3.8 | 14.29 | 10.52 | 7.89 | −26.3 | −25.0 | −44.8 |
| Alps-Urban 5091-7_0_4 | 19 | 2.6 | 8.38 | 6.89 | 4.06 | −17.7 | −41.1 | −51.5 |
| Alps-Urban 5236-21_1_2 | 23 | 2.1 | 5.33 | 4.62 | 4.50 | −13.3 | −2.5 | −15.4 |
| Alps-Urban 6248-50_0_4 | 20 | 1.8 | 5.15 | 4.44 | 3.52 | −13.7 | −20.8 | −31.6 |
| Jura-Urban 2824-6_0_3 | 33 | 3.2 | 7.63 | 7.54 | 6.73 | −1.2 | −10.7 | −11.7 |
| Jura-Urban 6421-71_0_6 | 34 | 3.9 | 4.45 | 3.99 | 3.64 | −10.3 | −8.7 | −18.2 |
| Jura-Urban 6436-8_0_4 | 41 | 2.2 | 4.45 | 4.23 | 3.59 | −5.0 | −15.1 | −19.3 |
| Midlands-Urban 1024-20_0_3 | 39 | 4.3 | 13.50 | 13.39 | 12.97 | −0.8 | −3.1 | −3.9 |
| Midlands-Urban 152-9_1_3 | 26 | 1.7 | 3.39 | 3.24 | 2.73 | −4.5 | −15.7 | −19.5 |
| Midlands-Urban 2701-193_0_4 | 38 | 1.0 | 2.70 | 2.51 | 2.21 | −7.0 | −12.0 | −18.1 |

## First-study grids with realistic loads

The repo-load values are from `results_jnlr.md`, for comparison.

| Grid | B2 | R3a | R3c | R3c vs R3a | R3c vs B2 | R3c vs R3a, repo loads |
|---|---|---|---|---|---|---|
| Alps-Periurban 5238-11 | 2.45 | 2.01 | 1.74 | −13.1 | −28.8 | −7.7 |
| Midlands-Rural 980-3 | 6.58 | 6.62 | 6.23 | −5.8 | −5.3 | about −5 |
| Midlands-Urban 351-277 | 4.14 | 3.86 | 3.08 | −20.2 | −25.5 | about −5 |

The ranking is the same as with repo loads, and the R3c gain is as large or larger. The 90% coverage of B2 / R3a / R3c is:
- Alps-Periurban 5238-11: 0.65 / 0.77 / 0.87
- Midlands-Rural 980-3: 0.82 / 0.84 / 0.85
- Midlands-Urban 351-277: 0.75 / 0.79 / 0.86

## What the gains depend on

**Grid features:** none of the measured features explains much of the variation (Spearman over the 27 grids):
- **Number of loads:** the only borderline feature. Larger grids gain somewhat less with R3c vs B2 (ρ = +0.42, p = 0.03).
- **PMUs, buses, voltage spread, PV per peak load:** all |ρ| ≤ 0.33 and p ≥ 0.09.

**Allocation error:** unmetered load is split by annual-energy share; that split is wrong by 74% of the unmetered load (median relative RMS error, 19–83%). The size of that error does not predict R3c's gain (ρ = +0.18, p = 0.37; daytime only: ρ = −0.26, p = 0.19). R3c's advantage is therefore not just a better fixed split.

## Modelling assumption: 15-minute averages

All quantities are 15-minute interval averages. The EKZ meters record 15-minute energy, and the scenario solves
one power flow per step on the average P and Q. The voltages and angles (truth and PMU forecasts) are therefore
consistent with the averaged injections by construction. Real sensors see fluctuations within the interval.

`exp/check_averaging.py` tests this by splitting each step into 15 one-minute steps:
- **Loads:** each building fluctuates independently around its interval mean.
- **PV:** one factor for the whole feeder, like a passing cloud.

The variability model is assumed, because no sub-15-minute data is available. Gaps are in 1e-4 pu, over all
non-root buses and summer steps:

| Grid | Variability | Averaged readings: p99 / max | Single snapshot: p99 / max | R3c CRPS |
|---|---|---|---|---|
| Jura-Periurban 6413-2 | moderate (load CV 0.3, PV CV 0.2) | 0.20 / 0.54 | 50 / 206 | 10.9 |
| Jura-Periurban 6413-2 | extreme (load CV 1.0, PV CV 0.5) | 1.29 / 3.18 | 134 / 428 | 10.9 |
| Midlands-Rural 4282-8 | moderate | 0.18 / 0.61 | 47 / 134 | 7.9 |
| Midlands-Rural 4282-8 | extreme | 1.17 / 4.14 | 122 / 397 | 7.9 |

"Averaged readings" compares the mean of the one-minute voltages with the voltage at mean power. This is what an
averaging sensor sees versus what we assume. The gap is second order: a few percent of the forecast CRPS for
moderate variability, and at most about 15% of it in the extreme case's tail. Projecting 15-minute forecasts
onto the 15-minute power-flow manifold is therefore justified, for the same near-linearity that makes R3e no
better than R3a.

"Single snapshot" compares one unaveraged one-minute reading with the same reference. That gap is first order:
0.5–1.3% at p99, larger than the forecast error. PMU or smart-meter voltages must therefore be averaged over each
interval before use. This averaging gap is also a lower bound for the measurement error in a realistic-sensor
scenario.

## Caveats

- **Root voltage:** fixed at 1.0 pu. Summer |V| ranges are 0.7–4.4%, so absolute CRPS values are small (1.2–14e-4 pu). Variation from the medium-voltage side would add a common component that no LV measurement except a PMU sees.
- **20 kV bus in the PMU list:** in Alps-Urban 5091-7, Jura-Rural 6745-2, Jura-Rural 6784-5 and Midlands-Periurban 177-20, the repo's 20% PMU list includes the transformer's 20 kV bus, which is not in our LV model. It is dropped, so these grids have 3, 8, 6 and 8 PMUs. The fix was made on the server during the run and committed unchanged in `ef19e43`.
- **Cross-validation:** blocked, not rolling-origin, as in the earlier studies.
- **Constant meter in 5203-1:** load 19 of Alps-Periurban 5203-1 is a single apartment that reads zero all summer 2024 (1.16 MWh in 2023), apart from four 4 W readings in fold 0's test period. It is constant in every block of fold 0's training data, and in two 4-hour blocks of the other folds. The first attempt divided by its zero spread and stopped. The run used guards that act only on exactly constant series (committed unchanged in `ef19e43`):
  - unit scale when standardising,
  - a per-entry ridge in the R3a weights.

  No other load in the 30 grids is constant in any training block, so the other 29 grids give the same results with or without the guards. Without 5203-1, R3c still beats R3a on 26/26 grids (−12.6%).
- **Compute:** 9.1 h of process time for the 30 grids (median 17 min per grid, longest 55 min).
