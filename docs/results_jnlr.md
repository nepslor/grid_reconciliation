# Partial observability with JNLR: exact projection (R3e) and CRPS-trained manifold map (R3c)

Same setup as `results_partial_obs.md`: summer PV with 42% self-consumption sizing, 50% of loads metered, transformer P/Q, and PMUs at the repo's 20% buses. There are 4 folds of 2 weeks each, giving 56 test days. Each arm draws 200 samples per forecast, and R3c is trained for 1000 steps. The full tables are made by `exp/summarise_jnlr.py exp/results6-jnlr`.

Arms:
- **B1**: Gaussian bottom-up.
- **B2**: quantile-regression (QR) bottom-up.
- **R3a**: projection that linearises the power flow around the forecast mean (weighted least squares, Z-bus sensitivities).
- **R3e**: exact nonlinear projection with `jnlr.reconcile.make_solver` (4 iterations in this run), in standardised coordinates. Later runs use `exp/kkt_solver.py`: the same algorithm with a reverse-mode Jacobian and 2 iterations, which changes CRPS by about 0.01%.
- **R3c**: `CRPSManifoldMap`, a ManifoldMap that predicts latent injections for each sample and is trained on the CRPS of the voltages it decodes. Its output goes through the exact power flow.

## Voltage CRPS (1e-4 pu), all non-root buses

| Grid | B1 | B2 | R3a | R3e | R3c | Full metering, arm 2'c (results4) | Gap closed by R3a / R3c |
|---|---|---|---|---|---|---|---|
| Alps-Periurban | 4.581 | 4.565 | 3.730 | 3.729 | **3.442** | 3.422 | 73% / 98% |
| Jura-Urban | 46.46 | 45.15 | 41.50 | 41.20 | **39.36** | 40.14 | 73% / 116% |
| Midlands-Urban | 4.452 | 4.424 | 4.108 | 4.108 | **3.897** | 3.881 | 58% / 97% |
| Midlands-Rural | 10.78 | 10.69 | 10.11 | 10.10 | **9.608** | 9.867 | 71% / 131% |

Gap closed = (B2 − arm) / (B2 − full metering). The full-metering arm has no reconciliation and used 400 samples, so a gap closed above 100% is possible.

## Relative to R3a (mean daily difference, 95% bootstrap CI over days; negative = better)

| Grid | Arm | CRPS all | CRPS at PMU buses | CRPS other buses | Energy score | 99% q-loss | Under-V Brier | Over-V Brier |
|---|---|---|---|---|---|---|---|---|
| Alps | R3e | −0.0 | +0.0 | −0.1 | −0.0 | +0.0 | +0.0 | −0.0 |
| Alps | R3c | **−7.7** [−9.7,−5.8] | −7.1 | −7.8 | −6.3 | −15.5 | −1.3 [−2.9,+0.3] | +1.1 [−2.8,+4.9] |
| Jura | R3e | −0.7 [−0.9,−0.5] | −0.6 | −0.7 | −0.8 | −5.8 | −0.2 | −2.4 |
| Jura | R3c | **−5.2** [−6.3,−4.0] | −4.6 | −5.3 | −5.1 | −14.6 | −13.5 | −7.5 |
| M-Urban | R3e | −0.0 | +0.0 | −0.0 | +0.0 | −0.6 | +0.2 | −0.5 |
| M-Urban | R3c | **−5.2** [−6.7,−3.7] | −6.2 | −4.8 | −5.1 | −13.7 | −7.9 | −6.0 |
| M-Rural | R3e | −0.1 | −0.0 | −0.1 | −0.1 | −0.2 | −0.3 | −0.7 |
| M-Rural | R3c | **−4.9** [−6.5,−3.3] | −5.3 | −4.9 | −4.3 | −5.1 [−12.1,+2.3] | −16.4 | −3.6 |

R3c vs B2: CRPS changes by −24.6% (Alps), −12.8% (Jura), −11.9% (Midlands-Urban) and −10.1% (Midlands-Rural). All the CIs exclude 0.

## Calibration

| Coverage | B1 | B2 | R3a | R3e | R3c |
|---|---|---|---|---|---|
| 90% interval | 0.72–0.83 | 0.73–0.80 | 0.81–0.83 | 0.81–0.83 | 0.86–0.87 |
| 50% interval | 0.30–0.43 | 0.27–0.40 | 0.40–0.43 | 0.40–0.43 | 0.46–0.48 |

## Findings

1. **The exact projection adds almost nothing over the linearised one.** R3e is within 0.1% of R3a on three grids. On Jura, the grid with the largest voltage swings, it is 0.7% better, with gains concentrated in the upper tail: 99% q-loss −5.8%, over-voltage Brier −2.4%. The constraint is met to 1e-9 or better (in sd units), so the near-tie is real and not a solver artefact. With these PMU and transformer constraints, the power flow is close to linear over the spread of the samples.
2. **Training the map on CRPS is what helps.** R3c beats R3a by 4.9–7.7% CRPS on every grid. It also improves the energy score, the variogram score, upper-tail quantile losses and event Brier scores, the last most clearly on Jura and Rural: under-voltage −13.5% and −16.4%. It roughly matches full metering on Alps and Midlands-Urban and beats it on Jura and Rural.
3. **Coverage is better but still a little low.** All projections reduce the under-dispersion of the bottom-up arms, R3c the most, but its 90% intervals still cover only 86–87%.
4. **Cost.** A full run took about 1.5–2 h per fold on the larger grids. R3e dominates the test time because it solves one Gauss-Newton problem per sample. R3c costs 16–46 min of training per fold and then a single forward pass plus one power-flow solve per sample.

Caveats:
- The full-metering reference comes from a different run (results4, 400 samples).
- R3c's model selection uses held-out training days (every 7th), never the test days.
- 56 test days in one summer; the bootstrap is over days and ignores dependence between days.
