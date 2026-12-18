# grid_reconciliation

Probabilistic voltage forecasting on LV feeders: bottom-up sampling of load injections through an AC power flow,
versus reconciliation of joint forecasts onto the power-flow manifold (weighted projection, exact projection with
[JNLR](https://github.com/supsi-dacd-isaac/JNLR), and a projection map trained on CRPS).

Feeders: four LV grids from [synthetic-grids](https://github.com/mohammadrayati/synthetic-grids)
(Alps-Periurban, Jura-Urban, Midlands-Urban, Midlands-Rural). Loads are replaced with real smart-meter series from
the ETH/EKZ dataset (summer 2024) and rooftop PV is added with pvlib from MeteoSwiss station data.

## Setup
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt     # includes JNLR, pinned to a commit on its `learn` branch
./scripts/get_data.sh                          # downloads ~2.2 GB, needs ~35 GB of disk, builds the scenario
```
`get_data.sh` is idempotent and verifies the EKZ archive's md5. The scenario build is deterministic (seed 0).

## Data pipeline (`scripts/get_data.sh`)
| Output | Source | Built by |
|---|---|---|
| `data/` | synthetic-grids archive (Google Drive, via the repo's `download_data.py`, pinned commit) | – |
| `data-ekz/ekz_net.npz` | ETH/EKZ smart meters, Zenodo [10.5281/zenodo.21398768](https://doi.org/10.5281/zenodo.21398768) | `exp/build_ekz_store.py` |
| `data-meteo/` | MeteoSwiss SwissMetNet 10-min data (open data, data.geo.admin.ch) | – |
| `data-summer2-scr42/` | summer 2024 scenario, first study (repo loads) | `exp/build_summer2.py --loads repo` |
| `data-summer3/` | summer 2024 scenario, realistic loads | `exp/build_summer2.py` |
| `data-abl-pv{00,25,50,75,100}/` | ablation: the same scenario at 0–100% PV, nested (pv50 = `data-summer3`) | `exp/run_ablation.py build` |

Loads (`assign_loads.py`, default since the first study). Each grid load is a building, populated with
several real EKZ households (apartments and single-family houses without PV, stratified by dwelling type and
heat pump). The household count is calibrated per grid. In Swiss-PDGs (Oneto et al., TechRxiv 24607662) a
building's nominal demand is its footprint share of a top-down demand map, after simultaneity factors. The
cables are sized so that this loading stays within 3% voltage drop (at nominal load the minimum |V| is 0.970 pu
in every grid checked). Only the grid total is a validated figure, so the household count N is chosen so that
the expected 2023 coincident peak of N EKZ households equals the grid's design peak. That peak curve is a
Monte Carlo over 2,000 draws, cached in `data-ekz/`. N is split over buildings in proportion to their nominal
demand, at least one each. Grids where one household per building already exceeds the design peak (about 10%,
including the first study's Jura-Urban 6421-119) are not used.
The first study (`data-summer2-scr42`) used the repo's loads instead: one meter per load, rescaled. In 25 of
1,647 grids, three of the first four among them, the repo inflates these loads by 2–15×.

Scenario (`build_summer2.py`): exactly half of the buildings get PV, chosen at random with a seed derived
from the grid id. Each system is sized so that the building's annual 2023 self-consumption is 42%.
- **Building level:** the target applies to the building as a whole, as in a Swiss self-consumption
  community (ZEV). This gives about 20% more PV than sizing each household on its own (0.50 vs 0.41 kWp/MWh).
- **Source of 42%:** halving net-zero sizing gives a mean self-consumption of 42%
  ([Energy Efficiency, 2026](https://link.springer.com/article/10.1007/s12053-026-10486-7)). Natural
  self-consumption without storage spans 15–56% (Luthander et al. 2015 review).
- **Resulting PV:** a median of 2.6 kWp per household in a PV building, covering 52% of summer consumption.
- **First study:** `--loads repo` keeps independent 50% coin flips with the same seed for every grid.

Three random orientations per grid (tilt 10–45°, azimuth 90–270°); PV
from the nearest MeteoSwiss station (Erbs decomposition, Hay-Davies transposition, Faiman cell temperature,
PVWatts DC). Forecasters see the irradiance and temperature measured at a *different* nearby station.

## Experiments (`exp/`)
| Script | What |
|---|---|
| `pf.py`, `validate_pf.py` | vectorised radial power flow (Z-bus fixed point), validated against the dataset's power flows |
| `run_arms.py`, `run_arms2.py` | point forecasts, quantile regression (IRLS; a column whose 1% and 99% training quantiles coincide gets that constant), first arms on the March data |
| `run_arms3.py` | full metering, summer: arms 0, 1, 1s, 2s, 2′c (re-centred QR + Gaussian copula), oracle |
| `run_pobs.py` | partial observability: 50% meters, transformer P/Q, voltage data from PMUs at the repo's 20% buses (or none, PMU \|V\| only, smart-meter \|V\|, noisy smart-meter \|V\|, with a gain error drawn per grid and bus); bottom-up (B1, B2) vs weighted projection (R3a linearised, R3b full covariance); a noisy reading's weight includes the meter's error variance |
| `jax_pf.py`, `kkt_solver.py`, `run_jnlr.py` | the same setting with JNLR, arms chosen with `--arms`: B1, B2, B2i (B2 without copula), R3a, R3b, R3e (exact projection with the `make_solver` algorithm, reverse-mode Jacobian, 2 iterations by default), R3c (a `ManifoldMap` variant trained on voltage CRPS at all buses) and R3o (R3c trained on the observed readings only); scores |V| at every bus and the P and Q of the metered and unmetered loads |
| `summarise.py`, `summarise_jnlr.py`, `prelim_scenario.py` | summaries (arms 0–2; partial-observability arms) and scenario diagnostics |
| `assign_loads.py`, `check_capacity.py` | realistic loads (households per building, calibrated to the design peak, consistency check) and a capacity check of the grids under them (transformer and cable loading, voltages, 2023 and summer) |
| `check_averaging.py` | stress test of the 15-minute averaging assumption: voltages averaged over one-minute fluctuations vs the power flow at average power, and vs single snapshots |
| `select_grids.py`, `stations.py`, `run_many.py`, `summarise_grids.py` | cross-grid study: stratified sample of 27 consistent LV grids (3 per category, 15–45 loads; list in `grids_strat.txt`), weather stations per grid, a resumable multi-grid runner, statistics across grids |
| `run_ablation.py`, `summarise_ablation.py`, `nested.py` | ablation: full matrix of PV penetration (0, 25, 50, 75, 100%) × metered share (25/50/75%) × voltage data (none, PMU \|V\| and angle, PMU \|V\|, smart-meter \|V\|, noisy smart-meter \|V\|), plus smart-meter gain error 0–2% at 50% PV and 50% metered: 79 configurations on the 27 grids, each noisy one with 3 independent draws of the gain errors (`<config>-r<i>/`, averaged in the summary), arms B1, B2, B2i (no copula), R3a, R3b, R3c, R3o (R3c trained on observed voltages only); nested PV and meter draws; gains against each level with CIs over grids |

Reproduce the first study (four grids in parallel, repo loads, results in `exp/results6-jnlr/`):
```bash
nohup ./scripts/run_jnlr_all.sh --samples 200 --steps 1000 > run.log 2>&1 &
```
Realistic loads: the cross-grid study (27 grids) and the three consistent first-study grids, in separate result
folders (set workers x threads to the machine, e.g. 8 x 4 on 32 cores; restart to resume):
```bash
cd exp && nohup sh -c '../.venv/bin/python run_many.py grids_strat.txt --workers 8 --threads 4 --out results8-strat -- --samples 200 --steps 1000 && ../.venv/bin/python run_many.py grids_first.txt --workers 3 --threads 8 --out results8-first -- --samples 200 --steps 1000' > run8.log 2>&1 &
../.venv/bin/python summarise_grids.py results8-strat
../.venv/bin/python summarise_grids.py results8-first
```
Results computed before 18 December 2026 standardised the learned maps' (R3c, R3o) inputs with statistics that
included the test weeks; their R3c and R3o scores are superseded (the other arms never used test-week data).
Ablation (79 configurations × 27 grids, the 19 noisy-meter ones in 3 realizations: 3,159 runs, resumable; results,
`summary.md` and figures in `exp/results9-abl/`). Each run uses about one core and up to ~3–4 GB, so use 2 threads
per worker and workers = min(cores / 2, RAM in GB / 4); about 1,700 process-hours (the first full run took 1,116 h,
37 h on 30 workers), about 57 h on 30 workers. Runs are skipped when their result exists, so move a result folder
aside before rerunning it after a change to the method:
```bash
nohup ./scripts/run_ablation.sh 16 2 > exp/run9-abl.log 2>&1 &
```
Smoke test of the ablation on one grid (~20 min on 10 cores):
`cd exp && echo LV__Midlands-Rural__4282-8_0_4_grid > /tmp/one.txt && ../.venv/bin/python run_ablation.py build /tmp/one.txt && ../.venv/bin/python run_ablation.py run /tmp/one.txt --workers 5 --threads 2 --out /tmp/abl -- --max-folds 1 --samples 20 --steps 30 --s-train 8 && ../.venv/bin/python summarise_ablation.py /tmp/abl`

Smoke test (~5–10 min): `cd exp && ../.venv/bin/python -W ignore run_jnlr.py LV__Alps-Periurban__5238-11_1_3_grid --max-folds 1 --samples 20 --steps 20 --out /tmp/smoke`

Evaluation: 8 summer weeks, 4 folds of 2-week test blocks; day-ahead forecasts at 15 min; scores on |V| at all
non-root buses (CRPS, energy and variogram scores, quantile losses, coverage, Brier scores for voltage events), with
bootstrap CIs over test days. Results so far: `docs/`.
