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
| `data-summer2-scr42/` | summer 2024 scenario | `exp/build_summer2.py` |

Scenario (`build_summer2.py`): each grid load is mapped to an EKZ meter; 50% of loads get PV, sized so that the
household's annual 2023 self-consumption is 42%; three random orientations (tilt 10–45°, azimuth 90–270°); PV
from the nearest MeteoSwiss station (Erbs decomposition, Hay-Davies transposition, Faiman cell temperature,
PVWatts DC). Forecasters see the irradiance and temperature measured at a *different* nearby station.

## Experiments (`exp/`)
| Script | What |
|---|---|
| `pf.py`, `validate_pf.py` | vectorised radial power flow (Z-bus fixed point), validated against the dataset's power flows |
| `run_arms.py`, `run_arms2.py` | point forecasts, quantile regression (IRLS), first arms on the March data |
| `run_arms3.py` | full metering, summer: arms 0, 1, 1s, 2s, 2′c (re-centred QR + Gaussian copula), oracle |
| `run_pobs.py` | partial observability: 50% meters, transformer P/Q, PMUs at the repo's 20% buses; bottom-up (B1, B2) vs weighted projection (R3a linearised, R3b full covariance) |
| `jax_pf.py`, `run_jnlr.py` | the same setting with JNLR: exact projection with `make_solver` (R3e) and a `ManifoldMap` variant trained on voltage CRPS (R3c) |
| `summarise.py`, `summarise_jnlr.py`, `prelim_scenario.py` | summaries (arms 0–2; partial-observability arms) and scenario diagnostics |

Run the JNLR experiment (four grids in parallel, results in `exp/results6-jnlr/`):
```bash
nohup ./scripts/run_jnlr_all.sh --samples 200 --steps 1000 > run.log 2>&1 &
```
Smoke test (~5–10 min): `cd exp && ../.venv/bin/python -W ignore run_jnlr.py LV__Alps-Periurban__5238-11_1_3_grid --max-folds 1 --samples 20 --steps 20 --out /tmp/smoke`

Evaluation: 8 summer weeks, 4 folds of 2-week test blocks; day-ahead forecasts at 15 min; scores on |V| at all
non-root buses (CRPS, energy and variogram scores, quantile losses, coverage, Brier scores for voltage events), with
bootstrap CIs over test days. Results so far: `docs/`.
