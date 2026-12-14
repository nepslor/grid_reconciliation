#!/usr/bin/env bash
# Download the raw data and build the scenario used by the experiments. Run from anywhere; everything lands in
# the repository root (all git-ignored). Needs: git, curl, unzip, python with requirements.txt installed (gdown).
# Disk: ~1.3 GB + ~25 GB extracted (grids), ~0.9 GB + 8.6 GB (EKZ), ~1.5 GB (MeteoSwiss, ~40 MB per station).
#
#   data/                synthetic LV grids (topologies, repo load profiles)  <- github.com/mohammadrayati/synthetic-grids
#   data-ekz/            ETH/EKZ smart-meter dataset                           <- Zenodo 10.5281/zenodo.21398768
#   data-meteo/          MeteoSwiss SwissMetNet 10-min station data            <- data.geo.admin.ch (open data)
#   data-summer2-scr42/  first study (results6-jnlr): repo loads, summer 2024, PV for 42% self-consumption, 50% of loads
#   data-summer3/        realistic loads (several EKZ households per building, calibrated to the grids' design peak),
#                        same PV rule; the 27 grids of the cross-grid study and the 3 consistent first-study grids
#
# Each step is skipped if its output already exists.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=${PY:-$ROOT/.venv/bin/python}
GRIDS="LV__Alps-Periurban__5238-11_1_3_grid LV__Jura-Urban__6421-119_0_3_grid LV__Midlands-Urban__351-277_0_6_grid LV__Midlands-Rural__980-3_0_3_grid"

# 1. synthetic grids (archive on Google Drive, fetched by the repo's own script)
SG_COMMIT=21ddecbeb7ff2e443479e490bc547230371f8c36
SG_ARCHIVE=1vYCvXLE0ijEgwz3PlNXt8wrIOQW0sC7v
if [ ! -d data/grid_topology ]; then
  [ -d external/synthetic-grids ] || git clone -q https://github.com/mohammadrayati/synthetic-grids external/synthetic-grids
  git -C external/synthetic-grids checkout -q $SG_COMMIT
  "$PY" external/synthetic-grids/download_data.py --file-id $SG_ARCHIVE --dest "$ROOT"
fi

# 2. EKZ smart meters
EKZ_MD5=dd40d5e24aee2a3563bc36285b463dbd
if [ ! -f data-ekz/ekz_net.npz ]; then
  mkdir -p data-ekz
  if [ ! -f data-ekz/metadata.csv ]; then
    curl -sSL -f -o data-ekz/dataset.zip "https://zenodo.org/records/21398769/files/dataset.zip?download=1"
    got=$( (md5sum data-ekz/dataset.zip 2>/dev/null || md5 -r data-ekz/dataset.zip) | cut -d' ' -f1)
    [ "$got" = "$EKZ_MD5" ] || { echo "EKZ md5 mismatch: $got" >&2; exit 1; }
    tmp=$(mktemp -d); unzip -q data-ekz/dataset.zip -d "$tmp"
    src=$(dirname "$(find "$tmp" -name metadata.csv | head -1)")
    mv "$src"/* data-ekz/ && rm -rf "$tmp" data-ekz/dataset.zip
  fi
  "$PY" exp/build_ekz_store.py data-ekz
fi

# 3. MeteoSwiss stations: truth sites (mag cdf ber kop) and forecast-input sites (otl chm mub wyn)
mkdir -p data-meteo
base=https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn
for f in meta_stations meta_parameters; do
  [ -f data-meteo/$f.csv ] || curl -sSL -f -o data-meteo/$f.csv $base/ogd-smn_$f.csv
done
for s in mag cdf ber kop wyn otl chm mub; do
  out=data-meteo/smn_${s}_10min_2020-2029.csv
  [ -f $out ] || curl -sSL -f -o $out $base/${s}/ogd-smn_${s}_t_historical_2020-2029.csv
done

# 4. summer scenario (deterministic: seed 0)
if [ ! -f data-summer2-scr42/LV__Midlands-Rural__980-3_0_3_grid.npz ]; then
  (cd exp && "$PY" build_summer2.py $GRIDS --scr 0.42 --pen 0.5 --out data-summer2-scr42)
fi
# 5. realistic loads (exp/assign_loads.py) for the first-study grids that pass the consistency check
#    (exp/grids_first.txt) and the stratified sample (exp/grids_strat.txt, from exp/select_grids.py); weather stations
#    are chosen per grid by exp/stations.py and downloaded on demand
missing=$(for g in $(cat exp/grids_first.txt exp/grids_strat.txt); do [ -f data-summer3/$g.npz ] || echo $g; done)
if [ -n "$missing" ]; then
  (cd exp && "$PY" build_summer2.py $missing --scr 0.42 --pen 0.5 --loads ekz --out data-summer3)
fi
echo "data ready"
