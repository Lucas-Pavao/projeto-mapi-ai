#!/usr/bin/env bash
# Onda 20, fase 6: extrai do mapi-db as previsões numéricas que o rain_v2 usa como base. Só SELECT.
#   data/rain_v2/ifs_single_run.csv.gz      ECMWF IFS 9 km, Single Runs (V57; produto single_run)
#   data/rain_v2/open_meteo_modelos.csv.gz  modelos ao vivo da V42 (produto run)
# A escolha "última rodada publicada até t" (issued_before_utc <= t) é feita em mapi_ai/rain_v2/bases.py, não aqui.
# Uso: bash scripts/rain_v2_extrair_previsoes.sh   (com o mapi-db de pé)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/rain_v2
q() {
  docker exec -i mapi-db psql -U mapi_user -d mapi_db -v ON_ERROR_STOP=1 -c "\\copy ($1) TO STDOUT WITH CSV HEADER" \
    | gzip -n > "$2"
  echo "$2: $(zcat "$2" | tail -n +2 | wc -l) linhas, sha256 $(sha256sum "$2" | cut -c1-64)"
}
SEL="SELECT fp.slug, m.model, m.product, m.run_init_utc, m.issued_before_utc, m.hour_end_utc, m.precip_mm,
            m.grid_lat, m.grid_lon
     FROM open_meteo_model_hour m JOIN flood_points fp ON fp.id = m.flood_point_id"
q "$SEL WHERE m.model = 'ecmwf_ifs' AND m.product = 'single_run' ORDER BY 1, 5, 6" data/rain_v2/ifs_single_run.csv.gz
q "$SEL WHERE m.product = 'run' ORDER BY 1, 2, 5, 6" data/rain_v2/open_meteo_modelos.csv.gz
