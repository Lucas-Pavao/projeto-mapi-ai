"""
Onda 21, fase 2 — ensaio da conciliação SEM o banco: monta, a partir do arquivo versionado da PED, os três arquivos que
`projeto-mapi-api/scripts/onda21/extrair.sh` tiraria do banco, com a série de Ibura pela MAIS_PROXIMA SEM o QC da onda 20
(usar_qc=False). Os blocos de 10 min e a checagem do mês ficam vazios.

Serve para separar o efeito do QC (fase 0 com QC × esta série sem QC, mesmo dado, mesmo método) do efeito da série do
banco (point_rain_hourly_mp, que também tem a checagem do mês e o pico isolado da api).

Uso: python analysis/chuva-acumulada/ensaio_sem_qc.py <pasta de saída>
Depois, no projeto-mapi-api:
  ./mvnw test -Dtest=RainTableConciliacaoTest -Dconciliacao.dir=<pasta>
  python scripts/onda21/conciliar.py <pasta>/tabela_ibura_gap3.json <saida da fase 0> <csv>
"""
import gzip
import sys
from pathlib import Path

import pandas as pd

import comum as K
from mapi_ai.rain import features as F
from mapi_ai.rain_v2 import config as C
from mapi_ai.rain_v2 import rotulos as R


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pts = pd.read_csv(C.POINTS).set_index("slug")
    lat, lon = float(pts.loc[K.PONTO, "latitude"]), float(pts.loc[K.PONTO, "longitude"])
    est = pd.read_csv(C.STATIONS, dtype={"station_id": str})
    geo = F.station_geometry(est, lat, lon)
    perto = list(geo.station_id[geo.near])
    km = dict(zip(geo.station_id, geo.km))
    leit = R.carregar_leituras()
    ini = pd.Timestamp("2021-08-27T00:00Z")
    fim = leit.ts.max().floor("h")
    leit = leit[(leit.ts > ini - F.LOOKBACK) & (leit.ts <= fim)]
    m, v, r = R._grades(leit, perto, ini - F.LOOKBACK, fim, usar_qc=False)
    horas = pd.date_range(ini + pd.Timedelta("1h"), fim, freq="h")
    j = R._janela_ponto(m, v, r, horas)
    s = pd.DataFrame({"hour_end_utc": horas.strftime("%Y-%m-%d %H:%M:%S+00"), "value": j.soma.round(4).to_numpy(),
                      "station_id": j.estacao.fillna("").to_numpy()})
    s["station_distance_m"] = [round(km[x] * 1000, 1) if x else "" for x in s.station_id]
    s.to_csv(out / "ibura_mp_hourly.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    for nome, cab in (("ibura_blocks", "canonical_id,lat,lon,km,source,station_id,ts_utc,interval_start_utc,value,prev_ts"),
                      ("ibura_month_status", "canonical_id,month_start_utc,status")):
        with gzip.GzipFile(out / f"{nome}.csv.gz", "wb", mtime=0) as f:
            f.write((cab + "\n").encode())
    print(f"{len(s)} horas; {s.value.notna().mean():.4f} válidas -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
