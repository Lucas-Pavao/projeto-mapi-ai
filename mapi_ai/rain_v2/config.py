"""
Configuração da fase 6 do rain_v2 (plano do Lucas de 12/12/2026; projeto-mapi-api/.claude/mapi/PROGRESSO.md, onda 20).

Os cortes dos blocos estão aqui, mas o pré-registro (fase 7) é quem os fixa. Até ele ser aprovado, este código só monta
linhas do treino e da calibração: o teste (2026) não é montado nem avaliado (`linhas` recusa).
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "rain_v2"
REPORTS_DIR = ROOT / "reports" / "rain_v2"
POINTS = ROOT / "data" / "in1165" / "flood_points.csv"
READINGS = ROOT / "data" / "rain" / "ped_10min.csv.gz"          # PED 10 min (observation_current), igual ao rain_v1/v3
STATIONS = ROOT / "data" / "rain" / "ped_stations.csv"
QC_FLAGS = ROOT / "data" / "qc_pluviometros" / "flags.csv.gz"     # fase 4 (ADRs 0041 a 0047 da api)
RAIN_V3_OOF = ROOT / "data" / "rain_v3" / "rain_forecast_oof.csv.gz"
RAIN_V3_REGRAS = ROOT / "reports" / "rain_v3" / "regras_alerta.json"
IFS_SINGLE_RUN = DATA_DIR / "ifs_single_run.csv.gz"              # extração da V57 (scripts/rain_v2_extrair_ifs.sql)
OM_MODELOS = DATA_DIR / "open_meteo_modelos.csv.gz"              # extração da V42 (mesmo script)

SEED = 42
PONTO = "AV_RECIFE_IBURA"                  # Ibura primeiro (plano, objetivo)
METODO = "MAIS_PROXIMA"                    # série do ponto pela estação mais próxima (ADR 0037 da api)

JANELAS = (0, 1, 2, 3)                     # janela k = (t + k h, t + (k + 1) h]
QUANTIS = (0.1, 0.5, 0.9)                  # P10, P50, P90 (plano, fase 7)

# Limiares (plano, fase 6.1). "mm em 60 min" é o acumulado da própria janela, que tem 60 min.
#  ATENCAO_10MIN: 5,4 mm em 10 min, "ATENÇÃO de Ibura" segundo o plano. [origem da conta não achada no repositório;
#                 conferir antes do pré-registro]
#  FORTE_60MIN:   25,15 mm em 60 min, corte FORTE do ADR 0017 (docs/EVENTOS-DE-CHUVA.md da api).
#  INTERMEDIARIO: 10 mm/h, escolhido no plano para ter eventos suficientes.
LIMIARES = {
    "atencao_10min": ("max10", 5.4),
    "forte_60min": ("soma", 25.15),
    "intermediario_10mmh": ("soma", 10.0),
}

# QC da fase 4: estes níveis tiram a leitura do ALVO. INFO (intervalo longo, duplicada) continua valendo.
QC_FORA = ("SUSPEITA", "FORA_DO_ALVO", "ERRO")

# Blocos (plano, fase 7), em UTC. Uma emissão t pertence ao bloco se t e t + 4 h estão dentro dele; a que atravessa o
# corte fica na folga ("guard") e não entra em nada.
BLOCOS = {
    "treino": (pd.Timestamp("2024-03-14T00:00:00Z"), pd.Timestamp("2025-10-01T00:00:00Z")),
    "calibracao": (pd.Timestamp("2025-10-01T00:00:00Z"), pd.Timestamp("2026-01-01T00:00:00Z")),
    "teste": (pd.Timestamp("2026-01-01T00:00:00Z"), pd.Timestamp("2026-12-01T00:00:00Z")),
}
HORIZONTE = pd.Timedelta(hours=max(JANELAS) + 1)
BLOCOS_ABERTOS = ("treino", "calibracao")   # o teste só abre com o ok do Lucas (fase 8)

N_BOOT = 1000
CONF_BINS = 10                             # diagrama de confiabilidade: 10 faixas iguais de probabilidade
EVENTO_SEPARACAO = pd.Timedelta(hours=6)   # chuvas fortes separadas por menos de 6 h são o mesmo evento (ADR 0017)


def bloco(t: pd.Series) -> pd.Series:
    """Bloco de cada emissão t (UTC): treino, calibracao, teste ou guard."""
    out = pd.Series("guard", index=t.index)
    for nome, (ini, fim) in BLOCOS.items():
        out[(t >= ini) & (t + HORIZONTE <= fim)] = nome
    return out
