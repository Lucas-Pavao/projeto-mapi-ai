"""
Apoio comum dos scripts da onda 21 (chuva acumulada em Ibura). Caminhos, gravação com sha256 e leitura da série.

Todos os scripts rodam da raiz do projeto-mapi-ai: `python analysis/chuva-acumulada/<script>.py`.
A saída vai para analysis/chuva-acumulada/saida/, com um sha256 por arquivo em saida/SHA256SUMS.txt.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent
ROOT = AQUI.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAIDA = AQUI / "saida"
PONTO = "AV_RECIFE_IBURA"
INICIO = pd.Timestamp("2021-09-01T00:00:00Z")      # pedido da onda 21: 01/09/2021 até o último dado
HORAS_ANO = 8766.0                                  # 365,25 dias; o mesmo divisor do resumo da api (countPerYearCovered)
RECIFE = "America/Recife"

# Cortes das classes (ADR 0017 da api; prompt da onda 21). "seco" < 0,2; "fraca" [0,2; 5); "media" [5; 25,15); "forte" >= 25,15.
# Na fase 0 o corte fraca/média é 5 (pedido); o ADR 0017 usa 5,03 (a api usa 5,03 como padrão).
CLASSES = ("seco", "fraca", "media", "forte")
CORTES = (0.2, 5.0, 25.15)
MOLHADA_MM = 0.2                                     # hora de evento: >= 0,2 mm

# Dias de alagamento verificados (docs/estudos/ibura-v0/CATALOGO-EVENTOS-IBURA.md na api). Entram só como
# CONFERÊNCIA, marcada como circular: não escolhem limiar nem intervalo seco.
DIAS_ALAGAMENTO = ("2022-05-25", "2022-05-28", "2025-02-06", "2025-05-15", "2026-04-24")


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def gravar(df: pd.DataFrame, nome: str, **kw) -> Path:
    """Grava CSV (gzip determinístico se terminar em .gz) e atualiza saida/SHA256SUMS.txt."""
    SAIDA.mkdir(parents=True, exist_ok=True)
    p = SAIDA / nome
    comp = {"method": "gzip", "mtime": 0} if nome.endswith(".gz") else None
    df.to_csv(p, index=False, compression=comp, lineterminator="\n", **kw)
    _atualizar_somas(p)
    return p


def gravar_texto(txt: str, nome: str) -> Path:
    SAIDA.mkdir(parents=True, exist_ok=True)
    p = SAIDA / nome
    p.write_text(txt, encoding="utf-8")
    _atualizar_somas(p)
    return p


def _atualizar_somas(p: Path):
    somas = SAIDA / "SHA256SUMS.txt"
    linhas = {}
    if somas.exists():
        for ln in somas.read_text().splitlines():
            if ln.strip():
                h, n = ln.split(maxsplit=1)
                linhas[n.strip()] = h
    linhas[p.name] = sha256(p)
    somas.write_text("".join(f"{h}  {n}\n" for n, h in sorted(linhas.items())))


def ler_serie_hora() -> pd.DataFrame:
    s = pd.read_csv(SAIDA / "serie_hora.csv.gz", dtype={"estacao": str})
    s["t"] = pd.to_datetime(s.t, utc=True)
    return s


def ler_movel60() -> pd.DataFrame:
    s = pd.read_csv(SAIDA / "serie_movel60.csv.gz", dtype={"estacao": str})
    s["t"] = pd.to_datetime(s.t, utc=True)
    return s


def classe(mm: pd.Series) -> pd.Series:
    """Classe da hora; NaN fica NaN (hora inválida nunca vira seca)."""
    import numpy as np
    c = pd.Series(None, index=mm.index, dtype="object")
    v = mm.to_numpy()
    ok = ~np.isnan(v)
    lab = np.select([v < CORTES[0], v < CORTES[1], v < CORTES[2]], list(CLASSES[:3]), CLASSES[3])
    c[ok] = lab[ok]
    return c
