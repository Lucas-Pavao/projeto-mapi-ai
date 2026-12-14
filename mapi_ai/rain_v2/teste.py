"""
Abertura única do conjunto de teste (2026) com o rain_v2.1.

Decisão do Lucas em 14/12/2026: a rain_v2.1 também falhou fora do bloco, e a emenda 1
(projeto-mapi-api/docs/EMENDA-1-PRE-REGISTRO-RAIN-V2.md, seção 3) manda abrir o teste uma vez, com a versão que ele
escolher. Ele escolheu a rain_v2.1. O protocolo é o do pré-registro (PRE-REGISTRO-RAIN-V2.md, seção 4), sem mudança.

Dois passos, com um commit no meio:

1. `python -m mapi_ai.rain_v2.teste registrar`
   Grava reports/rain_v2/ABERTURA-TESTE.json com o sha256 do modelo (.joblib), do metadata.json, do código do rain_v2 e
   dos dados de entrada. Não lê nenhuma linha do teste. Esse arquivo é commitado ANTES do passo 2.
2. `python -m mapi_ai.rain_v2.teste avaliar`
   Confere que o registro está commitado e que nada mudou (hashes iguais). Monta as linhas do teste, prevê com o modelo
   final da v2.1, avalia contra as bases e grava reports/rain_v2/teste.json. Recusa rodar de novo se teste.json existe.

Bases no teste: persistência, climatologia (ajustada só no treino), IFS single run as-of e rain_v3 (OOF versionado).
A rain_v2.0 não entra: o teste abre com uma versão só.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd

from mapi_ai.rain_v2 import avaliar_bases as A
from mapi_ai.rain_v2 import bases as B
from mapi_ai.rain_v2 import config as C
from mapi_ai.rain_v2 import metricas as M
from mapi_ai.rain_v2 import rotulos as R
from mapi_ai.rain_v2 import treino as T

VERSAO = "rain_v2_1"
MODELO_DIR = C.ROOT / "models" / VERSAO
REGISTRO = C.REPORTS_DIR / "ABERTURA-TESTE.json"
SAIDA = C.REPORTS_DIR / "teste.json"
ROTULOS_TESTE = C.DATA_DIR / f"rotulos_teste_{C.PONTO}.csv.gz"
PREV_TESTE = MODELO_DIR / "previsoes_teste.csv.gz"


def _sha(p) -> str:
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=C.ROOT).stdout.strip()


def impressoes() -> dict:
    """O que trava a abertura: modelo, metadata, código e dados. Nada daqui lê o teste."""
    codigo = sorted((C.ROOT / "mapi_ai" / "rain_v2").glob("*.py")) + [C.ROOT / "mapi_ai" / "rain" / "features.py"]
    return {
        "modelo_joblib": _sha(MODELO_DIR / "rain_v2.joblib"),
        "metadata_json": _sha(MODELO_DIR / "metadata.json"),
        "codigo": {str(p.relative_to(C.ROOT)): _sha(p) for p in codigo},
        "dados": {"leituras": _sha(C.READINGS), "estacoes": _sha(C.STATIONS), "qc_flags": _sha(C.QC_FLAGS),
                  "ifs": _sha(C.IFS_SINGLE_RUN), "rotulos_treino_calibracao": _sha(C.DATA_DIR / f"rotulos_{C.PONTO}.csv.gz"),
                  "rain_v3_oof": _sha(C.RAIN_V3_OOF)},
    }


def registrar() -> dict:
    if REGISTRO.exists():
        raise SystemExit(f"{REGISTRO.relative_to(C.ROOT)} já existe: o registro é feito uma vez só")
    reg = {
        "versao": "rain_v2.1",
        "decisao": "Lucas, 14/12/2026: abrir o teste com a rain_v2.1 (emenda 1, seção 3)",
        "pre_registro": "projeto-mapi-api/docs/PRE-REGISTRO-RAIN-V2.md (seção 4) e EMENDA-1-PRE-REGISTRO-RAIN-V2.md",
        "bloco_teste": [str(x) for x in C.BLOCOS["teste"]],
        "commit_do_codigo": _git("rev-parse", "HEAD"),
        "sha256": impressoes(),
    }
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRO.write_text(json.dumps(reg, indent=1, ensure_ascii=False))
    print(json.dumps(reg, indent=1, ensure_ascii=False))
    print(f"\nCommite {REGISTRO.relative_to(C.ROOT)} antes de rodar `avaliar`.")
    return reg


def conferir() -> dict:
    if not REGISTRO.exists():
        raise SystemExit("falta o registro: rode `registrar` e commite antes")
    rel = str(REGISTRO.relative_to(C.ROOT))
    if not _git("ls-files", rel) or _git("status", "--porcelain", "--", rel):
        raise SystemExit(f"{rel} precisa estar commitado e sem mudança antes de abrir o teste")
    if SAIDA.exists():
        raise SystemExit(f"{SAIDA.relative_to(C.ROOT)} já existe: o teste abre uma vez só")
    reg = json.loads(REGISTRO.read_text())
    agora = impressoes()
    if agora != reg["sha256"]:
        dif = [k for k in agora if agora[k] != reg["sha256"].get(k)]
        raise SystemExit(f"o modelo, o código ou os dados mudaram depois do registro: {dif}")
    return reg


def linhas_teste() -> pd.DataFrame:
    d = R.linhas(blocos=("teste",), abrir_teste=True)
    d.assign(t=d.t.dt.strftime("%Y-%m-%dT%H:%M:%SZ")).to_csv(ROTULOS_TESTE, index=False,
                                                              compression={"method": "gzip", "mtime": 0})
    return d


def avaliar() -> dict:
    reg = conferir()
    tr = pd.read_csv(C.DATA_DIR / f"rotulos_{C.PONTO}.csv.gz")
    tr["t"] = pd.to_datetime(tr.t, utc=True)
    clim = B.climatologia_ajustar(tr[tr.bloco == "treino"])
    d = linhas_teste()
    ifs = B.carregar_rodadas(C.IFS_SINGLE_RUN, "ecmwf_ifs", "single_run")
    art = joblib.load(MODELO_DIR / "rain_v2.joblib")
    p = T.prever(art, T.entradas(d, ifs))
    p.index = d.index
    p.assign(t=d.t.dt.strftime("%Y-%m-%dT%H:%M:%SZ")).to_csv(PREV_TESTE, index=False,
                                                              compression={"method": "gzip", "mtime": 0})
    prev = {"persistencia": B.persistencia(d), "climatologia": B.climatologia(d, clim), "ifs": B.numerica(d, ifs),
            "rain_v3": B.rain_v3(d), VERSAO: p}
    y0 = d.y_soma_0.notna()
    res = {"linhas": int(len(d)), "linhas_com_alvo_0_1h": int(y0.sum()),
           "ultima_emissao_com_alvo": str(d.t[y0].max()) if y0.any() else None,
           "eventos_forte": int(len(M.eventos(d.t[d.y_forte_60min_0 == 1], C.EVENTO_SEPARACAO)))}
    for n, pr in prev.items():
        res[n] = {f"janela_{k}": A.metricas_janela(d, pr, prev["climatologia"], prev["persistencia"], k, n)
                  for k in C.JANELAS}
        res[n]["antecedencia_forte_0_1h"] = A.antecedencia_forte(d, pr, n)
        res[n]["antecedencia_10mmh_0_1h"] = A.antecedencia_forte(d, pr, n, "intermediario_10mmh")
    out = {"ponto": C.PONTO, "versao": "rain_v2.1", "registro": str(REGISTRO.relative_to(C.ROOT)),
           "commit_do_registro": _git("log", "-1", "--format=%H", "--", str(REGISTRO.relative_to(C.ROOT))),
           "bloco_teste": reg["bloco_teste"],
           "notas": {
               "dados": "as leituras versionadas (data/rain/ped_10min.csv.gz) acabam antes do fim do bloco; as emissões "
                        "sem alvo ficam fora das métricas (ver ultima_emissao_com_alvo)",
               "climatologia": "ajustada só no treino: no teste é fora da amostra",
               "rain_v3": "OOF versionado (data/rain_v3); em 2026 vem do modelo final do rain_v3, cujo corte de treino "
                          "não está no metadata: se viu 2026, está dentro da amostra e é favorecido",
               "modelos_v42": "sem rodada gravada no teste com alvo (gravação começa em 22/11/2026)",
               "persistencia_as_of": "supõe que a leitura da PED de t já tinha chegado em t; favorece a persistência"},
           "resultado": {"teste": res}}
    SAIDA.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, dict)}, indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "registrar":
        registrar()
    elif cmd == "avaliar":
        avaliar()
    else:
        raise SystemExit("uso: python -m mapi_ai.rain_v2.teste registrar|avaliar")
