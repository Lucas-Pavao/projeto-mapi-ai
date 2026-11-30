"""
Onda 16, Fase 14: o balde genérico (projeto-mapi-api/docs/PRE-REGISTRO-BALDE-GENERICO.md, seção 2). Só chuva, maré e MDT:
entrada C·P·A com A = área por qualquer rua (ou a D8 de hoje, sem rua a 20 m), a curva cota-volume de hoje, capacidade
Q = C·i_eq·A / 3,6e6 m³/s (ATENÇÃO com 0,6·i_eq). A saída afogada pela diferença de carga com a soleira genérica (cota da
drenagem a jusante no MDT, projeto-mapi-api/tools/terreno/generico.py) saiu do núcleo na emenda 1 (MARE_NO_NUCLEO). Sem bomba, comporta, cano do cadastro, bocas de
lobo ou 156. Usa o motor da Fase 13 (criterio_fase13.Ponto, estado, projeta); nada daqui vai ao ar.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mapi_ai import bucket10 as B10
from mapi_ai.flood import capacidade as CAP
from mapi_ai.flood import criterio_fase13 as CF

GENERICO_JSON = Path(__file__).resolve().parents[2] / "data" / "generico" / "generico.json"
GRADE_I_EQ = (20, 30, 40, 50, 60, 80, 100, 130)   # mm/h, fixada no pré-registro
F_ATENCAO = 0.6                                   # assoreamento da regra C da Fase 13 (Silva et al., 2020)
DELTA_NR_MDT_M = 0.821                            # ADR 0009, emenda 1
PREAMAR_MAX_MDT_M = round(2.59 - DELTA_NR_MDT_M, 3)   # preamar máxima de 2026 (tábua DHN), no MDT
# Emenda 1 do pré-registro (30/11, decisão do Lucas depois da parada da etapa 1): a maré sai do núcleo (f = 1) e vira
# acréscimo testado à parte. com_mare=True em carregar() liga o modo da seção 2, item 4.
MARE_NO_NUCLEO = False


@dataclass(frozen=True)
class ParamsGenerico:
    slug: str
    area_m2: float
    area_fonte: str              # "qualquer_via" | "point_terrain"
    motivo_area: str | None      # por que caiu na área D8 de hoje
    rua_mdt_m: float
    soleira_mdt_m: float | None
    mare_entra: bool
    motivo: str | None           # por que a maré não entra


def carregar(slug: str, area_point_terrain_m2: float, generico_path: Path | None = None,
             captacao_path: Path | None = None, com_mare: bool | None = None) -> ParamsGenerico:
    g = json.loads(Path(generico_path or GENERICO_JSON).read_text(encoding="utf-8"))["pontos"][slug]
    cap = json.loads(Path(captacao_path or CAP.CAPTACAO).read_text(encoding="utf-8")).get("pontos", {}).get(slug) or {}
    a = cap.get("area_qualquer_via_m2")
    if a:
        area, fonte, m_area = float(a), "qualquer_via", None
    else:
        area, fonte, m_area = float(area_point_terrain_m2), "point_terrain", cap.get("motivo") or "sem área por qualquer via"
    rua, sol = float(g["rua_mdt_m"]), g.get("soleira_mdt_m")
    if not (MARE_NO_NUCLEO if com_mare is None else com_mare):
        entra, motivo = False, "MARE_FORA_DO_NUCLEO"
    elif sol is None:
        entra, motivo = False, g.get("motivo") or "SEM_DRENAGEM"
    elif sol >= rua:
        entra, motivo = False, "DRENAGEM_ACIMA_DA_RUA"
    elif sol >= PREAMAR_MAX_MDT_M:
        entra, motivo = False, "DRENAGEM_ACIMA_DA_PREAMAR"
    else:
        entra, motivo = True, None
    return ParamsGenerico(slug, area, fonte, m_area, rua, None if sol is None else float(sol), entra, motivo)


def q_passo_m3(i_eq_mm_h: float, area_m2: float, C: float = CF.C_ESC) -> float:
    """Capacidade da rede por passo de 10 min: C·i_eq·A / 3,6e6 m³/s vezes 600 s."""
    return C * float(i_eq_mm_h) * float(area_m2) / 3.6e6 * 600.0


def fator(prm: ParamsGenerico, mare_mdt) -> np.ndarray:
    m = np.asarray(mare_mdt, dtype=float)
    if not prm.mare_entra:
        return np.ones_like(m)
    return B10.fator_carga(m, prm.soleira_mdt_m, prm.rua_mdt_m)


class ConfigGenerico:
    """Mesma interface de criterio_fase13.Config usada por estado() e projeta(): step e sheet_mm."""

    def __init__(self, ter: B10.Terreno, prm: ParamsGenerico, i_eq_mm_h: float):
        self.ter, self.prm, self.i_eq = ter, prm, float(i_eq_mm_h)
        self.q = q_passo_m3(i_eq_mm_h, prm.area_m2)

    def step(self, V, Vc, P, mare):
        V = CF.ponto_step(V, P, fator(self.prm, mare), self.prm.area_m2, (), None, self.q)
        return V, Vc, None

    def sheet_mm(self, V, zc):
        z = np.interp(V, self.ter.v_curva_m3, self.ter.z_curva_m)
        return np.where(V > 0, 1000.0 * np.maximum(0.0, z - self.ter.rua_rel_m), 0.0)


def flags(pt, prm: ParamsGenerico, i_eq: float):
    """(t, ALERTA, ATENÇÃO) por linha calculada do ponto: ALERTA com i_eq no q50; ATENÇÃO com 0,6·i_eq no q95, fora do
    ALERTA."""
    hi = pt._nivel(ConfigGenerico(pt.ter, prm, i_eq), "q50")
    lo = pt._nivel(ConfigGenerico(pt.ter, prm, F_ATENCAO * i_eq), "q95")
    return pt.rows.t.iloc[pt.idx].reset_index(drop=True), hi, lo & ~hi
