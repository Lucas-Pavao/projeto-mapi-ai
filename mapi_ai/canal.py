"""
Canal ao lado do ponto como segundo balde (onda 16, Fase 13, regra D; projeto-mapi-api/docs/PRE-REGISTRO-FISICA-CANAIS.md).

Por passo de dt minutos, no referencial do MDT:

    entrada = C · P · A_bacia / 1000                                  (m3; P em mm no passo)
    z       = base + curva^-1(V + entrada)                            (nível antes da saída)
    saída   = min(V + entrada, (cap · sqrt(clamp((z − max(maré, base)) / (z − base), 0, 1)) + bomba) · dt)
    com comporta: saída 0 com a maré acima de z (o mar não entra)
    sem comporta: o nível não fica abaixo da maré (o mar entra)
    transbordo no ponto = max(0, z − cota da rua) em cm

Os números de cada canal vêm de data/canais/canal_ponto.json (tools/terreno/canais.py da api). Sem estado escondido.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARQUIVO = Path(__file__).resolve().parents[1] / "data" / "canais" / "canal_ponto.json"
CAMPOS = ("cota_rua_mdt_m", "margem_mdt_m", "base_mdt_m", "area_bacia_m2", "vazao_m3s", "largura_m", "profundidade_m",
          "declividade", "n_central", "n_pessimista", "comporta", "bomba_m3s", "motivo_off")
OPCIONAIS = ("bomba_pessimista_m3s", "n_bombas", "fonte_bomba", "fonte_comporta")


@dataclass(frozen=True)
class Canal:
    nome: str
    cota_rua_mdt_m: float
    margem_mdt_m: float
    base_mdt_m: float
    area_bacia_m2: float
    z_curva_m: np.ndarray        # altura acima da base (m), crescente
    v_curva_m3: np.ndarray       # volume acima da base (m3), não decrescente, v[0] = 0
    vazao_m3s: float | None
    largura_m: float | None
    profundidade_m: float | None
    declividade: float | None
    n_central: float
    n_pessimista: float
    comporta: str | None         # "CADASTRO", "PRESUMIDA" ou None
    bomba_m3s: float = 0.0
    motivo_off: str | None = None
    bacia_toca_borda: bool | None = None
    bomba_pessimista_m3s: float | None = None   # uma bomba parada (emenda 4); None = igual à central
    n_bombas: int | None = None
    fonte_bomba: str | None = None
    fonte_comporta: str | None = None


def carregar(slug: str | None, path: Path | None = None) -> Canal | None:
    if not slug:
        return None
    try:
        d = json.loads((path or ARQUIVO).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    p = d.get("pontos", {}).get(slug)
    if not p:
        return None
    return Canal(nome=p["canal"], z_curva_m=np.asarray(p["z_curva_m"], float), v_curva_m3=np.asarray(p["v_curva_m3"], float),
                 bacia_toca_borda=p.get("bacia_toca_borda"), **{k: p.get(k) for k in CAMPOS},
                 **{k: p.get(k) for k in OPCIONAIS})


def _manning_retangular(largura: float, prof: float, s: float, n: float) -> float:
    a, per = largura * prof, largura + 2.0 * prof
    return (1.0 / n) * a * (a / per) ** (2.0 / 3.0) * math.sqrt(s)


def capacidade_m3s(c: Canal, cenario: str) -> float:
    """Central: VAZAO do cadastro (ou Manning com n central). Pessimista: VAZAO · n_c / n_p (ou Manning com n pessimista)."""
    n = c.n_central if cenario == "central" else c.n_pessimista
    if c.vazao_m3s:
        return float(c.vazao_m3s) * (1.0 if cenario == "central" else c.n_central / c.n_pessimista)
    return _manning_retangular(float(c.largura_m), float(c.profundidade_m), float(c.declividade), n)


def bomba_m3s(c: Canal, cenario: str) -> float:
    """Central: todas as bombas. Pessimista: uma bomba parada (emenda 4 do pré-registro)."""
    if cenario != "central" and c.bomba_pessimista_m3s is not None:
        return float(c.bomba_pessimista_m3s)
    return float(c.bomba_m3s or 0.0)


def simular_canal(P_mm_passo: np.ndarray, mare_mdt_m: np.ndarray, c: Canal, cenario: str, dt_min: float = 10.0,
                  C: float = 0.86, V0: float = 0.0) -> dict:
    P = np.asarray(P_mm_passo, dtype=float)
    M = np.asarray(mare_mdt_m, dtype=float)
    if np.isnan(P).any() or np.isnan(M).any() or len(P) != len(M):
        raise ValueError("chuva e maré completas, um valor por passo (ausente nunca vira zero)")
    dt_s = dt_min * 60.0
    cap = capacidade_m3s(c, cenario)
    bomba = bomba_m3s(c, cenario)
    zc, vc = c.z_curva_m, c.v_curva_m3
    vmax, zmax = float(vc[-1]), float(zc[-1])

    def nivel(V: float) -> tuple[float, bool]:
        if V > vmax:
            return c.base_mdt_m + zmax, True
        return c.base_mdt_m + float(np.interp(V, vc, zc)), False

    n = len(P)
    z_s, V_s, q_s, fora = np.zeros(n), np.zeros(n), np.zeros(n), 0
    V = float(V0)
    for k in range(n):
        v_disp = V + C * P[k] * c.area_bacia_m2 / 1000.0
        z, _ = nivel(v_disp)
        if z > c.base_mdt_m:
            fator = math.sqrt(min(1.0, max(0.0, (z - max(M[k], c.base_mdt_m)) / (z - c.base_mdt_m))))
        else:
            fator = 0.0
        q = cap * fator + bomba
        saida = min(v_disp, q * dt_s)
        V = v_disp - saida
        if not c.comporta and M[k] > c.base_mdt_m:
            V = max(V, float(np.interp(M[k] - c.base_mdt_m, zc, vc)))
        z, saturou = nivel(V)
        fora += int(saturou)
        z_s[k], V_s[k], q_s[k] = z, V, saida / dt_s
    return {"z_m": z_s, "V_m3": V_s, "saida_m3s": q_s, "capacidade_m3s": cap,
            "transbordo_cm": np.maximum(0.0, z_s - c.cota_rua_mdt_m) * 100.0, "n_fora_da_curva": fora}
