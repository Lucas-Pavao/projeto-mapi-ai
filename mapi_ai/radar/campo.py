"""
Do PNG do CAPPI 1 km ao campo de chuva (bloco R1). Imagem 700 × 700 RGBA esticada pelo painel da APAC na extensão
[oeste −37,7434; leste −33,1681] × [sul −10,462; norte −5,92565] em EPSG:3857 (ImageStatic): longitude linear, latitude
linear em Mercator. Transparente dentro do alcance = sem eco (0 mm/h); cor fora da legenda, máscara fixa (texto, borda)
e fora dos 250 km = sem valor (NaN).

A orientação leste-oeste não está confirmada (o painel passa leste antes de oeste): `pixel_de` aceita as duas, e a
conferência com os pluviômetros decide pela regra escrita antes (`conferencia.py`).
"""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from mapi_ai.radar import legenda as LG
from mapi_ai.rain import config as RC

RADAR_DIR = Path(os.environ.get("MAPI_RADAR_DIR", RC.ROOT.parent / "radar-apac"))
OESTE, LESTE, SUL, NORTE = -37.7434, -33.1681, -10.462, -5.92565
N = 700
RADAR_LAT, RADAR_LON, RAIO_KM = -8.19, -35.464, 250.0
ORIENTACOES = ("OESTE_A_LESTE", "LESTE_A_OESTE")


def _merc(lat: float) -> float:
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def pixel_de(lat: float, lon: float, orientacao: str = "OESTE_A_LESTE") -> tuple[int, int]:
    """(linha, coluna) do pixel que contém (lat, lon)."""
    lin = (_merc(NORTE) - _merc(lat)) / (_merc(NORTE) - _merc(SUL)) * N
    frac = (lon - OESTE) / (LESTE - OESTE)
    col = frac * N if orientacao == "OESTE_A_LESTE" else (1 - frac) * N
    return int(math.floor(lin)), int(math.floor(col))


def coord_de(lin: float, col: float, orientacao: str = "OESTE_A_LESTE") -> tuple[float, float]:
    """(lat, lon) do centro do pixel."""
    y = _merc(NORTE) - (lin + 0.5) / N * (_merc(NORTE) - _merc(SUL))
    lat = math.degrees(2 * math.atan(math.exp(y)) - math.pi / 2)
    frac = (col + 0.5) / N
    lon = OESTE + frac * (LESTE - OESTE) if orientacao == "OESTE_A_LESTE" else LESTE - frac * (LESTE - OESTE)
    return lat, lon


def _grade_latlon(orientacao: str = "OESTE_A_LESTE"):
    lins = np.arange(N) + 0.5
    ys = _merc(NORTE) - lins / N * (_merc(NORTE) - _merc(SUL))
    lats = np.degrees(2 * np.arctan(np.exp(ys)) - np.pi / 2)
    fr = (np.arange(N) + 0.5) / N
    lons = OESTE + fr * (LESTE - OESTE) if orientacao == "OESTE_A_LESTE" else LESTE - fr * (LESTE - OESTE)
    return np.meshgrid(lats, lons, indexing="ij")


def dentro_do_alcance(orientacao: str = "OESTE_A_LESTE") -> np.ndarray:
    lat, lon = _grade_latlon(orientacao)
    p1, p2 = np.radians(RADAR_LAT), np.radians(lat)
    d = 2 * 6371.0 * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon - RADAR_LON) / 2) ** 2))
    return d <= RAIO_KM


@dataclass
class Campo:
    lo: np.ndarray            # mm/h, limite inferior da classe (conservador); NaN = sem valor
    hi: np.ndarray            # mm/h, limite superior
    frac_sem_valor: float     # dentro do alcance
    sha256: str
    legenda: str = LG.VERSAO
    inferida: bool = LG.INFERIDA


def _lut():
    lo, hi = {}, {}
    for rgb, (a, b) in LG.CORES.items():
        k = (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]
        lo[k], hi[k] = a, b
    return lo, hi


_LO, _HI = _lut()


def campo_de_array(a: np.ndarray, sha256: str = "", mascara: np.ndarray | None = None) -> Campo:
    a = np.asarray(a)
    alcance = dentro_do_alcance()
    cor = (a[..., 0].astype(np.int64) << 16) | (a[..., 1].astype(np.int64) << 8) | a[..., 2].astype(np.int64)
    visivel = a[..., 3] > 0
    lo = np.full(a.shape[:2], np.nan)
    hi = np.full(a.shape[:2], np.nan)
    lo[~visivel], hi[~visivel] = 0.0, 0.0
    for k in np.unique(cor[visivel]):
        m = visivel & (cor == k)
        if int(k) in _LO:
            lo[m], hi[m] = _LO[int(k)], _HI[int(k)]
    fora = ~alcance if mascara is None else (~alcance | mascara)
    lo[fora], hi[fora] = np.nan, np.nan
    return Campo(lo, hi, float(np.isnan(lo[alcance]).mean()), sha256)


def campo(path, mascara: np.ndarray | None = None) -> Campo:
    p = Path(path)
    raw = p.read_bytes()
    a = np.asarray(Image.open(p).convert("RGBA"))
    return campo_de_array(a, hashlib.sha256(raw).hexdigest(), mascara)


def mascara_fixa(imagens, n_limpas: int = 20, frac: float = 0.9) -> np.ndarray:
    """Pixels coloridos em pelo menos `frac` das `n_limpas` imagens com menos pixels coloridos (céu limpo): texto, borda,
    eco fixo. Regra escrita antes de olhar a conferência."""
    arrs = [np.asarray(x) for x in imagens]
    cont = [int((x[..., 3] > 0).sum()) for x in arrs]
    limpas = [arrs[i] for i in np.argsort(cont, kind="stable")[:n_limpas]]
    vis = np.mean([x[..., 3] > 0 for x in limpas], axis=0)
    return vis >= frac
