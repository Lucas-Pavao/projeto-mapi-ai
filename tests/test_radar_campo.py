"""Radar da APAC, bloco R1: do PNG do CAPPI ao campo de chuva em mm/h (legenda inferida; projeto-mapi-api/docs/extratos/radar-apac.md)."""
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mapi_ai.radar import campo as CA
from mapi_ai.radar import legenda as LG


def test_cor_conhecida_vira_classe():
    assert LG.classe((255, 255, 0)) == (25.0, 43.0)
    assert LG.classe((165, 255, 255)) == (0.0, 0.5)
    assert LG.classe((255, 64, 0)) == (125.0, 213.0)


def test_cinza_e_cor_desconhecida_sao_sem_valor():
    assert LG.classe((200, 200, 200)) is None
    assert LG.classe((1, 2, 3)) is None
    assert LG.LEGENDA_SHA256.startswith("badc7ad0") and LG.INFERIDA is True


def _png(tmp_path, pixels):
    a = np.zeros((700, 700, 4), np.uint8)
    for (r, c), rgba in pixels.items():
        a[r, c] = rgba
    p = tmp_path / "x.png"
    Image.fromarray(a, "RGBA").save(p)
    return p


def test_png_vira_grade_com_sem_valor(tmp_path):
    p = _png(tmp_path, {(350, 350): (255, 255, 0, 255), (350, 351): (200, 200, 200, 255), (350, 352): (9, 9, 9, 255)})
    g = CA.campo(p)
    assert g.lo[350, 350] == 25.0 and g.hi[350, 350] == 43.0
    assert np.isnan(g.lo[350, 351]) and np.isnan(g.lo[350, 352])           # cinza e cor estranha: sem valor, nunca zero
    assert g.lo[350, 349] == 0.0                                            # transparente dentro do alcance: sem eco
    assert np.isnan(g.lo[0, 0])                                             # canto: fora dos 250 km
    assert 0 < g.frac_sem_valor < 1


def test_georreferencia_ida_e_volta():
    for o in ("OESTE_A_LESTE", "LESTE_A_OESTE"):
        lin, col = CA.pixel_de(-8.107984, -34.927161, o)
        lat, lon = CA.coord_de(lin, col, o)
        assert abs(lat + 8.107984) < 0.004 and abs(lon + 34.927161) < 0.004
    a = CA.pixel_de(-8.10, -34.0, "OESTE_A_LESTE")[1]; b = CA.pixel_de(-8.10, -34.0, "LESTE_A_OESTE")[1]
    assert a > 350 > b                                                      # leste fica à direita só na primeira


def test_radar_fica_perto_do_centro_e_raio_de_250_km():
    lin, col = CA.pixel_de(CA.RADAR_LAT, CA.RADAR_LON, "OESTE_A_LESTE")
    assert abs(lin - 350) < 5 and abs(col - 350) < 5
    assert CA.dentro_do_alcance().sum() == pytest.approx(math.pi * (250 / 0.72) ** 2, rel=0.08)


def test_mascara_de_ceu_limpo(tmp_path):
    ims = []
    for k in range(30):
        a = np.zeros((700, 700, 4), np.uint8)
        a[5, 5] = (255, 255, 255, 255)                                    # texto fixo em toda imagem
        if k >= 20:
            a[300:320, 300:320] = (255, 255, 0, 255)                       # chuva só nas 10 últimas
        ims.append(a)
    m = CA.mascara_fixa(ims, n_limpas=20, frac=0.9)
    assert m[5, 5] and not m[310, 310]


ARQ = CA.RADAR_DIR
CAPPI_12_13 = sorted(list((ARQ / "2026/11/12").glob("*.cappi1km_trans.png")) + list((ARQ / "2026/11/13").glob("*.cappi1km_trans.png")))


@pytest.mark.skipif(len(CAPPI_12_13) < 100, reason="arquivo do radar ausente")
def test_cappi_de_12_e_13_so_tem_cores_da_legenda():
    # o extrato contou 117 quando foi escrito (13/11, de manhã); o arquivo hoje tem os dois dias inteiros
    assert len(CAPPI_12_13) >= 117
    estranhas = set()
    for p in CAPPI_12_13:
        a = np.asarray(Image.open(p).convert("RGBA"))
        cores = {tuple(c) for c in np.unique(a[a[..., 3] > 0][:, :3], axis=0)}
        estranhas |= {c for c in cores if LG.classe(c) is None and c != (200, 200, 200)}
    assert estranhas == set()
