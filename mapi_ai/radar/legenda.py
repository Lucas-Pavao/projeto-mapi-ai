"""
Legenda do CAPPI da APAC em mm/h (projeto-mapi-api/docs/extratos/radar-apac.md, seção 4). A correspondência cor → classe é
INFERIDA (ordem e matiz das 13 cores das imagens contra a legenda do painel, `legenda_radar_apac.png`), não uma tabela
publicada: toda saída diz isso até a APAC confirmar (pedido 10, não enviado). Cor fora da tabela, inclusive o cinza
200,200,200 (o pixel mais comum), vira "sem valor": nunca zero, nunca chuva.
"""
from __future__ import annotations

LEGENDA_SHA256 = "badc7ad0671871d688eedc940e0104a54e269f500478fc737c6f12faf1085534"
VERSAO = "legenda-apac-cappi-inferida-v2"
INFERIDA = True

# cor RGB -> (limite inferior, limite superior) da classe, mm/h
CORES = {
    (165, 255, 255): (0.0, 0.5),
    (110, 200, 255): (0.5, 1.0),
    (55, 145, 255): (1.0, 1.5),
    (0, 90, 255): (1.5, 2.0),
    (170, 255, 0): (2.0, 3.0),
    (128, 206, 0): (3.0, 5.0),
    (85, 156, 0): (5.0, 8.0),
    (43, 107, 0): (8.0, 15.0),
    (0, 57, 0): (15.0, 25.0),
    (255, 255, 0): (25.0, 43.0),
    (255, 192, 0): (43.0, 73.0),
    (255, 128, 0): (73.0, 125.0),
    (255, 64, 0): (125.0, 213.0),
    # as duas do topo nunca apareceram nas imagens (12/11 a 30/11): cor tirada da própria legenda (legenda_radar_apac.png)
    (194, 0, 0): (213.0, 365.0),
    (255, 0, 255): (365.0, 1000.0),
}
NAO_OBSERVADAS = {(194, 0, 0), (255, 0, 255)}
LIMITES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 15.0, 25.0, 43.0, 73.0, 125.0, 213.0, 365.0)


def classe(rgb) -> tuple[float, float] | None:
    """(inferior, superior) em mm/h, ou None para cor fora da legenda."""
    return CORES.get(tuple(int(x) for x in rgb[:3]))


def valor(rgb) -> float | None:
    """mm/h: o limite inferior da classe (conservador); None = sem valor."""
    c = classe(rgb)
    return None if c is None else c[0]
