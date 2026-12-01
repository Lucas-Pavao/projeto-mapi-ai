"""O cartão da tela Modelo sai dos relatórios e da configuração da api (scripts/modelo_card.py)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
API = ROOT.parent / "projeto-mapi-api"
pytestmark = pytest.mark.skipif(not (API / "src/main/resources/application.yml").exists(),
                                reason="precisa do projeto-mapi-api ao lado")


def _mod():
    spec = importlib.util.spec_from_file_location("modelo_card", ROOT / "scripts/modelo_card.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    return _mod().modelo_card(tmp_path_factory.mktemp("saida"), API)


def test_reconstrucao_usa_as_regras_no_ar(card):
    f13 = json.loads((ROOT / "reports/fase13/resultado.json").read_text())
    por = {r["slug"]: r for r in card["reconstrucao"]}
    assert por["MASCARENHAS_IMBIRIBEIRA"]["regras"] == "B"
    assert por["AGAMENON_DERBY"]["regras"] == "ABCD"
    for slug, r in por.items():
        rod = f13["pontos"][slug]["rodadas"][r["regras"]]
        assert r["alertaAno"] == round(rod["dias_ALERTA_ano"], 2)
        assert r["passa"] == (rod["dias_ALERTA_ano"] <= f13["pontos"][slug]["dias_FORTE_ano"])
    assert [r["alertaAno"] for r in card["reconstrucao"]] == sorted((r["alertaAno"] for r in card["reconstrucao"]), reverse=True)


def test_fisica_tem_so_tres_estados(card):
    for linha in card["fisica"]:
        for k in ("A", "B", "C", "D", "mare", "limpeza"):
            assert linha[k] in {"NIVEL", "INFO", "NAO_SE_APLICA"}


def test_chuva_bate_com_os_relatorios(card):
    a = card["chuva"]["v1xv3"]["alerta"]["rain_v1"]
    assert (a["avisados"], a["eventos"], a["antecedenciaMin"]) == (19, 28, 20.0)
    assert card["chuva"]["v1xv3"]["ganho"]["rain_v1"]["1h"] == 0.364


def test_sem_frase_antiga(card):
    texto = json.dumps({k: v for k, v in card.items() if k != "validacaoAntiga"}, ensure_ascii=False).lower()
    assert "nunca dispara" not in texto and "não acumula" not in texto
