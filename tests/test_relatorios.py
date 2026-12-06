from fastapi.testclient import TestClient

from mapi_ai.relatorios import router
from fastapi import FastAPI

app = FastAPI()
app.include_router(router)
c = TestClient(app)


def test_lista_tem_o_relatorio_replicavel():
    nomes = {r["nome"] for r in c.get("/v1/relatorios").json()}
    assert "replicavel" in nomes and "suscetibilidade" in nomes


def test_relatorio_e_arquivo():
    r = c.get("/v1/relatorios/replicavel").json()
    assert r["markdown"].startswith("# ")
    assert any(a["nome"] == "replicavel.json" for a in r["arquivos"])
    assert c.get("/v1/relatorios/replicavel/arquivos/replicavel.json").status_code == 200


def test_nao_serve_caminho_fora_da_lista():
    assert c.get("/v1/relatorios/replicavel/arquivos/..%2F..%2Fmain.py").status_code == 404
    assert c.get("/v1/relatorios/..%2Fmapi_ai").status_code == 404
    assert c.get("/v1/datasets/..%2Fmain.py").status_code == 404


def test_dataset_replicavel_baixa_com_metadados():
    lst = {d["nome"]: d for d in c.get("/v1/datasets").json()}
    assert lst["replicavel_ponto_dia"]["disponivel"] and lst["replicavel_ponto_dia"]["linhas"] == 4715
    r = c.get("/v1/datasets/replicavel_ponto_dia")
    assert r.status_code == 200 and r.text.startswith("slug,dia,")
