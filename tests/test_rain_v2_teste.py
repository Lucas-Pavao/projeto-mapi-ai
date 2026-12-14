"""Travas da abertura única do teste do rain_v2.1 (mapi_ai/rain_v2/teste.py). Nenhum teste aqui lê o bloco de 2026."""
import json

import pytest

from mapi_ai.rain_v2 import rotulos as R
from mapi_ai.rain_v2 import teste as TT


def test_linhas_recusa_teste_sem_a_flag():
    with pytest.raises(PermissionError):
        R.linhas(blocos=("teste",))


def test_avaliar_recusa_sem_registro(tmp_path, monkeypatch):
    monkeypatch.setattr(TT, "REGISTRO", tmp_path / "ABERTURA-TESTE.json")
    with pytest.raises(SystemExit, match="falta o registro"):
        TT.conferir()


def test_registrar_recusa_se_ja_existe(tmp_path, monkeypatch):
    reg = tmp_path / "ABERTURA-TESTE.json"
    reg.write_text("{}")
    monkeypatch.setattr(TT, "REGISTRO", reg)
    monkeypatch.setattr(TT.C, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="uma vez só"):
        TT.registrar()


def test_avaliar_recusa_registro_fora_do_git(tmp_path, monkeypatch):
    reg = tmp_path / "ABERTURA-TESTE.json"
    reg.write_text(json.dumps({"sha256": {}}))
    monkeypatch.setattr(TT, "REGISTRO", reg)
    monkeypatch.setattr(TT.C, "ROOT", tmp_path)
    monkeypatch.setattr(TT, "_git", lambda *a: "")
    with pytest.raises(SystemExit, match="commitado"):
        TT.conferir()


def test_avaliar_recusa_se_hash_mudou(tmp_path, monkeypatch):
    reg = tmp_path / "ABERTURA-TESTE.json"
    reg.write_text(json.dumps({"sha256": {"modelo_joblib": "a"}}))
    monkeypatch.setattr(TT, "REGISTRO", reg)
    monkeypatch.setattr(TT, "SAIDA", tmp_path / "teste.json")
    monkeypatch.setattr(TT.C, "ROOT", tmp_path)
    monkeypatch.setattr(TT, "_git", lambda *a: "" if a[0] == "status" else "x")
    monkeypatch.setattr(TT, "impressoes", lambda: {"modelo_joblib": "b"})
    with pytest.raises(SystemExit, match="mudaram"):
        TT.conferir()


def test_avaliar_recusa_segunda_vez(tmp_path, monkeypatch):
    reg = tmp_path / "ABERTURA-TESTE.json"
    reg.write_text(json.dumps({"sha256": {}}))
    (tmp_path / "teste.json").write_text("{}")
    monkeypatch.setattr(TT, "REGISTRO", reg)
    monkeypatch.setattr(TT, "SAIDA", tmp_path / "teste.json")
    monkeypatch.setattr(TT.C, "ROOT", tmp_path)
    monkeypatch.setattr(TT, "_git", lambda *a: "" if a[0] == "status" else "x")
    with pytest.raises(SystemExit, match="uma vez só"):
        TT.conferir()
