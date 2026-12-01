"""A imagem da IA sai sem o TensorFlow (decisão do Lucas, 30/11): o serviço sobe e responde sem ele; a LSTM do nível do rio
(caminho legado de treino) fica opcional, em requirements-legado.txt."""
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]


def test_requirements_do_servico_nao_tem_tensorflow():
    reqs = (RAIZ / "requirements.txt").read_text().lower()
    assert "tensorflow" not in reqs and "keras" not in reqs
    assert "tensorflow" in (RAIZ / "requirements-legado.txt").read_text().lower()


def test_servico_sobe_e_responde_sem_tensorflow():
    code = ("import sys; sys.modules['tensorflow'] = None; sys.modules['keras'] = None\n"
            "from fastapi.testclient import TestClient\n"
            "from mapi_ai import app as A\n"
            "r = TestClient(A.app).get('/health'); assert r.status_code == 200, r.text\n"
            "assert 'tensorflow' not in [m for m in sys.modules if sys.modules[m] is not None]\n"
            "print('ok', r.json()['rain_model_version'])")
    out = subprocess.run([sys.executable, "-c", code], cwd=RAIZ, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1].startswith("ok")      # a carga dos modelos imprime antes


def test_lstm_legada_sem_tensorflow_da_erro_claro(monkeypatch):
    monkeypatch.setitem(sys.modules, "tensorflow", None)
    from mapi_ai import models
    importlib.reload(models)
    with pytest.raises(ImportError, match="requirements-legado.txt"):
        models.get_lstm_model((24, 3))
