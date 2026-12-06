"""
Relatórios e datasets do MAPi para download (onda 19, pedido do Lucas em 05/12). Só leitura.

- GET /v1/relatorios                          lista: todo reports/**/RELATORIO.md vira um relatório (nome = caminho com "__")
- GET /v1/relatorios/{nome}                   o Markdown e a lista de arquivos da pasta (md, json, csv, png, txt)
- GET /v1/relatorios/{nome}/arquivos/{arq}    um arquivo da pasta (só os da lista; nada de caminho livre)
- GET /v1/datasets                            catálogo fechado (DATASETS) com tamanho, linhas e SHA-256
- GET /v1/datasets/{nome}                     o arquivo

Segurança: os nomes vêm de listas montadas no servidor; o pedido nunca vira caminho. A API (Java) expõe isto só para ADMIN.
"""
from __future__ import annotations

import gzip
import hashlib
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
EXT = {".md": "text/markdown; charset=utf-8", ".json": "application/json", ".csv": "text/csv; charset=utf-8",
       ".png": "image/png", ".txt": "text/plain; charset=utf-8", ".gz": "application/gzip"}
DATASETS = {
    "replicavel_ponto_dia": ("reports/replicavel/dataset_replicavel.csv",
                             "Ponto-dia dos 5 pontos (2021-09 a 2024-06): gatilho, suscetibilidade, saída, rótulo da Defesa Civil "
                             "e linhas de base (onda 19, etapas 4 e 5)"),
    "ficha_lugares_etapa3": ("data/replicavel/ficha_etapa3.csv",
                             "Ficha do lugar dos 28 lugares citados pela CTTU (POS_) e 376 de comparação (CMP_) (onda 19, etapa 3)"),
    "ficha_pontos": ("data/replicavel/ficha_pontos.csv", "Ficha do lugar dos 5 pontos (onda 19, etapa 1)"),
    "indice_ponto_dia": ("reports/indice/indice.json", "Índice caixa branca (ADR 0031): métricas e curvas"),
}
for _slug in ("AV_RECIFE_IBURA", "MASCARENHAS_IMBIRIBEIRA", "AGAMENON_DERBY", "CIN_UFPE", "JABOATAO_CENTRO"):
    DATASETS[f"chuva_10min_{_slug.lower()}"] = (f"data/chuva_ponto/MAIS_PROXIMA/serie10min_{_slug}.csv.gz",
                                                f"Série de 10 min da chuva do ponto {_slug}, estação mais próxima (ADR 0037)")

router = APIRouter()


def _relatorios() -> dict[str, Path]:
    out = {}
    for f in sorted(REPORTS.rglob("RELATORIO.md")):
        nome = "__".join(f.parent.relative_to(REPORTS).parts) or "raiz"
        out[nome] = f.parent
    return out


def _titulo(md: Path) -> str:
    for linha in md.read_text(encoding="utf-8").splitlines():
        if linha.startswith("# "):
            return linha[2:].strip()
    return md.parent.name


def _arquivos(pasta: Path) -> list[Path]:
    return sorted(p for p in pasta.iterdir() if p.is_file() and p.suffix in EXT)


@lru_cache(maxsize=64)
def _meta(path: str, mtime: float) -> dict:
    p = Path(path)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    linhas = None
    if p.suffix == ".csv":
        linhas = sum(1 for _ in open(p, encoding="utf-8")) - 1
    elif p.name.endswith(".csv.gz"):
        with gzip.open(p, "rt", encoding="utf-8") as g:
            linhas = sum(1 for _ in g) - 1
    return {"sha256": h, "bytes": p.stat().st_size, "linhas": linhas}


@router.get("/v1/relatorios")
def lista_relatorios():
    return [{"nome": n, "titulo": _titulo(p / "RELATORIO.md"), "arquivos": len(_arquivos(p))} for n, p in _relatorios().items()]


@router.get("/v1/relatorios/{nome}")
def relatorio(nome: str):
    pasta = _relatorios().get(nome)
    if pasta is None:
        raise HTTPException(404, "relatório não encontrado")
    return {"nome": nome, "titulo": _titulo(pasta / "RELATORIO.md"),
            "markdown": (pasta / "RELATORIO.md").read_text(encoding="utf-8"),
            "arquivos": [{"nome": a.name, "bytes": a.stat().st_size} for a in _arquivos(pasta)]}


@router.get("/v1/relatorios/{nome}/arquivos/{arquivo}")
def arquivo_relatorio(nome: str, arquivo: str):
    pasta = _relatorios().get(nome)
    alvo = None if pasta is None else next((a for a in _arquivos(pasta) if a.name == arquivo), None)
    if alvo is None:
        raise HTTPException(404, "arquivo não encontrado")
    return FileResponse(alvo, media_type=EXT[alvo.suffix], filename=alvo.name)


@router.get("/v1/datasets")
def lista_datasets():
    out = []
    for nome, (rel, desc) in DATASETS.items():
        p = ROOT / rel
        item = {"nome": nome, "descricao": desc, "arquivo": Path(rel).name, "disponivel": p.exists()}
        if p.exists():
            item.update(_meta(str(p), p.stat().st_mtime))
        out.append(item)
    return out


@router.get("/v1/datasets/{nome}")
def dataset(nome: str):
    if nome not in DATASETS:
        raise HTTPException(404, "dataset não encontrado")
    p = ROOT / DATASETS[nome][0]
    if not p.exists():
        raise HTTPException(404, "arquivo do dataset ausente nesta imagem")
    suf = ".gz" if p.name.endswith(".gz") else p.suffix
    return FileResponse(p, media_type=EXT.get(suf, "application/octet-stream"), filename=p.name)
