"""
Cartão da tela Modelo (prompt do front de 01/12/2026): `modelo_card.json`, gerado dos relatórios e da configuração, nunca
digitado. Cada número tem a fonte ao lado (`fontes`). Textos fixos só onde a fonte é um documento (ADR), com a referência.

Fontes:
- reconstrução de 5 anos por ponto: reports/fase13/resultado.json, na combinação de regras que está no ar;
- física por ponto: projeto-mapi-api/src/main/resources/application.yml (`mapi.alerta.fisica.pontos`, `terrain-review`)
  e os padrões de AlertaProperties.java (saídas e modo do refluxo) e LimpezaProperties.java (modo geral da limpeza);
- validação de 2027: projeto-mapi-api/docs/PRE-REGISTRO-REGRA-SO-CHUVA-2027.md (números lidos do texto; falha se mudar);
- chuva: reports/v4/rain/evaluation.json, reports/rain_v3/evaluation.json, reports/rain_v1b/regras_alerta.json,
  reports/rain_v3/regras_alerta.json, reports/cqr/cqr.json, reports/fase15/checagem_ibura.json (+ .md, normal INMET);
- testados: reports/day_risk, v4/rain_v2, radar, generico, indice, calibracao e cqr;
- validação de 20/11: o regressao_card.json que já está na pasta de saída (front).

Uso: python scripts/modelo_card.py <pasta de saída do front: src/features/model/data> [pasta do projeto-mapi-api]
"""
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
NOMES = {"AV_RECIFE_IBURA": "Ibura", "CIN_UFPE": "CIn", "AGAMENON_DERBY": "Derby", "JABOATAO_CENTRO": "Jaboatão",
         "MASCARENHAS_IMBIRIBEIRA": "Mascarenhas"}


def _j(p: Path):
    return json.loads(p.read_text())


def br(x, n: int) -> str:
    """Número no formato do Brasil, com n casas."""
    return f"{x:.{n}f}".replace(".", ",")


def _r(x, n=3):
    return None if x is None else round(float(x), n)


# ---------------------------------------------------------------- configuração da api (sem pyyaml)

def _bloco_yaml(texto: str, caminho: list[str]) -> list[str]:
    """Linhas do bloco YAML no caminho dado (por indentação), sem comentários."""
    linhas = [l.split(" #")[0].rstrip() for l in texto.splitlines()]
    ini, ind = 0, -1
    for chave in caminho:
        for i in range(ini, len(linhas)):
            l = linhas[i]
            if l.strip() == f"{chave}:" and (len(l) - len(l.lstrip())) > ind:
                ini, ind = i + 1, len(l) - len(l.lstrip())
                break
        else:
            raise ValueError(f"chave {chave} não achada em {caminho}")
    out = []
    for l in linhas[ini:]:
        if l.strip() and (len(l) - len(l.lstrip())) <= ind:
            break
        if l.strip():
            out.append(l)
    return out


def config_api(api: Path) -> dict:
    yml = (api / "src/main/resources/application.yml").read_text()
    pontos: dict[str, dict] = {}
    atual = None
    for l in _bloco_yaml(yml, ["mapi", "alerta", "fisica", "pontos"]):
        m = re.match(r"^\s+([A-Z_]+):\s*$", l)
        if m:
            atual = pontos.setdefault(m.group(1), {})
            continue
        m = re.match(r"^\s+([a-z-]+):\s*(\S+)\s*$", l)
        if m and atual is not None:
            atual[m.group(1)] = m.group(2)
    mc = re.search(r"metodo-chuva-ponto:\s*\$\{\w+:(\w+)\}", yml)
    if not mc:
        raise ValueError("metodo-chuva-ponto não achado no application.yml")
    m = re.search(r"terrain-review:\s*\[(.*?)\]", yml)
    revisao = [s.strip() for s in m.group(1).split(",") if s.strip()] if m else None
    if revisao is None:
        raise ValueError("terrain-review não achado no application.yml")

    java = (api / "src/main/java/com/projeto/mapi/config/AlertaProperties.java").read_text()
    refluxo_geral = re.search(r"class Refluxo \{.*?private String modo = \"(\w+)\"", java, re.S).group(1)
    saidas = {s: (modo or refluxo_geral) for s, modo in
              re.findall(r'm\.put\("(\w+)", Saida\.of\([^)]*?(?:, "(\w+)")?\)\)', java)}
    limp = (api / "src/main/java/com/projeto/mapi/config/LimpezaProperties.java").read_text()
    limpeza_geral = re.search(r'private String modoNoAlerta = "(\w+)"', limp).group(1)
    return {"pontos": pontos, "revisao": revisao, "saidas": saidas, "limpezaGeral": limpeza_geral,
            "metodoChuvaPonto": mc.group(1)}


def fisica_e_regras(cfg: dict, f13: dict) -> tuple[list, dict]:
    """Estado de cada regra por ponto e a combinação que vai ao nível (letras ordenadas)."""
    linhas, no_nivel = [], {}
    for slug, nome in NOMES.items():
        p = cfg["pontos"].get(slug, {})
        aplic = set(f13["pontos"][slug]["regras_aplicaveis"])
        mare = cfg["saidas"].get(slug)                      # None = sem saída cadastrada
        area = p.get("area-regra", "VIA_CITADA")
        refl = p.get("refluxo-regra", "LINEAR")
        canal = p.get("canal-modo", "OFF")
        limpeza = p.get("limpeza-modo", cfg["limpezaGeral"])

        def estado(aplica: bool, modo: str) -> str:
            if not aplica or modo == "OFF":
                return "NAO_SE_APLICA"
            return {"NIVEL": "NIVEL", "INFO": "INFO"}[modo]

        a = estado("A" in aplic, "NIVEL" if area == "QUALQUER_VIA_CAPTACAO" else "OFF")
        b = estado("B" in aplic and mare is not None and refl == "CARGA", mare or "OFF")
        c = estado("C" in aplic, limpeza)
        d = estado("D" in aplic, canal)
        m = estado(mare is not None, mare or "OFF")
        # C é o modo da limpeza no código (Fisica.Ponto.limpezaModo): uma coluna só, "C · Limpeza" (decisão do Lucas, 01/12).
        regras = {"A": a, "B": b, "C": c, "D": d, "mare": m}
        no_nivel[slug] = "".join(k for k in "ABCD" if regras[k] == "NIVEL") or "hoje"
        linhas.append({"slug": slug, "nome": nome, **regras})
    return linhas, no_nivel


# ---------------------------------------------------------------- blocos

def saidas_revisao(f13: dict, cfg: dict) -> list:
    """Pontos em revisão de terreno na Fase 13 que já não estão no `terrain-review`, com a data da segunda rodada."""
    rel = (REP / "fase13/RELATORIO.md").read_text()
    data = re.search(r"## Segunda rodada.*?Rodada em (\d\d)/(\d\d)/(\d{4})", rel, re.S)
    if not data:
        raise ValueError("data da segunda rodada não achada em reports/fase13/RELATORIO.md")
    iso = f"{data.group(3)}-{data.group(2)}-{data.group(1)}"
    return [{"slug": s, "nome": NOMES[s], "data": iso, "fonte": "reports/fase13/RELATORIO.md (segunda rodada); ADR 0035"}
            for s, p in f13["pontos"].items() if p["status_terreno"] == "EM_REVISAO" and s not in cfg["revisao"]]


def reconstrucao(f13: dict, no_nivel: dict) -> list:
    out = []
    for slug, nome in NOMES.items():
        P = f13["pontos"][slug]
        chave = no_nivel[slug]
        r = P["rodadas"][chave]
        forte = P["dias_FORTE_ano"]
        hoje = P["rodadas"]["hoje"]
        out.append({"slug": slug, "nome": nome, "regras": chave if chave != "hoje" else "regra de hoje",
                    "forteAno": _r(forte, 2), "alertaAno": _r(r["dias_ALERTA_ano"], 2),
                    "alertaOuAtencaoAno": _r(r["dias_ALERTA_ou_ATENCAO_ano"], 2),
                    "passa": r["dias_ALERTA_ano"] <= forte,
                    "anosCalculados": P["anos_calculados"],
                    "regraDeHoje": {"alertaAno": _r(hoje["dias_ALERTA_ano"], 2),
                                    "alertaOuAtencaoAno": _r(hoje["dias_ALERTA_ou_ATENCAO_ano"], 2)}})
    out.sort(key=lambda x: (-x["alertaAno"], -x["alertaOuAtencaoAno"]))
    return out


def validacao_2027(api: Path) -> dict:
    t = (api / "docs/PRE-REGISTRO-REGRA-SO-CHUVA-2027.md").read_text()

    def num(rx: str) -> float:
        m = re.search(rx, t, re.S)
        if not m:
            raise ValueError(f"o pré-registro mudou: {rx}")
        return float(m.group(1).replace(".", "").replace(",", ".")) if "," in m.group(1) else float(m.group(1))

    limiar = num(r"somar\s+\*\*≥ ([\d,]+) mm\*\*")
    l_liga = num(r"L_liga = ([\d,]+)")
    pod = num(r"POD ≥ ([\d,]+) com FAR")
    far = num(r"FAR ≤ ([\d,]+) no total")
    boot = int(num(r"B = (\d+), semente"))
    minimo = int(num(r"Com menos de (\d+) eventos"))
    return {
        "fonte": "projeto-mapi-api/docs/PRE-REGISTRO-REGRA-SO-CHUVA-2027.md (com a emenda 1)",
        "status": "proposta",
        "numerosAbertos": t.count("[fechar]") > 0,
        "candidatas": [
            {"id": "ALERTA_UNICO", "nome": "Alerta único", "papel": "em sombra hoje",
             "texto": "O alerta de hoje: balde a 10 min com a física por ponto; nível pela regra de 15 cm."},
            {"id": "R60", "nome": "R60", "papel": "candidata principal",
             "texto": f"ALERTA se a chuva medida no ponto em 60 min somar ≥ {br(limiar, 2)} mm (estação mais próxima)."},
            {"id": "R_PREV", "nome": "R-prev", "papel": "com antecedência",
             "texto": f"P(chuva forte em 1 h) do rain_v1 ≥ {br(l_liga, 4)} ou o ALERTA medido de 10 min. Mede a antecedência; não decide."},
        ],
        "regraDecisao": {
            "pod": pod, "far": far, "bootstrap": boot, "minEventos": minimo,
            "texto": (f"A R60 vira o alerta principal se tiver POD ≥ {br(pod, 1)} com FAR ≤ {br(far, 1)} e CSI não abaixo do "
                      f"alerta único; empate fica com a R60; com menos de {minimo} eventos, inconclusivo."),
        },
    }


def chuva(saida: Path, metodo_no_ar: str) -> dict:
    v1 = _j(REP / "v4/rain/evaluation.json")
    v3 = _j(REP / "rain_v3/evaluation.json")
    r1 = _j(REP / "rain_v1b/regras_alerta.json")["teste"]["escolhido"]
    r3 = _j(REP / "rain_v3/regras_alerta.json")["teste"]["escolhido"]

    def ganho(ev: dict) -> dict:
        out = {}
        for h, H in ev["horizons"].items():
            t = H["teste"]
            out[h] = _r(1 - t[H["escolhido"]]["todas"]["pinball"] / t["climatologia"]["todas"]["pinball"])
        return out

    def regras(r: dict) -> dict:
        return {"eventos": r["eventos"], "avisados": r["avisados"], "antecedenciaMin": r["antecedencia_mediana_min"],
                "antecedenciaIc95": r["antecedencia_ic95"], "falsosPorEvento": _r(r["falsos_por_evento_depois"], 2)}

    cqr = _j(REP / "cqr/cqr.json")
    rotulos = {"todas": "Todas as horas", "ja_chove": "Já chove no ponto", "ja_chove_forte": "Já chove forte",
               "diagnostico_choveu_forte_depois": "A chuva forte ainda vem"}
    cobertura = []
    for k, rot in rotulos.items():
        o = cqr["horizons"]["1h"]["q95"]["recortes"][k]["original"]
        cobertura.append({"recorte": k, "rotulo": rot, "cobertura": o["cobertura"], "ic95": o["ic95"], "n": o["n"],
                          "dias": o["dias"]})

    f15 = _j(REP / "fase15/checagem_ibura.json")["resumo_5_pontos"]
    md = (REP / "fase15/checagem_ibura.md").read_text()
    normal = float(re.search(r"normal do Recife é de ([\d.]+,\d) mm", md).group(1).replace(".", "").replace(",", "."))
    metodos = [{"slug": s, "nome": NOMES[s], **{m: _r(f15[s][m]["total_mm_ano"], 1) for m in ("MAXIMO", "MAIS_PROXIMA", "IDW")}}
               for s in NOMES]
    return {
        "v1xv3": {"ganho": {"rain_v1": ganho(v1), "rain_v3": ganho(v3)},
                  "alerta": {"rain_v1": regras(r1), "rain_v3": regras(r3)}},
        "cqr": {"horizonte": "1h", "meta": 0.95, "recortes": cobertura,
                "Q_mm": {h: cqr["horizons"][h]["q95"]["Q_mm"] for h in cqr["horizons"]}},
        "metodos": {"normalMm": normal, "normalFonte": "INMET 1991–2020, estação 82900", "pontos": metodos,
                    "noAr": metodo_no_ar,
                    "noArFonte": "projeto-mapi-api application.yml, mapi.alerta.rain.metodo-chuva-ponto (ADR 0037)"},
    }


def testados() -> list:
    dr = _j(REP / "day_risk/evaluation.json")["decisao"]
    sat = _j(REP / "v4/rain_v2/criterios.json")["B"]["1h"]["gb_rede_om_sat"]
    sel = {v["modelo"]: v["pinball_validacao"] for v in _j(REP / "v4/rain_v2/selection.json")["horizons"]["1h"]["validacao"]}
    ganho_sat = 1 - sel["gb_rede_sat"] / sel["gb_rede"]
    noaa = re.search(r"aposentado pela NOAA em (\d\d/\d\d/\d{4})", (REP / "v4/rain_v2/RELATORIO.md").read_text()).group(1)
    crit_radar = float(re.search(r"Acerto < (\d,\d+)", (REP / "radar/DIAGNOSTICO.md").read_text()).group(1).replace(",", "."))
    rad = _j(REP / "radar/diagnostico_grade.json")["segunda_metade_escolhido"]
    gen = _j(REP / "generico/etapa2.json")["somado"]["5_pontos"]
    ind = _j(REP / "indice/indice.json")
    cal = _j(REP / "calibracao/calibracao.json")["pontos"]
    cqr = _j(REP / "cqr/cqr.json")["horizons"]
    lo = ind["fora_da_dobra"]["logistica"]
    regra6h = ind["fora_da_dobra"]["regra_6h_ge_25mm"]
    adot = sum(1 for v in cal.values() if v.get("adotado"))
    qmax = max(abs(cqr[h]["q95"]["Q_mm"]) for h in cqr)
    return [
        {"id": "dia_risco", "nome": "Dia de risco", "icone": "calendar", "numero": f"BSS {br(dr['bss_melhor'], 3)}",
         "unidade": "na validação", "status": "NAO_ADOTADO",
         "texto": f"O IC 95% ({br(dr['ic95_melhor'][0], 3)} a {br(dr['ic95_melhor'][1], 3)}) contém o zero; a regra escolhe a climatologia.",
         "fonte": "projeto-mapi-ai/reports/day_risk/RELATORIO.md"},
        {"id": "goes", "nome": "Satélite GOES", "icone": "satellite",
         "numero": f"{sat['avisados_antes_da_chuva']} de {sat['eventos']}", "unidade": "avisados antes de chover",
         "status": "NAO_ADOTADO", "texto": f"Ganho de {br(100 * ganho_sat, 1)}% no erro de quantil em 1 h (validação); nenhum aviso antes de chover. "
                 f"Produto aposentado pela NOAA em {noaa}.",
         "fonte": "projeto-mapi-ai/reports/v4/rain_v2/RELATORIO.md"},
        {"id": "radar", "nome": "Radar da APAC", "icone": "radar", "numero": f"acerto {br(rad['acerto'], 2)}",
         "unidade": f"contra o critério de {br(crit_radar, 1)}", "status": "PARADO",
         "texto": "A leitura da imagem (legenda inferida e georreferência) não reproduz os pluviômetros.",
         "fonte": "projeto-mapi-ai/reports/radar/DIAGNOSTICO.md"},
        {"id": "balde_generico", "nome": "Balde genérico", "icone": "bucket",
         "numero": f"Peirce {br(gen['generico']['peirce'], 3)}", "unidade": "somado nos 5 pontos",
         "status": "NAO_ADOTADO",
         "texto": f"Contra {br(gen['hoje']['peirce'], 3)} do alerta de hoje e {br(gen['so_chuva']['peirce'], 3)} da regra só de chuva.",
         "fonte": "projeto-mapi-ai/reports/generico/RELATORIO.md (ADR 0036)"},
        {"id": "indice", "nome": "Índice caixa branca", "icone": "chart", "numero": f"AUC {br(lo['auc'], 3)}",
         "unidade": "logística, fora da dobra", "status": "SO_COMPARACAO", "restritoAdmin": not ind.get("on_screen", False),
         "texto": f"A regra \"6 h ≥ 25 mm\" dá {br(regra6h['auc'], 3)}: o índice não supera a regra simples. Aval do orientador {ind.get('orientador')}.",
         "fonte": "projeto-mapi-ai/reports/indice/RELATORIO.md (ADR 0031)"},
        {"id": "calibracao", "nome": "Calibração inversa", "icone": "sliders", "numero": f"{adot} κ", "unidade": "adotados",
         "status": "SEM_KAPPA", "texto": "Ibura e CIn sem discriminação; Mascarenhas com IC de κ largo demais. Fica a faixa com fonte.",
         "fonte": "projeto-mapi-ai/reports/calibracao/RELATORIO.md"},
        {"id": "cqr", "nome": "CQR", "icone": "shield", "numero": "Q ≈ 0", "unidade": f"mm no q95 (|Q| ≤ {br(qmax, 4)})",
         "status": "NADA_MUDA", "texto": "O q95 já cobre mais de 95% na média; a falha está quando a chuva forte vem.",
         "fonte": "projeto-mapi-ai/reports/cqr/RELATORIO.md"},
    ]


def _commit(repo: Path) -> str:
    # a ponta da main de cada repositório (as versões que o prompt de 01/12 pede no ⓘ), não o branch de trabalho
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "main"], capture_output=True, text=True,
                          check=True).stdout.strip()


def modelo_card(saida: Path, api: Path) -> dict:
    f13 = _j(REP / "fase13/resultado.json")
    cfg = config_api(api)
    fis, no_nivel = fisica_e_regras(cfg, f13)
    rec = reconstrucao(f13, no_nivel)
    ch = chuva(saida, cfg["metodoChuvaPonto"])
    antigo = _j(saida / "regressao_card.json") if (saida / "regressao_card.json").exists() else None
    v1 = ch["v1xv3"]["alerta"]["rain_v1"]
    cob = {c["recorte"]: c["cobertura"] for c in ch["cqr"]["recortes"]}
    pior = rec[0]
    return {
        "geradoPor": "projeto-mapi-ai/scripts/modelo_card.py",
        "geradoEm": datetime.date.today().isoformat(),
        "versoes": {"ia": _commit(ROOT), "api": _commit(api)},
        "version": "flood_reg_v3",
        "rule": {
            "texto": "ALERTA se a lâmina do cenário q50 chega a 15 cm com a capacidade máxima da faixa; ATENÇÃO se só a do "
                     "q95 chega com a capacidade mínima; SEM DADO quando falta dado.",
            "fonte": "ADR 0032 e 0035",
            "niveis": [{"nivel": "HIGH", "texto": "q50 chega a 15 cm com Q_max"},
                       {"nivel": "MEDIUM", "texto": "só o q95 chega a 15 cm, com Q_min"},
                       {"nivel": "UNKNOWN", "texto": "falta dado: nunca vira \"sem alerta\""}],
        },
        "pipeline": [
            {"etapa": "Chuva medida", "estado": "DADO", "detalhe": "rede Cemaden/PED a 10 min, estação mais próxima"},
            {"etapa": "Previsão de chuva", "estado": "VALIDADO", "detalhe": "rain_v1: q50 e q95 em 1, 3 e 6 h, pico de 10 min"},
            {"etapa": "Balde a 10 min", "estado": "FISICA_SEM_CALIBRACAO", "detalhe": "capacidade em faixa com fonte, maré por passo"},
            {"etapa": "Física por ponto", "estado": "POR_CRITERIO", "detalhe": "regras A a D só onde passaram na reconstrução"},
            {"etapa": "Regra de 15 cm", "estado": "FIXADA_ANTES", "detalhe": "q50 = Alerta; só q95 = Atenção"},
        ],
        "pipelineFonte": "ADR 0030, 0032 e 0035",
        "kpis": {
            "pontosNoModelo": {"n": len(NOMES) - len(cfg["revisao"]), "de": len(NOMES), "emRevisao": cfg["revisao"],
                               "sairamDaRevisao": saidas_revisao(f13, cfg)},
            "avisoChuvaForte": {"antecedenciaMin": v1["antecedenciaMin"], "avisados": v1["avisados"], "eventos": v1["eventos"]},
            "faixaPessimista": {"cobertura": cob["todas"], "quandoForteVem": cob["diagnostico_choveu_forte_depois"]},
            "passamCriterio": {"n": sum(r["passa"] for r in rec), "de": len(rec),
                               "pior": {"nome": pior["nome"], "alertaAno": pior["alertaAno"], "forteAno": pior["forteAno"]}},
        },
        "reconstrucao": rec,
        "reconstrucaoFonte": "projeto-mapi-ai/reports/fase13/resultado.json (segunda rodada, regras no ar); "
                             "série de chuva MAXIMO de antes do alinhamento de 21/11",
        "fisica": fis,
        "fisicaFonte": "projeto-mapi-api application.yml (mapi.alerta.fisica.pontos) e padrões de AlertaProperties/LimpezaProperties",
        "validacao2027": validacao_2027(api),
        "validacaoAntiga": None if antigo is None else {"data": "2026-11-20", "versao": antigo["version"],
                                                        "itens": antigo["validation"]},
        "chuva": ch,
        "testados": testados(),
    }


if __name__ == "__main__":
    dst = Path(sys.argv[1])
    api = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT.parent / "projeto-mapi-api"
    card = modelo_card(dst, api)
    (dst / "modelo_card.json").write_text(json.dumps(card, indent=1, ensure_ascii=False) + "\n")
    print("ok", dst / "modelo_card.json")
