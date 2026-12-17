"""
Monta o .xlsx da planilha da modelagem a partir dos CSV de reports/planilha_modelagem/ (chamado por
scripts/planilha_modelagem.py). Abas, nesta ordem: Como usar, Chuva por hora (por ponto), Transições (por ponto),
Base por ponto, Módulos, Varredura, Validação, Resultados Mercury.

Fórmulas vivas: Base por ponto (Q em mm/h, v_ficha, μ, λ, ρ, IDF) e Varredura (Q da grade, ρ, P(cheia)).
Células editáveis (amarelo, texto azul): A, V_dep, Q_cap, t_arm e C na Base por ponto; c_E em Módulos.
O arquivo sai com datas fixas dentro do zip, para o SHA-256 não mudar entre execuções.
"""
from __future__ import annotations

import re
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

FONTE = "Arial"
F_NORMAL = Font(name=FONTE, size=10)
F_TIT = Font(name=FONTE, size=12, bold=True)
F_CAB = Font(name=FONTE, size=10, bold=True)
F_NOTA = Font(name=FONTE, size=9, italic=True, color="555555")
F_EDIT = Font(name=FONTE, size=10, color="0000FF")
F_LINK = Font(name=FONTE, size=10, color="008000")
P_CAB = PatternFill("solid", fgColor="D9D9D9")
P_EDIT = PatternFill("solid", fgColor="FFFF00")
CITACAO = "DADOS DA REDE OBSERVACIONAL DO CEMADEN/MCTIC"
CLASSES = ("SECA", "FRACA", "MODERADA", "FORTE")
ABA_BASE = "'Base por ponto'"
_NUM = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")

# unidade de cada coluna dos CSV (o cabeçalho do .xlsx leva "nome (unidade)")
UNIDADE = {
    "horas": "h", "fracao_tempo": "fração", "media_mm_h": "mm/h", "mediana_mm_h": "mm/h", "p90_mm_h": "mm/h",
    "permanencia_media_h": "h", "permanencia_media_todos_h": "h", "episodios_completos": "contagem",
    "episodios_censurados": "contagem", "entradas": "contagem", "entradas_por_ano": "1/ano", "total_mm_ano": "mm/ano",
    "horas_validas": "h", "anos_validos": "anos", "normal_inmet_mm": "mm/ano", "normal_apac_mm": "mm/ano",
    "razao_inmet": "adim.", "razao_apac": "adim.", "ano_utc": "ano", "fracao_valida": "fração", "horas_mistas": "h",
    "horas_com_passo_de_bloco_longo": "h", "horas_com_chuva_de_bloco_longo": "h", "mm_de_bloco_longo": "mm",
    "mm_total": "mm", "horas_entre_0_e_0_2_mm": "h", "horas_entre_5_e_5_03_mm": "h", "N_ij": "contagem", "T_i_h": "h",
    "horas_classe_i": "h", "q_ij_por_h": "1/h", "atraso_h": "h", "instavel": "N < 5", "pi_cadeia": "fração",
    "fracao_aba2": "fração", "diferenca_pp": "p.p.", "permanencia_cadeia_h": "h", "km": "km", "fracao": "fração",
    "mes": "AAAA-MM UTC", "valor": "ver coluna unidade", "soleira_mdt_m": "m MDT", "soleira_nr_m": "m NR",
    "lo_nr_m": "m NR", "hi_nr_m": "m NR", "passos_10min_validos": "contagem", "fracao_tempo_acima_soleira": "fração",
    "duracao_media_h": "h", "sequencias_completas": "contagem", "ano": "ano", "dias_distintos": "dias",
    "ocorrencias": "contagem", "ocorrencias_logradouro": "contagem", "ocorrencias_bairro": "contagem",
    "dia_local": "data America/Recife", "max60_mm": "mm", "max60_fim_utc": "UTC", "max6h_mm": "mm", "tot24_mm": "mm",
    "horas_mod_forte_24h_antes": "h", "horas_validas_dia_anterior": "h", "preamar_proxima_utc": "UTC",
    "preamar_proxima_nr_m": "m NR", "preamar_max_dia_nr_m": "m NR", "pct_max60_mm": "fração dos dias <=",
    "pct_max6h_mm": "fração dos dias <=", "pct_tot24_mm": "fração dos dias <=",
    "pct_horas_mod_forte_24h_antes": "fração dos dias <=", "pct_preamar_max_dia_nr_m": "fração dos dias <=",
    "Q_cap_m3s": "m³/s", "Q_cap_mm_h_equiv": "mm/h", "I_mm_h": "mm/h", "C": "adim.", "A_m2": "m²", "rho": "adim.",
    "P_cheia_K5": "adim.",
}


def _cab(nome: str) -> str:
    u = UNIDADE.get(nome)
    if u is None and nome.startswith("leituras_"):
        u = "contagem"
    if u is None and nome.startswith("horas_validas"):
        u = "h"
    return f"{nome} ({u})" if u else nome


def _escreve_tabela(ws, df: pd.DataFrame, linha: int, col: int = 1, titulo: str | None = None) -> int:
    if titulo:
        ws.cell(linha, col, titulo).font = F_CAB
        linha += 1
    for j, c in enumerate(df.columns):
        cel = ws.cell(linha, col + j, _cab(c))
        cel.font, cel.fill = F_CAB, P_CAB
        cel.alignment = Alignment(wrap_text=True, vertical="top")
    for i, row in enumerate(df.itertuples(index=False), start=1):
        for j, v in enumerate(row):
            if isinstance(v, float) and pd.isna(v):
                v = None
            elif hasattr(v, "item"):
                v = v.item()
            elif isinstance(v, str) and _NUM.match(v):
                v = float(v)
            cel = ws.cell(linha + i, col + j, v)
            cel.font = F_NORMAL
            if isinstance(v, float):
                cel.number_format = "0.0000" if abs(v) < 10 else "#,##0.00"
    return linha + len(df) + 2


def _nota(ws, linha, texto, col=1):
    ws.cell(linha, col, texto).font = F_NOTA
    return linha + 1


def _larguras(ws, largura=16, primeira=26):
    for j in range(1, ws.max_column + 1):
        ws.column_dimensions[get_column_letter(j)].width = primeira if j == 1 else largura


def _edit(cel, comentario=None):
    cel.fill, cel.font = P_EDIT, F_EDIT
    if comentario:
        cel.comment = Comment(comentario, "planilha_modelagem")


def montar(pasta: Path, destino: Path):
    L = lambda n: pd.read_csv(pasta / n, keep_default_na=True)  # noqa: E731
    wb = Workbook()
    # ------------------------------------------------------------------ 1. Como usar
    ws = wb.active
    ws.title = "Como usar"
    ws["A1"] = "Planilha da modelagem da galeria (SPN no Mercury) — como usar"
    ws["A1"].font = F_TIT
    r = _nota(ws, 2, "Hora: UTC em todas as abas. Dia local (America/Recife) só nas colunas dia_local.")
    r = _nota(ws, r, "Células amarelas com texto azul são editáveis: A, V_dep, Q_cap, t_arm e C (Base por ponto); c_E (Módulos).")
    r = _nota(ws, r, "Exemplo de formato a preencher em Resultados Mercury: 0,0123 na coluna valor, com a unidade da linha.")
    r = _nota(ws, r, "Hipóteses (C = 0,85; t_arm = 0,5 h; c_E = 0,6; nível médio 1,28 m NR) estão marcadas HIPOTESE, nunca medida.")
    r = _nota(ws, r, CITACAO)
    _escreve_tabela(ws, L("aba1_como_usar.csv"), r + 1)
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 40
    ws.column_dimensions["C"].width = 110
    # ------------------------------------------------------------------ 2. Chuva por hora
    ws = wb.create_sheet("Chuva por hora (por ponto)")
    ws["A1"] = "Chuva por hora, por ponto e classe (hora em UTC, rotulada pelo fim)"
    ws["A1"].font = F_TIT
    r = _nota(ws, 2, CITACAO)
    r = _nota(ws, r, "principal = estação válida mais próxima a cada 10 min (ADR 0037) com QC OK/INFO (ADR 0041); "
                     "a_sem_qc = sem o QC; b_maximo = regra antiga do máximo (ADR 0022), só para mostrar a diferença.")
    r = _nota(ws, r, "Classes: SECA = 0; FRACA (0; 5); MODERADA [5; 25,15); FORTE >= 25,15 mm/h. Período: 01/09/2021 a 30/11/2026.")
    a2 = L("aba2_chuva_por_hora.csv")
    for var, tit in (("principal", "Série principal"), ("a_sem_qc", "Sensibilidade (a): sem o QC"),
                     ("b_maximo", "Sensibilidade (b): regra antiga do máximo")):
        r = _escreve_tabela(ws, a2[a2.variante == var], r + 1, titulo=tit)
    cob = L("aba2_cobertura_por_ano.csv")
    r = _escreve_tabela(ws, cob[cob.variante == "principal"], r + 1, titulo="Cobertura por ano (série principal)")
    r = _escreve_tabela(ws, L("aba2_estacao_da_hora.csv"), r + 1, titulo="Estação que deu cada hora (série principal)")
    r = _escreve_tabela(ws, L("aba2_qc_por_mes.csv"), r + 1, titulo="QC por mês: leituras por nível e horas válidas")
    _larguras(ws)
    # ------------------------------------------------------------------ 3. Transições
    ws = wb.create_sheet("Transições (por ponto)")
    ws["A1"] = "Transições entre classes, horas válidas seguidas (hora em UTC)"
    ws["A1"].font = F_TIT
    r = _nota(ws, 2, CITACAO)
    r = _nota(ws, r, "q_ij = N_ij / T_i (1/h); atraso = T_i / N_ij (h) vai no Mercury; T_i = horas na classe i com a hora seguinte válida; "
                     "lacuna quebra a sequência; N < 5 = instável.")
    tr = L("aba3_transicoes.csv")
    es = L("aba3_estacionaria.csv")
    for var in ("principal", "a_sem_qc", "b_maximo"):
        r = _escreve_tabela(ws, tr[tr.variante == var], r + 1, titulo=f"Transições — {var}")
        r = _escreve_tabela(ws, es[es.variante == var], r, titulo=f"Estado estacionário da cadeia × fração da aba 2 — {var}")
    _larguras(ws)
    # ------------------------------------------------------------------ 4. Base por ponto
    _aba_base(wb, L("aba4_base_por_ponto.csv"))
    # ------------------------------------------------------------------ 5. Módulos
    ws = wb.create_sheet("Módulos")
    ws["A1"] = "Módulos: entupimento (156), bombas e comportas, maré e canal (hora em UTC)"
    ws["A1"].font = F_TIT
    r = _nota(ws, 2, "tipo: MEDIDA (com fonte), HIPOTESE (escolha marcada), PENDENTE (falta dado; diz de onde viria), REGISTRO.")
    mods = L("aba5_modulos.csv")
    ini = r + 1
    r = _escreve_tabela(ws, mods, ini, titulo="Parâmetros dos módulos")
    for i, row in enumerate(mods.itertuples(index=False), start=ini + 2):
        if str(row.parametro).startswith("c_E"):
            _edit(ws.cell(i, 4), "editável: fração da capacidade com a galeria entupida (hipótese 0,6)")
            ws.cell(i, 4).value = float(row.valor)
    r = _escreve_tabela(ws, L("aba5_mare_acima_soleira.csv"), r + 1,
                        titulo="Maré: fração do tempo acima da soleira (tábua DHN no banco, cosseno a cada 10 min)")
    r = _escreve_tabela(ws, L("aba5_mare_fases.csv"), r + 1,
                        titulo="Maré: duração média das fases (alta >= soleira; baixa < min(soleira, 1,28 m NR))")
    _larguras(ws, 18, 18)
    ws.column_dimensions["C"].width = 40
    ws.column_dimensions["G"].width = 80
    # ------------------------------------------------------------------ 6. Varredura
    _aba_varredura(wb, L("aba6_varredura.csv"), L("aba4_base_por_ponto.csv"))
    # ------------------------------------------------------------------ 7. Validação
    ws = wb.create_sheet("Validação")
    ws["A1"] = "Validação — só conferência, nunca calibração"
    ws["A1"].font = F_TIT
    r = _nota(ws, 2, CITACAO)
    r = _nota(ws, r, "CKAN da Defesa Civil (só 'alagamento'), até 2 km, dia local; catálogo de Ibura como está no documento. "
                     "Métricas do dia local D: max60 (móvel, 10 min), max6h, total 24 h, horas moderadas/fortes em D−1, preamar.")
    r = _escreve_tabela(ws, L("aba7_ckan_dias_por_ano.csv"), r + 1, titulo="CKAN: dias distintos por ano e ponto (até 2 km)")
    r = _escreve_tabela(ws, L("aba7_ckan_dias_repetidos.csv"), r + 1, titulo="Dias que se repetem entre pontos")
    r = _escreve_tabela(ws, L("aba7_validacao.csv"), r + 1, titulo="Chuva medida nos dias com ocorrência ou evento do catálogo")
    todos = pd.read_csv(pasta / "aba7_todos_os_dias.csv.gz")
    r = _escreve_tabela(ws, todos, r + 1, titulo="Todos os dias do período (distribuição de comparação)")
    _larguras(ws)
    # ------------------------------------------------------------------ 8. Resultados Mercury
    ws = wb.create_sheet("Resultados Mercury")
    ws["A1"] = "Resultados do Mercury — molde para preencher depois"
    ws["A1"].font = F_TIT
    r = _nota(ws, 2, "Os nomes de lugar (#CAPACIDADE_LIVRE, #RUA_ALAGADA, #BOMBAS_OK, #GALERIA_ENTUPIDA) devem bater com o modelo.")
    me = L("aba8_resultados_mercury.csv")
    ini = r + 1
    _escreve_tabela(ws, me[["metrica", "expressao", "unidade", "valor", "observacao"]], ini)
    for i in range(len(me)):
        _edit(ws.cell(ini + 1 + i, 4))
    for c, w in zip("ABCDE", (38, 55, 12, 14, 60)):
        ws.column_dimensions[c].width = w

    fixa = datetime(2026, 1, 1)
    wb.properties.created = fixa
    wb.properties.modified = fixa
    wb.properties.creator = "scripts/planilha_modelagem.py"
    wb.save(destino)
    _zip_deterministico(destino)


def _aba_base(wb, base: pd.DataFrame):
    ws = wb.create_sheet("Base por ponto")
    ws["A1"] = "Base por ponto: taxas da fila M/M/1/K (K = 5) com fórmula viva"
    ws["A1"].font = F_TIT
    _nota(ws, 2, "Edite as células amarelas. v_ficha = (V_dep + Q_cap·3600·t_arm)/5; λ_k = C·(I_k/1000)·A/v_ficha; "
                 "μ = Q_cap·3600/v_ficha; ρ_k = λ_k/μ (v_ficha se cancela em ρ). I_k = média da classe na aba 2 (série principal).")
    _nota(ws, 3, CITACAO + " (I_k)")
    cab = ["ponto", "A (m²)", "V_dep (m³)", "Q_cap (m³/s)", "t_arm (h)", "C (adim.)", "I_FRACA (mm/h)",
           "I_MODERADA (mm/h)", "I_FORTE (mm/h)", "Q_cap equiv. (mm/h)", "v_ficha (m³)", "μ (fichas/h)",
           "λ_FRACA (fichas/h)", "λ_MODERADA (fichas/h)", "λ_FORTE (fichas/h)", "ρ_FRACA (adim.)", "ρ_MODERADA (adim.)",
           "ρ_FORTE (adim.)", "Q_min faixa (m³/s)", "Q_max faixa (m³/s)", "Q_min equiv. (mm/h)", "Q_max equiv. (mm/h)",
           "base da faixa", "regra de A", "regra de V_dep", "regra de Q_cap"]
    h = 5
    for j, c in enumerate(cab, start=1):
        cel = ws.cell(h, j, c)
        cel.font, cel.fill = F_CAB, P_CAB
        cel.alignment = Alignment(wrap_text=True, vertical="top")
    for i, r in enumerate(base.itertuples(index=False), start=h + 1):
        d = r._asdict()
        ws.cell(i, 1, d["ponto"]).font = F_NORMAL
        vdep = d["V_dep_m3"] if pd.notna(d["V_dep_m3"]) else 0.0
        for col, val, com in ((2, d["A_m2"], d["A_regra"]), (3, vdep, d["V_dep_regra"]), (4, d["Q_cap_m3s"], d["Q_cap_regra"]),
                              (5, d["t_arm_h"], "HIPOTESE do prompt: 0,5 h"),
                              (6, d["C"], "HIPOTESE do prompt: 0,85 (PARAMETROS-MODELO-FISICO.md usa 0,86, faixa 0,70–0,95)")):
            c = ws.cell(i, col, float(val))
            _edit(c, str(com))
        for col, cl in ((7, "FRACA"), (8, "MODERADA"), (9, "FORTE")):
            c = ws.cell(i, col, float(d[f"I_{cl}_mm_h"]))
            c.font = F_NORMAL
        f = {10: f"=D{i}*3600000/B{i}", 11: f"=(C{i}+D{i}*3600*E{i})/5", 12: f"=D{i}*3600/K{i}",
             13: f"=F{i}*(G{i}/1000)*B{i}/K{i}", 14: f"=F{i}*(H{i}/1000)*B{i}/K{i}", 15: f"=F{i}*(I{i}/1000)*B{i}/K{i}",
             16: f"=M{i}/L{i}", 17: f"=N{i}/L{i}", 18: f"=O{i}/L{i}", 21: f"=S{i}*3600000/B{i}", 22: f"=T{i}*3600000/B{i}"}
        for col, fx in f.items():
            c = ws.cell(i, col, fx)
            c.font, c.number_format = F_NORMAL, "0.0000"
        ws.cell(i, 19, float(d["Q_min_m3s"])).font = F_NORMAL
        ws.cell(i, 20, float(d["Q_max_m3s"])).font = F_NORMAL
        for col, k in ((23, "Q_base"), (24, "A_regra"), (25, "V_dep_regra"), (26, "Q_cap_regra")):
            ws.cell(i, col, str(d[k])).font = F_NOTA
    n = len(base)
    # IDF com fórmula viva
    r0 = h + n + 3
    ws.cell(r0, 1, "Chuva de projeto pela IDF (Silva e Araújo 2013, Eq. 16): I = 1380,2176·TR^0,19369/(t+22)^0,78201; "
                   "Q = C·I·A/3,6e6").font = F_CAB
    ws.cell(r0 + 1, 1, "TR (anos) →").font = F_CAB
    ws.cell(r0 + 2, 1, "t (min) →").font = F_CAB
    combos = [(tr, t) for tr in (2, 5, 10) for t in (10, 60)]
    for j, (tr, t) in enumerate(combos):
        ws.cell(r0 + 1, 2 + j, tr).font = F_NORMAL
        ws.cell(r0 + 2, 2 + j, t).font = F_NORMAL
        ws.cell(r0 + 3, 2 + j, f"I TR{tr} {t} min (mm/h)").font = F_CAB
        ws.cell(r0 + 3, 2 + j).fill = P_CAB
        cl = get_column_letter(2 + j)
        c = ws.cell(r0 + 4, 2 + j, f"=1380.2176*{cl}{r0 + 1}^0.19369/({cl}{r0 + 2}+22)^0.78201")
        c.font, c.number_format = F_NORMAL, "0.0"
    ws.cell(r0 + 4, 1, "todos os pontos").font = F_NORMAL
    r1 = r0 + 6
    ws.cell(r1, 1, "Vazão equivalente C·I·A (m³/s), com C e A da tabela de cima").font = F_CAB
    for j, (tr, t) in enumerate(combos):
        c = ws.cell(r1 + 1, 2 + j, f"Q TR{tr} {t} min (m³/s)")
        c.font, c.fill = F_CAB, P_CAB
    for k in range(n):
        i = h + 1 + k
        ws.cell(r1 + 2 + k, 1, f"=A{i}").font = F_LINK
        for j in range(len(combos)):
            cl = get_column_letter(2 + j)
            c = ws.cell(r1 + 2 + k, 2 + j, f"=$F${i}*{cl}${r0 + 4}*$B${i}/3600000")
            c.font, c.number_format = F_NORMAL, "0.0000"
    # terreno, transposto
    r2 = r1 + n + 4
    ws.cell(r2, 1, "Terreno: ficha do lugar (docs/terreno/ficha/ficha.csv) e o que está no ar (terrain_run 3); "
                   "outras áreas e a faixa do ESIG").font = F_CAB
    cols = [c for c in base.columns if c.startswith(("ficha_", "ar_", "A_alt", "esig_", "idf_"))] + \
           ["Q_min_assoreado_m3s", "Q_fonte", "C_ref_parametros"]
    ws.cell(r2 + 1, 1, "descritor").font = F_CAB
    for k, p in enumerate(base.ponto):
        c = ws.cell(r2 + 1, 2 + k, p)
        c.font, c.fill = F_CAB, P_CAB
    for m, col in enumerate(cols, start=r2 + 2):
        ws.cell(m, 1, col).font = F_NORMAL
        for k, v in enumerate(base[col]):
            if isinstance(v, float) and pd.isna(v):
                v = None
            elif hasattr(v, "item"):
                v = v.item()
            ws.cell(m, 2 + k, v).font = F_NORMAL
    _larguras(ws, 14, 30)
    ws.freeze_panes = "B6"


def _aba_varredura(wb, varr: pd.DataFrame, base: pd.DataFrame):
    ws = wb.create_sheet("Varredura")
    ws["A1"] = "Varredura de Q_cap: ρ por classe e P(galeria cheia) da M/M/1/K com K = 5"
    ws["A1"].font = F_TIT
    _nota(ws, 2, "Q da grade = piso + (teto − piso)·k/5, k = 0..5 (piso e teto da faixa na Base por ponto). ρ = C·I·A/(3,6e6·Q). "
                 "P = ρ^5(1−ρ)/(1−ρ^6); com ρ = 1, P = 1/6. Serve para conferir o Mercury.")
    _nota(ws, 3, CITACAO + " (I)")
    cab = ["ponto", "posição", "k", "Q_cap (m³/s)", "Q_cap equiv. (mm/h)", "classe", "I (mm/h)", "C (adim.)", "A (m²)",
           "ρ (adim.)", "P(cheia) K=5 (adim.)"]
    h = 5
    for j, c in enumerate(cab, start=1):
        cel = ws.cell(h, j, c)
        cel.font, cel.fill = F_CAB, P_CAB
    linha_base = {p: 6 + k for k, p in enumerate(base.ponto)}
    col_i = {"FRACA": "G", "MODERADA": "H", "FORTE": "I"}
    i = h + 1
    for r in varr.itertuples(index=False):
        b = linha_base[r.ponto]
        k = 0 if r.posicao == "piso" else (5 if r.posicao == "teto" else int(r.posicao.split("_")[1]))
        ws.cell(i, 1, r.ponto).font = F_NORMAL
        ws.cell(i, 2, r.posicao).font = F_NORMAL
        ws.cell(i, 3, k).font = F_NORMAL
        cells = {4: f"={ABA_BASE}!$S${b}+({ABA_BASE}!$T${b}-{ABA_BASE}!$S${b})*C{i}/5",
                 5: f"=D{i}*3600000/I{i}",
                 7: (f"={ABA_BASE}!${col_i[r.classe]}${b}" if r.classe in col_i else 0),
                 8: f"={ABA_BASE}!$F${b}", 9: f"={ABA_BASE}!$B${b}",
                 10: f"=H{i}*G{i}*I{i}/(3600000*D{i})",
                 11: f"=IF(ABS(J{i}-1)<1E-9,1/6,J{i}^5*(1-J{i})/(1-J{i}^6))"}
        ws.cell(i, 6, r.classe).font = F_NORMAL
        for col, fx in cells.items():
            c = ws.cell(i, col, fx)
            c.font = F_LINK if isinstance(fx, str) and "!" in fx and col in (7, 8, 9) else F_NORMAL
            c.number_format = "0.0000"
        i += 1
    _larguras(ws, 14, 26)
    ws.freeze_panes = "A6"


def _zip_deterministico(p: Path):
    """Reescreve o zip com data fixa e ordem fixa (o openpyxl grava a hora atual em cada membro)."""
    with zipfile.ZipFile(p) as z:
        membros = [(i.filename, z.read(i.filename)) for i in z.infolist()]
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        for nome, dado in membros:
            if nome == "docProps/core.xml":    # o openpyxl grava a hora do save em dcterms:modified
                dado = re.sub(rb"(<dcterms:modified[^>]*>)[^<]*(<)", rb"\g<1>2026-01-01T00:00:00Z\g<2>", dado)
            info = zipfile.ZipInfo(nome, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            z.writestr(info, dado)
