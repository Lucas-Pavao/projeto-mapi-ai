# Planilha da modelagem da galeria (SPN no Mercury)

Gerado por `scripts/planilha_modelagem.py` (contas em `mapi_ai/planilha_modelagem.py`, testes em
`tests/test_planilha_modelagem.py`). Método escrito antes de rodar: `projeto-mapi-api/docs/estudos/planilha-modelagem/METODO.md`.

- Data da extração: 2026-12-16. Commits: api `2790175`, ia `c5d9e93`, front `f8ec382`.
- **Hora em UTC** em todos os arquivos; dia local (America/Recife) só nas colunas `dia_local`.
- Chuva: 2021-09-01 00:00:00+00:00 a 2026-12-01 00:00:00+00:00 (horas com fim nesse intervalo).
- DADOS DA REDE OBSERVACIONAL DO CEMADEN/MCTIC.
- Banco: `mapi_db`, só `SELECT` numa transação `READ ONLY` (`docker exec mapi-db psql`). Nenhuma credencial é lida.

## Como rodar

```
cd projeto-mapi-ai
.venv/bin/python -m pip install openpyxl          # só para o .xlsx
.venv/bin/python scripts/planilha_modelagem.py --data-extracao AAAA-MM-DD
.venv/bin/python -m pytest -q tests/test_planilha_modelagem.py
```

Precisa da pilha no ar e de `data/qc_pluviometros/entrada_leituras.csv.gz` (fora do git; SHA-256 conferido pelo
script). Duas execuções seguidas com o mesmo banco e a mesma data dão os mesmos SHA-256, inclusive o do `.xlsx`.
O `.xlsx` sai sem valores em cache: Excel, LibreOffice ou Google Planilhas calculam as fórmulas ao abrir.

## Arquivos por aba

| Aba | Arquivo(s) | O que tem |
|---|---|---|
| 1. Como usar | `aba1_como_usar.csv` | fontes, data, commits, SHA-256, regras em uma linha |
| 2. Chuva por hora | `aba2_chuva_por_hora.csv`, `aba2_cobertura_por_ano.csv`, `aba2_qc_por_mes.csv`, `aba2_estacao_da_hora.csv`, `aba2_serie_horaria.csv.gz` | classes por ponto (principal, sem QC, máximo), cobertura, QC, estação, série |
| 3. Transições | `aba3_transicoes.csv`, `aba3_estacionaria.csv` | N_ij, T_i, q_ij, atraso; estacionário × fração medida |
| 4. Base por ponto | `aba4_base_por_ponto.csv` | ficha, terreno no ar, áreas, V_dep, faixa de Q_cap, IDF, C, t_arm, λ, μ, ρ |
| 5. Módulos | `aba5_modulos.csv`, `aba5_mare_acima_soleira.csv`, `aba5_mare_fases.csv` | 156, bombas e comportas, canal do Ibura, maré |
| 6. Varredura | `aba6_varredura.csv` | ρ e P(cheia) em 6 valores de Q_cap por ponto |
| 7. Validação | `aba7_validacao.csv`, `aba7_ckan_dias_por_ano.csv`, `aba7_ckan_dias_repetidos.csv`, `aba7_todos_os_dias.csv.gz` | só conferência |
| 8. Resultados Mercury | `aba8_resultados_mercury.csv` | molde vazio |
| todas | `planilha_modelagem.xlsx` | as 8 abas; fórmulas vivas na Base por ponto e na Varredura |

## Regras (resumo do METODO.md)

- Chuva do ponto: estação válida mais próxima a cada 10 min (ADR 0037), de `canonical_rain_block_v` a até 5 km; bloco
  espalhado por igual nos passos que cobre; bloco sem tamanho ou maior que 60 min sai; hora só com os 6 passos.
- QC (ADR 0041): entram `OK` e `INFO`. Sensibilidades: (a) sem QC; (b) máximo entre as estações (ADR 0022).
- Classes: SECA = 0; FRACA (0; 5); MODERADA [5; 25,15); FORTE ≥ 25,15 mm/h.
- Transições entre horas válidas seguidas; q_ij = N_ij / T_i; atraso = T_i / N_ij; N < 5 = instável.
- Taxas: v_ficha = (V_dep + Q·3600·t_arm)/5; λ = C·I·A/v_ficha; μ = Q·3600/v_ficha; ρ = λ/μ; P(cheia) =
  ρ⁵(1 − ρ)/(1 − ρ⁶).
- Hipóteses marcadas: C = 0,85; t_arm = 0,5 h; c_E = 0,6; nível médio 1,28 m NR para as fases da maré.
- Rótulos (CKAN e catálogo) só na aba 7.

## Pendências

- MTTF e MTTR das bombas: `[pendente: pedido 12]`.
- V_dep do Derby: `[pendente]` (rua + 0,15 m acima do topo da curva do terreno; o `.xlsx` usa 0, e ρ não depende dele).
- λ_re no CIn: sem limpeza casada na 156. Jaboatão: fora da 156 e do CKAN do Recife.
- Fração impermeável (MapBiomas): não existe no projeto; C fica como hipótese.

## Entradas (SHA-256)

| Entrada | SHA-256 |
|---|---|
| `api:docs/estudos/ibura-v0/CATALOGO-EVENTOS-IBURA.md` | `8df1e9a5633d40f4…` |
| `api:docs/extratos/bombas-comportas.csv` | `45cd205deca4ac2f…` |
| `api:docs/extratos/emlurb-156/entupimento/parametros.json` | `682b2e43c4683c1d…` |
| `api:docs/terreno/canais/canais_trechos.csv` | `e0773eb67f51b12e…` |
| `api:docs/terreno/canais/canal_ponto.json` | `c23e31350998dcda…` |
| `api:docs/terreno/captacao/captacao.json` | `b69fba56632fd637…` |
| `api:docs/terreno/ficha/ficha.csv` | `32b88aa00a09c783…` |
| `api:scripts/capacidade-galeria/capacidade_por_ponto.csv` | `f61f760a64d0b9d7…` |
| `ia:data/capacidade/capacidade_efetiva.json` | `ec66dc7e5922e26b…` |
| `ia:data/capacidade/captacao_montante.json` | `577bf070395b593a…` |
| `qc_entrada_leituras.csv.gz` | `5bc9770c22675f35…` |
| `qc_flags.csv.gz` | `52097b5321daeb08…` |

## Saídas (SHA-256)

| Arquivo | SHA-256 |
|---|---|
| `aba1_como_usar.csv` | `026ad8b2696ae6ba749c27bf02976c4eeeb4b0c5eda572e59d378f92bb19746b` |
| `aba2_chuva_por_hora.csv` | `cf9ddde5bb3e6762d486699e4ddf4965fbcc6f2f7ab72eabc1347cc56062a96c` |
| `aba2_cobertura_por_ano.csv` | `b8518a5ded381df48b2c013dce0a2180888ffc212c9463ab3855a828f8029c71` |
| `aba2_estacao_da_hora.csv` | `492cebc784f2821b1762dc17e1d27f8bf7c6520ed299e926c0cab1b612b460e9` |
| `aba2_qc_por_mes.csv` | `399da8708219c57f3b0164e5d0722459c1a9b6451f89155bfcff87c689bc6791` |
| `aba2_serie_horaria.csv.gz` | `9a473bb65cf7f86a91dd911f90445c0c293b649c370d2d2c74c9fb72a05a924d` |
| `aba3_estacionaria.csv` | `d40789c984a7ac57a3e28f6fcab86e03560f92d6a619bca11e550d33af748dcb` |
| `aba3_transicoes.csv` | `93cd52c14e29eb54b00d51598aba4d5d217c005bcd1cfb5b539acd6f3401299b` |
| `aba4_base_por_ponto.csv` | `9d61f6d7e5a8f442fb5f6aebce4c442af9e470af0275887fe9cedeb923255db4` |
| `aba5_mare_acima_soleira.csv` | `04d044bbde621806cc98879388bb2b1b2fd8d6f6cf4ca77f72e7d9ca7614a56d` |
| `aba5_mare_fases.csv` | `e95a7512e25273fbf28c375fcadd764db98e7f8a4a1fdbedb34f5d10b31b7957` |
| `aba5_modulos.csv` | `ff62ead15750663c7516bdfbd438c0c8f07869b05ededa4ffa55ef02a505e8cc` |
| `aba6_varredura.csv` | `d9bb404de633c0cae34afb2522f8237572cb42d5d186ddf3a585436354ad89fa` |
| `aba7_ckan_dias_por_ano.csv` | `7728d79d68ba78bef3470f0a3e8c211fb6e2fb9d4ed37ebd4e1188ea6e15d88f` |
| `aba7_ckan_dias_repetidos.csv` | `f5d4a790bd864c0e42094e01ed3235d741665a67cbcb86ae0664528476a31e10` |
| `aba7_todos_os_dias.csv.gz` | `31dfe092e3abf4a10b27f48c51a107baee6eda3852df2ff897cc636ea609cfe4` |
| `aba7_validacao.csv` | `2d7dcddb587c1fc9e09ef3d9b7bba8f60723c84faaaa187ed34de46abe41197e` |
| `aba8_resultados_mercury.csv` | `cbf20d2a502ea153df76c694cc2602d05e771444c06fc26a0b9a59250454922a` |
| `planilha_modelagem.xlsx` | `91a5db710e5c8a39669557ad1e016010944c0120518f21e5da366e1350560b36` |
