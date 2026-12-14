# Onda 21 — chuva acumulada em Ibura (fases 0 e 1)

Pedido: prompt do Lucas de 14/12/2026 (onda 21). Registro: `projeto-mapi-api/.claude/mapi/PROGRESSO.md`, onda 21.
Resultado escrito: `projeto-mapi-api/docs/estudos/chuva-acumulada/RESULTADO-FASES-0-1.md`.

Uso, da raiz do projeto-mapi-ai: `python analysis/chuva-acumulada/rodar_tudo.py` (cerca de 15 s). A saída vai para
`saida/`, com o sha256 de cada arquivo em `saida/SHA256SUMS.txt`. Rodar de novo com as mesmas entradas dá os mesmos
hashes (gzip com `mtime` 0).

Entradas (versionadas neste repositório):

- `data/rain/ped_10min.csv.gz`: PED do Cemaden, 10 min, até 16/11/2026 17:00 UTC
  (sha256 `a73d56aa…`);
- `data/qc_pluviometros/flags.csv.gz`: QC da onda 20, fase 4 (ADRs 0041 a 0047 da api; sha256 `52097b53…`);
- `data/rain/ped_stations.csv` e `data/in1165/flood_points.csv`.

| Script | Item | Saída |
|---|---|---|
| `serie_hora.py` | 1. Série horária de Ibura pela MAIS_PROXIMA, com QC (funções do `mapi_ai.rain_v2.rotulos`) | `serie_hora.csv.gz`, `serie_movel60.csv.gz`, `serie_hora.json` |
| `classes.py` | 2. Classe por hora, episódios, transições | `classes.csv`, `transicoes.csv` |
| `eventos.py` | 3. Eventos (intervalo seco de 3, 6 ou 12 h, sem mínimo) | `eventos_gap<g>.csv` |
| `acumulado.py` | 4. Acumulado X → 80 mm; chuva das 4 h seguintes por faixa | `acumulado_gap<g>.csv`, `proximas4h_gap<g>.csv` |
| `regras.py` | 5. Dias por ano em que cada regra liga; dias de alagamento pegos (circular) | `regras_gap<g>.csv` |
| `dias_alagamento.py` | 6. A chuva dos 5 dias de alagamento (circular) | `dias_alagamento.csv` |
| `conferencia.py` | Números obtidos contra os de referência do Lucas | `conferencia_fase0.csv` |
| `sensibilidade.py` | Fase 1: 3, 6 e 12 h lado a lado; teste do ADR 0017 | `sensibilidade_intervalo_seco.csv`, `teste_adr0017.json` |
| `curva_x.py` | Fase 4 (insumo da emenda 2027): dias por ano × X da R-ACUM, controles negativos (dias de 15 a 40 mm) e hora em que os 5 dias de alagamento passam X (circular) | `curva_x.csv`, `controles_negativos.csv`, `janela_x_dias_alagamento.csv` |

Convenções que reproduzem os números de referência (cada uma conferida contra a alternativa):

- Hora rotulada pelo fim, UTC. Dia local (America/Recife) = dia local do fim da hora.
- Por ano = contagem ÷ anos válidos (horas válidas ÷ 8 766).
- Chuva das 4 h seguintes:
  - a referência soma as horas válidas de t+1 a t+4;
  - **o número a citar é a versão estrita**, com as 4 horas válidas: colunas `*_estrito`;
  - é a versão da rota `/api/analise/eventos-chuva/tabela`.
- Chuva dos 5 dias de alagamento:
  - **a citar: 24 h** (horas com fim em (D−1 15:00, D 15:00] UTC);
  - os números de referência do pedido saíram de **25 h** (as duas pontas incluídas), nas colunas `*_25h` de
    `dias_alagamento.csv`: 151,6; 214,8; 128,6; 80,3 e 94,8 mm, todos iguais à referência;
  - a diferença só pesa em 06/02/2025: 120,2 mm em 24 h contra 128,6 em 25 h.
- R60 em janela móvel: 4,41 dias/ano, pega 2 de 5 (`regras_gap3.csv`). A rota da api dá 4,40 sobre o banco
  (`projeto-mapi-api/docs/estudos/chuva-acumulada/CONCILIACAO-TABELA.md`, seção 2).
- Os 5 dias de alagamento e o limiar de 80 mm são conferência circular: não escolhem limiar nem intervalo seco.
