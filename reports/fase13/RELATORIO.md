# Fase 13 — reconstrução de 5 anos e critério de adoção

- Rodado em 29/11/2026 (21h36 UTC) com `python -m mapi_ai.flood.criterio_fase13`, pelas regras e pelo critério fixados antes
  em `projeto-mapi-api/docs/estudos/fisica-canais/PRE-REGISTRO-FISICA-CANAIS.md` (emendas 1 a 3 feitas antes de rodar). Números:
  `reports/fase13/resultado.json`.
- Máquina: a de `reconstrucao.py` (estado = 24 h medidas antes de t; ALERTA com Q_max no q50; ATENÇÃO com Q_min no q95; pico
  do rain_v1p), vetorizada, com canal, captação, carga e mistura da 156. Conferência: com as regras de hoje, Mascarenhas dá
  as mesmas 864,5 h em ALERTA e 10.478,5 h em ATENÇÃO da Fase 4 (`reports/reconstrucao/reconstrucao.json`).
- Chuva FORTE: soma móvel de 60 min ≥ 25,15 mm na série de 10 min do ponto (`data/bucket10/serie10min_*.csv.gz`), dias em
  Recife, por ano de série válida.

## Dias com ALERTA por ano (e com ALERTA ou ATENÇÃO)

| Ponto | FORTE/ano | Hoje | A | B | C | D | Regras do ponto juntas | Critério |
|---|---|---|---|---|---|---|---|---|
| Ibura | 12,73 | 0 (0) | 0 (193,9) | 21,5 (116,0) | 0 (0) | 51,3 (252,2) | ABCD 76,0; ABC 112,6; AC 0 (193,9) | A e C passam; B e D ficam em INFO |
| CIn | 16,92 | 0 (0,8) | 0 (0,8) | — | 0 (43,4) | — | AC 0 (43,7) | A e C passam |
| Derby | 17,08 | 0 (0)\* | 0 (0) | 0 (0) | 0 (0) | 3,4 (8,3) | ABCD 3,4 (8,3) | **A, B, C e D passam** |
| Jaboatão | 11,84 | 0 (0) | — | — | 0 (0,2) | — | C 0 (0,2) | C passa |
| Mascarenhas | 11,25 | **77,6 (305,1)** | — | 21,7 (217,7) | 89,1 (305,1) | — | BC 40,3; B 21,7 | nenhuma passa; fica a regra de hoje |

\* Derby está em `TERRENO_EM_REVISAO` hoje. A coluna "hoje" é o balde do ponto sem o canal, só para referência.

"—": regra que não se aplica ao ponto (sem saída cadastrada, sem dado de limpeza nem cadastro, sem canal a 50 m).

## Leitura

- **Derby:** é a primeira vez que o ponto tem um modelo que representa o canal (Fase 3: "o alagamento ali depende do canal").
  Com o canal ao lado, dá 3,4 dias de ALERTA por ano, abaixo dos 17,1 dias de chuva forte. Sai da revisão.
- **Ibura:** o canal (D) sozinho dá 51 dias de ALERTA por ano, e a carga (B) dá 21,5. Os dois passam dos 12,7 dias de chuva
  forte. Com capacidade 2,55 m³/s para 1,19 km² e a bomba contada como zero, o canal de 1 m enche com qualquer chuva de maré
  alta. Isso pede o dado da bomba (pendência 29), não outro número. A área por qualquer via (A) não muda o ALERTA, mas leva a
  ATENÇÃO a 194 dias por ano (13% do tempo).
- **Mascarenhas:** com as regras de hoje, o ponto já passa do critério: 77,6 dias de ALERTA por ano contra 11,3 de chuva
  forte. A carga (B) reduz para 21,7 dias. O procedimento pré-registrado não previa o caso em que a regra atual já falha, e
  pela letra nada muda.
- **CIn e Jaboatão:** a ponta mínima assoreada (C) leva a ATENÇÃO do CIn a 43 dias por ano (0,8% do tempo), com ALERTA zero.

## O que vai para o ar (modo sombra) e o que fica para o Lucas decidir

- Pela letra do critério: Derby A+B+C+D (sai da revisão); CIn A+C; Jaboatão C; Ibura C; Mascarenhas como hoje.
- **Exceção, regra minha:** em Ibura, a regra A fica em INFO, mesmo passando no critério. O critério só olha o ALERTA, e a
  ATENÇÃO iria a 194 dias por ano. Isso bate na antimeta escrita antes de rodar ("alerta que dispara em toda chuva",
  desenho, seção 3). Decisão do Lucas.
- **Recomendação ao Lucas:** em Mascarenhas, trocar a regra linear pela carga (B) reduz o ALERTA de 77,6 para 21,7 dias por
  ano. É um desvio do procedimento: o pré-registro não cobria o caso. Não aplicado.

## Segunda rodada (29/11, emenda 4 do pré-registro)

- Rodada em 29/11/2026 (≈ 01h30 UTC de 30/11), depois do pedido do Lucas ("pode aplicar tudo e buscar as informações
  necessárias") e da emenda 4, escrita antes de rodar. O que mudou:
  - bombas com fonte (`projeto-mapi-api/docs/extratos/bombas-comportas.md`): Ibura 3,0 m³/s (2,0 com uma parada); Derby 6,0
    m³/s (5,0);
  - bacia lateral do Derby com a margem dobrada: 13,02 km², sem tocar a borda (era 8,61 km², tocando);
  - Ibura A e Mascarenhas B fixos por decisão do Lucas; Ibura C fixo porque já tinha passado.
- `data/canais/canal_ponto.json` SHA-256 `c23e3135…`; a bacia de Ibura e a primeira tentativa do Derby saíram idênticas às
  da primeira rodada. CIn e Jaboatão repetem os números da primeira rodada.

| Ponto | FORTE/ano | Rodada que muda | 1ª rodada | 2ª rodada | No nível agora |
|---|---|---|---|---|---|
| Ibura | 12,73 | D sozinha | 51,3 (252,2) | **23,4 (154,1)** | A (decisão) e C; B e D em INFO |
| Ibura | | ABCD | 76,0 (375,5) | 39,0 (362,7) | |
| Ibura | | AC (o que vai ao ar) | 0 (193,9) | 0 (193,9) | |
| Derby | 17,08 | ABCD | 3,4 (8,3) | **9,7 (21,5)** | A, B, C e D (passa) |
| Mascarenhas | 11,25 | B (o que vai ao ar) | 21,7 (217,7) | 21,7 (217,7) | B (decisão; não passa no critério) |

Formato: dias com ALERTA por ano (dias com ALERTA ou ATENÇÃO por ano).

- **Ibura:** com a bomba, o canal transborda em metade dos dias de antes, mas ainda em quase o dobro dos dias de chuva forte.
  Pelo procedimento, D sai primeiro (23,4 contra 21,5 de B), depois B. Uma chuva de 25 mm/h na bacia de 1,19 km² manda ~7
  m³/s ao canal, contra 2,55 m³/s de saída e 3 m³/s de bomba. O que falta é a cota em que a bomba liga e se a comporta existe
  (pendência 29).
- **Derby:** a bacia maior aumenta os dias com ALERTA, e a bomba não compensa. Mesmo assim, fica abaixo dos dias de chuva
  forte.
- **Mascarenhas:** a carga (B) vai ao ar por decisão do Lucas. Ela reduz o ALERTA de 77,6 para 21,7 dias por ano, ainda acima
  dos 11,3 de chuva forte.

### Conferência nos dias do catálogo (segunda rodada; não muda nada)

`reports/fase13/conferencia.json`, com as regras que vão ao ar:

| Ponto | Dias com relato: hoje → agora | Dias sem relato: hoje → agora |
|---|---|---|
| Ibura | sem alerta 12 → ATENÇÃO 12 | sem alerta 71 → ATENÇÃO 70 |
| Mascarenhas | ALERTA 10, ATENÇÃO 2 → ALERTA 6, ATENÇÃO 6 | ALERTA 54, ATENÇÃO 22 → ALERTA 23, ATENÇÃO 52 |
| Derby | sem alerta 10 → ALERTA 4, ATENÇÃO 3 | sem alerta 74 → ALERTA 6, ATENÇÃO 17 |
| CIn | sem alerta 6 → ATENÇÃO 4 | sem alerta 67 → ATENÇÃO 34 |

Um dia sem dado por ponto fica de fora. Em Ibura, a ATENÇÃO liga em quase todo dia de chuva do catálogo, com ou sem relato:
não separa. Em Mascarenhas, o ALERTA passa a separar mais: 6 de 12 dias com relato contra 23 de 76 sem relato, antes 10 de 12
contra 54 de 76.
