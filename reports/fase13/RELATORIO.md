# Fase 13 — reconstrução de 5 anos e critério de adoção

- Rodado em 29/11/2026 (21h36 UTC) com `python -m mapi_ai.flood.criterio_fase13`, pelas regras e pelo critério fixados antes
  em `projeto-mapi-api/docs/PRE-REGISTRO-FISICA-CANAIS.md` (emendas 1 a 3 feitas antes de rodar). Números:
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
