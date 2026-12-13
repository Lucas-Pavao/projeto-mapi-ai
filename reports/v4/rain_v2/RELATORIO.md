# rain_v2 — satélite sobre o mar (onda 16, Fase 6.2): resultado

- Rodado uma vez, em 29/11/2026 (21h23 UTC), com `python -m mapi_ai.rain.v2_satelite tudo`, pelas regras fixadas antes em
  `projeto-mapi-api/docs/estudos/satelite-rain-v2/PRE-REGISTRO-RAIN-V2-SATELITE.md`. O teste foi lido uma vez, no fim.
- Satélite: `data/satelite/rrqpe_caixas.csv.gz` (SHA-256 `1e7840a5f3fe…`), 269.452 varreduras de 31/08/2021 23h a
  31/10/2026 23h50 UTC. Houve 0 falha de leitura na retomada de 29/11. Há 2 varreduras repetidas em 18/02/2025: reprocessamentos
  da NOAA, com hora de criação diferente e valor igual.
- Dataset: o do rain_v1, idêntico ao de 16/11 (mesmas 1.357.745 linhas, colunas e valores; conferido em 29/11).
- Reprodução do rain_v1 dentro da rodada: as mesmas 248.662 linhas de treino e as mesmas iterações de parada do `gb_rede` e do
  `gb_rede_om` que `models/v4/rain/train_info.json`.

## Critério A — o satélite ajuda a prever a quantidade? (validação)

| Prazo | Melhor modelo | Escolhido pela regra | Com satélite contra sem satélite (pinball na validação) |
|---|---|---|---|
| 1 h | `gb_rede_sat` | **`gb_rede_sat`** | 0,1504 contra 0,1524 do `gb_rede`: diferença 0,0020 (IC 95% 0,0011 a 0,0031), 1,3% menor |
| 3 h | `gb_rede_om_sat` | `gb_rede_om` | 0,4005 contra 0,4035: diferença 0,0030 (IC −0,0022 a 0,0091), empate, fica o mais simples |
| 6 h | `gb_rede_om_sat` | `gb_rede_om` | 0,7504 contra 0,7551: diferença 0,0047 (IC −0,0050 a 0,0164), empate, fica o mais simples |

**A passa em 1 h**, e o ganho é pequeno: 1,3% no erro de quantil. Fonte: `selection.json` e `criterios.json`.

## Critério B — o satélite faz o aviso de chuva FORTE sair antes de chover? (teste, 28 eventos)

| Prazo | Avisados antes de começar a chover no ponto (com satélite / sem) | Falsos por evento (com / sem) | Passa? |
|---|---|---|---|
| 1 h | 0 de 28 (IC 0 a 12%) / 0 | 2,64 / 3,04 | não |
| 3 h | 0 de 28 (IC 0 a 12%) / 0 | 2,68 / 4,21 | não |
| 6 h | 2 de 28 (IC 1 a 24%) / 3 | 7,04 / 11,43 | não |

**B não passa**: o mínimo pré-registrado era 3 eventos avisados antes da chuva em algum prazo. O satélite reduz os falsos
avisos (de 3,04 para 2,64 por evento em 1 h), mas não antecipa o aviso. Fonte: `criterios.json`.

## Explicação e conferências (não escolhem nada)

- Fração do |SHAP| médio do quantil de 80% que vem do satélite (`gb_rede_om_sat`, validação, 20 mil linhas, semente 42): 6,7%
  em 1 h, 8,7% em 3 h e 9,1% em 6 h. No regime "ainda não chove": 5,5%, 7,8% e 8,7% (`shap_satelite.json`).
- Caixa C1 sem dado por ano: de 0,13% a 0,19%. A troca do GOES-16 para o GOES-19 (07/04/2025) não muda a fração ausente
  (`conferencia_satelite.json`).

## Consequência (já decidida no pré-registro)

- O rain_v2 não vai para o ar, porque o RRQPE legado foi aposentado pela NOAA em 02/11/2026.
- Como A passou em 1 h, o resultado entra na dissertação e abre pendência: cadastro no PDA da NOAA, quebra de série
  (o algoritmo do produto novo é outro) e novo treino com o produto novo. Sem isso, o ganho de 1,3% em 1 h não é aproveitável.
- Como B não passou, a chuva vista sobre o mar não resolve o aviso antecipado. Isso continua uma limitação declarada.
