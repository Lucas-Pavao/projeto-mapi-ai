# Raio da chuva do ponto no treino do rain: 5, 3 e 2 km e a mais próxima (onda 19)

- Pré-registro: `projeto-mapi-api/docs/estudos/raio-rain/PRE-REGISTRO-RAIO-RAIN.md`, commit `0f1ba75`, gravado antes de montar os datasets.
- Rodado em 2026-12-05:
  - `MAPI_RAIN_VERSION=rain_r3|rain_r2 python -m mapi_ai.rain.dataset` e `... .train` (cerca de 1,5 min cada);
  - `python -m mapi_ai.rain.raio` (`raio.json`).
- **Régua comum:** a chuva da estação válida mais próxima, a que o alerta usa desde 30/11 (ADR 0037), nas mesmas 328.964
  linhas de teste (458 dias, a partir de 2025). Só 69 linhas têm chuva forte em 1 h (≥ 25,15 mm).
- Nada vai ao ar.

## Resultado no teste (`gb_rede_om`, o modelo escolhido em 3 h e 6 h)

| Variante | Pinball médio (1, 3, 6 h), mm | Diferença para R5 [IC95] | PR-AUC chuva forte 1 h | Diferença para R5 [IC95] | Aviso no limiar da validação: POD · FAR · CSI |
|---|---|---|---|---|---|
| R5 (`rain_v1`, máximo a 5 km) | 0,328 | — | 0,048 | — | 0,17 · 0,90 · 0,069 |
| R3 (máximo a 3 km) | 0,331 | +0,002 [−0,006; +0,010] | 0,041 | −0,007 [−0,041; +0,014] | 0,13 · 0,91 · 0,058 |
| R2 (máximo a 2 km) | 0,365 | **+0,037** [+0,027; +0,046] | 0,019 | **−0,030** [−0,074; −0,002] | 0,12 · 0,93 · 0,047 |
| **R0 (`rain_v3`, a mais próxima)** | **0,236** | **−0,092** [−0,102; −0,084] | **0,099** | +0,051 [−0,015; +0,100] | 0,23 · 0,90 · 0,076 |

- Com o `gb_rede` o quadro se repete: R0 −0,081 [−0,090; −0,073]; R3 +0,016 [+0,008; +0,023], pior; R2 +0,040, pior.
- POD, FAR e CSI são por linha de 10 min, não por evento.
- Fonte: `raio.json`, `modelos`.

## Decisão pela regra escrita antes

**Vencedora: R0, sem custo.** O pinball melhora com o IC todo abaixo de 0, e a PR-AUC não piora (o IC dela cruza 0).

## Leitura

1. **Diminuir o raio aos poucos não ajuda:** 3 km empata com 5 km, e 2 km piora nas duas medidas. O ganho só aparece quando
   o alvo de treino é a **mesma** série que se quer prever: a estação mais próxima.
2. **Por que o raio intermediário não ajuda:** o modelo é um só para os 5 pontos. Com "o maior entre 2 ou 3 estações", ele
   aprende um nível que fica alto demais nos pontos com uma estação só.
   - No CIn, R3 cai na regra de falta (estação a 3,49 km), e o pinball vai de 0,330 (R5) para 0,550.
   - Na R0, o mesmo ponto fica em 0,198 (`raio.json`, `por_ponto`).
3. **Por ponto, R0 tem o menor pinball nos 5.** Na PR-AUC de chuva forte, R0 é a maior em Ibura (0,265 contra 0,201) e no CIn
   (0,275 contra 0,146). Derby, Jaboatão e Mascarenhas têm de 3 a 21 linhas de chuva forte, poucas para ler.
4. **Isto não contradiz o relatório do `rain_v3`** (4 de 13 eventos avisados, antecedência mediana de 0 min). Lá, cada
   modelo era medido contra o próprio alvo, com a máquina de estados do aviso. Aqui a régua é a mesma para todos, e a conta é
   por linha. Os eventos de chuva forte no teste continuam poucos (69 linhas): a diferença de aviso fica dentro do acaso.

## O que muda na onda 19

- A versão "previsão" do gatilho (etapa 2) deve usar o **`rain_v3`**, que prevê a mesma série que o gatilho mede. Isso resolve
  em parte o item 5 do desenho, que apontava o `rain_v1` mirando o máximo.
- Trocar o `rain_v1` servido pelo `rain_v3` no alerta é decisão do Lucas, com ADR. O `rain_v3` já roda em sombra desde 30/11.
- As variantes R3 e R2 ficam só como registro: `models/rain_r3`, `models/rain_r2`, sem uso.
