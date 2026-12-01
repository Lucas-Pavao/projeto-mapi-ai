# rain_v3 — previsão de chuva com a chuva do ponto pela estação mais próxima (bloco B do dado genérico)

- **Decisão do Lucas (30/11/2026):** modelo novo com o alvo e as entradas da chuva do próprio ponto (`p_10`, `p_30`, `p_60`,
  `p_180` e a tendência) pela **estação válida mais próxima**, como no ADR 0037 da api. O `rain_v1` no ar não muda.
- **O que se manteve igual ao `rain_v1`** (`reports/v4/rain/RELATORIO.md`):
  - desenho, entradas de contexto (setores, anéis, rede, hora, mês e Open-Meteo), modelos candidatos;
  - split com folga de 6 h, semente 42 e critério de seleção;
  - limiar de aviso pelo maior CSI na validação; regras de liga e desliga escolhidas na validação da simulação do dado como
    chega, pelo mesmo critério de `reports/rain_v1b/regras_alerta.json`, antes de olhar o teste.
- **Nome:** `rain_v3`. O `rain_v2`, da Fase 6 (satélite), já existe.
- **Rodagem:** `MAPI_RAIN_VERSION=rain_v3 python -m mapi_ai.rain.<etapa>`, nas etapas `dataset`, `train`, `evaluate`,
  `explain`, `metadata`, `perfil`, `simulate_v1b`, `alert_rules` e `oof`. Levou cerca de 12 min em 30/11.
- **Disco:** 130 MB, contra o limite de 3 GB combinado antes.

## Correção no caminho

- O `alert_rules` escolhia as regras com o `gb_rede` fixo no código. No `rain_v1` esse é mesmo o modelo servido em 1 h; no
  `rain_v3`, a seleção ficou com o `gb_rede_om`. Agora as regras usam o modelo do metadata
  (teste `test_regras_de_alerta_usam_o_modelo_servido_em_1h`).
- Ao rodar de novo, o `rain_v1` saiu idêntico; só ganhou o campo novo `avisados_antes_de_chover`.

## Lado a lado (teste, a partir de 2025)

O erro de quantil (pinball) não se compara direto entre os dois, porque os alvos são outros: a chuva da estação mais próxima é
menor que o maior valor entre as estações. A coluna que se compara é o **ganho sobre a climatologia** (1 − pinball do modelo
÷ pinball da climatologia), cada um no seu alvo.

| Medida | rain_v1 (alvo: máximo) | rain_v3 (alvo: mais próxima) |
|---|---|---|
| Modelo escolhido em 1 h / 3 h / 6 h | gb_rede / gb_rede_om / gb_rede_om | gb_rede_om / gb_rede_om / gb_rede_om |
| Pinball no teste, 1 h / 3 h / 6 h (mm) | 0,144 / 0,381 / 0,725 | 0,070 / 0,210 / 0,429 |
| Ganho sobre a climatologia, 1 h / 3 h / 6 h | **0,364 / 0,311 / 0,255** | **0,312 / 0,269 / 0,214** |
| Ganho sobre a climatologia quando já chove, 1 h / 3 h / 6 h | 0,373 / 0,331 / 0,284 | 0,373 / 0,340 / 0,279 |
| Eventos de chuva forte no teste | **28** | **13** |
| `L_liga` (P de chuva forte em 1 h) | 0,1055 | 0,1634 |
| `L_desliga` e duração mínima | 0,3 × `L_liga`; 0 min | 1,0 × `L_liga` (sem histerese); 0 min |
| Eventos avisados | 19 de 28 | 4 de 13 |
| Antecedência mediana (IC 95%) | 20 min (5 a 40) | 0 min (0 a 10) |
| Falsos por evento, depois do agrupamento | 2,25 | 0,54 |
| Avisos que ligaram antes de começar a chover no ponto (60 min < 0,2 mm) | 0 | 0 |

Fontes: `reports/v4/rain/evaluation.json` e `reports/rain_v3/evaluation.json`; `reports/rain_v1b/regras_alerta.json` e
`reports/rain_v3/regras_alerta.json` (parte `teste.escolhido`, simulação do dado como chega).

### Qual regra gerou cada coluna, e por que a Fase 3 dizia 20 de 28 e 3,0 falsos

- **As duas colunas** saem da simulação do dado como chega (cenário estável, ciclos 1, 4 e 7 min depois da âncora), com a
  máquina de estados do `rain_v1b` (`mapi_ai/rain/alert_rules.py`):
  - liga com P ≥ `L_liga` ou com 20,9 mm em 10 min;
  - expira em 60 min sem renovar;
  - cancela com menos de 0,2 mm em 30 min;
  - agrupa episódios separados por menos de 60 min de seco.
- **A regra de cada coluna** é a "escolhida" na validação:
  - no `rain_v1`, `L_desliga` = 0,3 × `L_liga` (com histerese), sem duração mínima;
  - no `rain_v3`, `L_desliga` = 1,0 × `L_liga` (sem histerese), sem duração mínima.
  - No teste, a regra "sem histerese" do `rain_v1` dá exatamente os mesmos números da escolhida: a histerese não mudou nada.
- **Os 20 de 28 e 3,0 falsos por evento da Fase 3** (`reports/v4/rain/RELATORIO.md`) são do **laboratório**: todas as leituras
  disponíveis na hora e aviso cru, passo a passo, sem máquina de estados.
  - **19 em vez de 20 avisados** é o efeito dos atrasos de chegada das estações. A simulação da Fase 2.3 já dava 19 de 28
    (`reports/rain_v1b/SIMULACAO.md`).
  - **2,25 em vez de 3,0 falsos** vem do agrupamento de 60 min. Antes de agrupar, são 2,61 por evento.

## Leitura

1. **Com 13 eventos de chuva forte no teste, os IC são largos.** São menos de 15, e qualquer diferença de avisados ou de
   antecedência entre os dois modelos está dentro do acaso.
2. **O `rain_v3` mede outro evento, mais raro.** A chuva forte na estação mais próxima acontece cerca de metade das vezes que
   no máximo entre estações (13 contra 28 no teste).
3. **Ele avisa menos e erra menos.** Avisa 4 de 13 eventos e mal se antecipa (mediana de 0 min), mas tem 0,54 falso por
   evento, contra 2,25 do `rain_v1`.
4. **O ganho sobre a climatologia é um pouco menor** em todos os horizontes (0,31 contra 0,36 em 1 h). Prever a chuva de uma
   estação é mais difícil que prever o maior valor de várias. Quando já chove, os dois empatam.
5. **Nenhum dos dois avisa antes de começar a chover no ponto.** A antecedência real é "quando a chuva forte já está caindo
   ou começa em até cerca de 20 min" (`rain_v1`); com o `rain_v3`, menos que isso.
6. **O `rain_v3` não vai ao ar.** Ele roda em sombra ao lado do `rain_v1`, cada um com a sua série. A escolha entre eles é da
   validação de 2027 (R-prev, `PRE-REGISTRO-REGRA-SO-CHUVA-2027.md` da api) ou de decisão do Lucas.
