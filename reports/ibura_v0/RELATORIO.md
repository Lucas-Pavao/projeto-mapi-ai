# Ibura v0 — chuva × maré prevista e escada de antecedência (onda 18)

- Pré-registro: `projeto-mapi-api/docs/estudos/ibura-v0/PRE-REGISTRO-IBURA-V0.md`, commit `40e62cf` (escrito e gravado antes de rodar).
- Rodado em 2026-12-05: `python -m mapi_ai.ibura_v0` (`ibura_v0.json`, `curva_chuva_mare.png`, `confiabilidade.png`) e
  `python -m mapi_ai.ibura_escada` (`escada.json`).
- **Natureza:** ajuste e diagnóstico dentro da amostra de calibração (os 18 dias da Defesa Civil já tinham sido olhados).
  Não é validação. Nada vai para a tela.

## 1. Dados

- 4.259 ponto-dias, 984 dias, 01/09/2021 a 25/06/2024, série `MAIS_PROXIMA` (fonte: `ibura_v0.json`, `dados`).
- **38 positivos**: Derby 10, Ibura 11, CIn 6, Mascarenhas 11, Jaboatão 0. O ADR 0031 tinha 37 na série do máximo. A
  diferença vem dos dias com série completa, que mudam com a série.
- O menor positivo tem 19,7 mm em 6 h. **Nenhum positivo é dia seco.**

## 2. Resultado fora da dobra (5 dobras agrupadas por dia)

| Modelo | AUC [IC95] | PR-AUC [IC95] | Brier | BSS [IC95] | Mesmo nº de marcações da regra (231): POD · falsos por ponto-ano | Só Ibura: acertos de 11 · falsos/ano |
|---|---|---|---|---|---|---|
| Regra 6 h ≥ 25 mm | 0,978 [0,967; 0,987] | **0,202** [0,105; 0,342] | 0,049 (0/1) | −4,48 | **0,816** (31/38) · 17,2 | 8 · 17,5 |
| v0-A (chuva 6 h, maré máx. próx. 6 h, chuva 72 h) | 0,968 [0,952; 0,982] | 0,160 [0,075; 0,299] | 0,0094 | −0,06 [−0,45; 0,09] | 0,711 (27/38) · 17,5 | 7 · 18,3 |
| v0-B (v0-A + chuva × maré) | 0,969 [0,954; 0,982] | 0,162 [0,079; 0,300] | 0,0095 | −0,07 [−0,48; 0,09] | 0,711 (27/38) · 17,5 | 7 · 17,9 |
| Referência ADR 0031 na série nova | 0,965 [0,949; 0,981] | 0,154 [0,079; 0,288] | 0,0096 | −0,08 [−0,43; 0,09] | 0,842 (32/38) · 17,1 | 10 · 16,3 |

Fonte: `ibura_v0.json`, `fora_da_dobra`. O BSS da regra é contra a climatologia de cada dobra, com a regra como 0/1.

## 3. Leitura pré-registrada

1. **A maré prevista à frente não tem efeito mensurável.** Razão de chances por +0,5 m na v0-A: **0,70** (IC95 0,28 a 2,07).
   O IC inclui 1. Na referência (maré na hora da chuva), 1,62 (0,93 a 3,00), também inclui 1.
2. **A v0 não melhora a regra.** Diferença de PR-AUC (v0-A − regra): −0,042, IC95 [−0,095; −0,001]. A v0-A fica **abaixo**
   da regra. A interação (v0-B) não muda nada.
3. Chuva de 6 h: ×2,44 por 10 mm (1,84 a 4,18). Chuva de 72 h: ×0,84 por 10 mm (0,59 a 1,04), sem efeito.
4. O BSS dos modelos fica em torno de 0, com o IC cruzando 0: a probabilidade não é melhor que a frequência de registro.
   Nenhum dos modelos serve como probabilidade para a tela.

**Por que a maré some aqui:** o rótulo é diário, a até 2 km, e cai em 18 dias da cidade inteira, todos com chuva forte. Um
rótulo assim não tem como separar o mecanismo de maré. É a hipótese do relatório colado, agora com o número: o rótulo não
contém nenhum dia seco.

## 4. Ramo maré/bombas (descritivo)

- Com o limiar de 1,86 m (a preamar citada em 24/04/2026), um alerta "só maré" em dia seco dispararia em **223 dias por ano**
  em Ibura (fonte: `ibura_v0.json`, `ramo_mare_bombas_descritivo`).
- A preamar diária máxima tem mediana de **2,10 m** na tábua DHN 2021–2026, e 82,3% dos dias passam de 1,86 m (fonte:
  `escada.json`). **1,86 m é uma maré comum, abaixo da mediana.** O limiar não serve.

## 5. Escada de antecedência nos eventos do catálogo

A hora de referência é aproximada, tirada do período citado na notícia. "Antes" é medido até essa hora, não até o início da
lâmina. Fonte: `escada.json`.

| Evento | Chuva 24 h antes (mm) | 6 h ≥ 25 mm, primeira vez | R60 ≥ 25,15 mm, primeira vez | Preamares próximas (m) | Leitura |
|---|---|---|---|---|---|
| 25/05/2022 tarde | 153,4 | 24/05 17:50 (21 h antes) | não | 12:47 2,10 | chuva longa |
| 28/05/2022 dia | 211,6 | 27/05 19:20 (17 h) | 28/05 02:10 (10 h) | 02:24 2,10; 14:47 2,20 | chuva extrema (Onda de Leste) |
| 11/07/2022 manhã | **0,6** | não | não | 01:26 2,10; 14:02 2,20 | **seco; pane das bombas** (notícia); maré comum |
| 06/02/2025 manhã | 132,1 | 05/02 11:00 (22 h) | não | 05/02 22:02 1,87; 10:34 1,77 | chuva longa, maré baixa |
| 15/05/2025 dia | 79,6 | 14/05 20:10 (16 h) | não | 05:14 2,15 | chuva da noite |
| 24/04/2026 manhã | **92,0** | 23/04 18:00 (16 h) | 23/04 20:20 (14 h) | 10:16 **1,86** | chuva da noite + maré comum; **não é "só maré"** |
| 26/06/2026 (incerto) | 36,7 | não (24,7) | não | 01:25 1,91; 13:47 1,89 | abaixo da regra |
| 23/07/2026 madrugada (incerto) | 48,4 | 22/07 23:30 (3,5 h) | não | 22:51 1,72 | chuva da noite |

Leitura:

1. Nos 7 eventos com chuva, a regra de 25 mm em 6 h disparou em 6, de 3,5 a 22 h antes da hora citada. Ela dispara com a
   chuva já caindo: a "antecedência" é sobre a notícia, não sobre o início da chuva.
2. **A R60 (candidata principal de 2027) disparou em só 2 dos 7.** Nesses eventos, o alagamento vem de chuva longa e
   moderada (máximo de 60 min de 8 a 25 mm), não de 1 h intensa. É exploratório (eventos de notícia, olhados agora) e não
   muda o pré-registro de 2027, mas é argumento para a banca e para o orientador ao fechar os [fechar] dele.
3. O único dia seco é o da pane das bombas, com maré comum. A maré prevista não antecipa esse caso. O que antecipa é o estado
   da estação de bombeamento, e esse dado não existe aberto (pedido LAI 12).
4. A maré dá horas de antecedência de graça, mas, com o rótulo de hoje, não há evidência de que ela discrimine.

## 6. Limitações

- Rótulo diário, a 2 km, 18 dias, com viés de notificação.
- Catálogo de notícias vindo de um relatório de pesquisa colado, não conferido nas fontes primárias aqui.
- A tábua é do Porto do Recife (NR da DHN); a saída para o Tejipió pode ter atraso e amplitude diferentes.
- A série `MAIS_PROXIMA` em 24/04/2026 é a estação Areias (0,70 km). A hora citada vem de agregador.
