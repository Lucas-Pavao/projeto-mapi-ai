# Balde genérico — relatório (onda 16, Fase 14)

- Pré-registro: `projeto-mapi-api/docs/estudos/balde-generico/PRE-REGISTRO-BALDE-GENERICO.md` (commit `2753630`, antes de qualquer conta).
- Desenho: `projeto-mapi-api/docs/estudos/balde-generico/2026-11-30-balde-generico-design.md`.
- Terreno: `data/generico/generico.json` (SHA-256 `e024a16c…`), cópia de `projeto-mapi-api/docs/terreno/generico/`
  (etapa `generico`, commit `91b0359` da api).

## Drenagem a jusante e A_rede (30/11/2026)

A regra do pré-registro (seção 3) escolheu **A_rede = 2,0 km²**. O proposto era 0,5 km², mas com ele só 2 dos 4 pontos do
Recife caíram a até 50 m de um eixo de canal ou rio do ESIG. Com 2,0 km² foram 3 dos 4 (fonte: `generico.json`, chave
`conferencia_esig`).

| Ponto | 0,5 km² | 2,0 km² | Soleira (2,0 km²) | Rua | HAND |
|---|---|---|---|---|---|
| Ibura | 13,6 m | 0,1 m | 0,529 m | 1,31 m | 0,781 m |
| CIn | 514,0 m | sem drenagem em 2 km | — | 7,679 m | — |
| Derby | 23,1 m | 23,1 m | 1,444 m | 2,43 m | 0,986 m |
| Mascarenhas | 340,7 m | 0,8 m | 1,415 m | 2,18 m | 0,765 m |
| Jaboatão | fora do ESIG | fora do ESIG | 37,23 m (acima da preamar: maré não entra) | 41,61 m | 4,38 m |

- As colunas 0,5 km² e 2,0 km² dão a distância da célula de drenagem ao eixo do ESIG mais próximo.
- Cotas no MDT. A cota da rua é igual à `cota_rua_m_raio3m` do `ponto_terreno.csv` nos 5 pontos.

## Etapa 1 — Ibura (30/11/2026)

Comando: `python -m mapi_ai.flood.avaliacao_generico etapa1` (commit da IA `3f5a6a3`). Saída: `etapa1.json` (SHA-256
`e1ecd6ba…`) e `etapa1.log`.

- **Parâmetros:**
  - área 10.879 m² (por qualquer rua);
  - rua 1,31 m, soleira 0,529 m e HAND 0,781 m no MDT. A maré entra.
- **Reconstrução:** 4,70 anos calculados e 12,73 dias de chuva FORTE por ano.
- **Catálogo:** 12 dos 13 dias com relato e 71 dos 74 sem relato têm nível. Os outros 4 ficam de fora por falta de dado.

| i_eq (mm/h) | Dias com ALERTA/ano | Dias com ALERTA ou ATENÇÃO/ano | POD | POFD | Peirce | Condição 1 (≤ 12,73) | Condição 2 (≤ 25,46) |
|---|---|---|---|---|---|---|---|
| 20 | 160,91 | 378,23 | 12/12 = 1,000 | 67/71 = 0,944 | 0,056 | não | não |
| 30 | 140,48 | 368,87 | 11/12 = 0,917 | 63/71 = 0,887 | 0,029 | não | não |
| 40 | 129,41 | 357,16 | 11/12 = 0,917 | 52/71 = 0,732 | 0,184 | não | não |
| 50 | 121,54 | 343,11 | 9/12 = 0,750 | 43/71 = 0,606 | 0,144 | não | não |
| 60 | 117,49 | 325,02 | 9/12 = 0,750 | 41/71 = 0,577 | 0,173 | não | não |
| 80 | 112,81 | 295,44 | 9/12 = 0,750 | 40/71 = 0,563 | 0,187 | não | não |
| 100 | 109,83 | 271,17 | 7/12 = 0,583 | 36/71 = 0,507 | 0,076 | não | não |
| 130 | 107,70 | 243,07 | 5/12 = 0,417 | 34/71 = 0,479 | −0,062 | não | não |

**Resultado: nenhum i_eq cumpre as duas condições. Pela seção 4 do pré-registro, a etapa para aqui.** O resultado volta ao
Lucas antes de qualquer transferência, e a etapa 2 não rodou.

- Contagem por ano acima de 365: é o mesmo cálculo da Fase 13 (`dias_por_ano`). O denominador conta só as linhas calculadas,
  e um dia com algumas linhas conta inteiro.

## Diagnóstico depois da parada (sem rótulo)

Comando: `python -m mapi_ai.flood.avaliacao_generico diagnostico1`. Saída: `diagnostico_etapa1.json` (SHA-256 `e4cb5f5f…`)
e `diagnostico_etapa1.log`. Só usa a reconstrução: nenhum dia do catálogo e nenhum Peirce. Não escolhe nada.

| i_eq (mm/h) | ALERTA/ano com maré | ALERTA ou ATENÇÃO/ano com maré | ALERTA/ano sem maré | ALERTA ou ATENÇÃO/ano sem maré |
|---|---|---|---|---|
| 20 | 160,91 | 378,23 | 66,62 | 360,14 |
| 30 | 140,48 | 368,87 | 37,67 | 318,85 |
| 40 | 129,41 | 357,16 | 20,86 | 267,34 |
| 50 | 121,54 | 343,11 | 12,35 | 215,19 |
| 60 | 117,49 | 325,02 | 7,02 | 160,28 |
| 80 | 112,81 | 295,44 | 1,70 | 90,67 |
| 100 | 109,83 | 271,17 | 0,43 | 44,49 |
| 130 | 107,70 | 243,07 | 0,00 | 12,13 |

Duas causas:

1. **A maré pela soleira genérica.**
   - A drenagem do MDT em Ibura fica a 0,529 m, só 5 cm acima da maré mediana de 2026 (1,30 m NR = 0,479 m no MDT;
     `tools/terreno/canais.py`, `MARE_NR`).
   - Nas linhas calculadas, a saída fica com menos da metade da vazão em 16,0% do tempo e fechada (f = 0, maré ≥ rua) em
     7,9%. Com a saída fechada, qualquer chuva prevista enche a depressão. Isso dá o piso de cerca de 108 dias com ALERTA por
     ano, que quase não muda com i_eq.
   - No mundo real a saída de Ibura tem 3 bombas (`projeto-mapi-api/docs/extratos/bombas-comportas.md`), justamente o tipo de
     dado que o núcleo genérico não usa.
2. **A depressão quase não guarda água.** Até 15 cm acima da rua cabem 5,9 m³, e cada milímetro de chuva traz 9,4 m³
   (0,86 × 10.879 m²). Sem maré, o balde vira um limiar de intensidade: dá ALERTA quando a chuva prevista num passo passa
   de i_eq por menos de 1 mm.

Sem o fator de maré, só i_eq = 130 mm/h cumpre as duas condições (0,00 ≤ 12,73 e 12,13 ≤ 25,46), na ponta da grade. Esse
número **não é escolha**: qualquer mudança agora seria emenda feita depois de ver a etapa 1 e precisa ser declarada assim.

## Emenda 1: etapa 1 sem maré (30/11/2026)

O Lucas escolheu "Tirar a maré do núcleo" (emenda 1 do pré-registro, commit `aa68e2c` da api, declarada como feita depois de
ver a etapa 1). Comando: `python -m mapi_ai.flood.avaliacao_generico etapa1` (commit da IA `f877833`). Saída:
`etapa1_emenda1.json` (SHA-256 `44954e00…`) e `etapa1_emenda1.log`.

| i_eq (mm/h) | Dias com ALERTA/ano | Dias com ALERTA ou ATENÇÃO/ano | POD | POFD | Peirce | Cond. 1 | Cond. 2 |
|---|---|---|---|---|---|---|---|
| 20 | 66,62 | 360,14 | 12/12 | 60/71 | 0,155 | não | não |
| 30 | 37,67 | 318,85 | 9/12 | 42/71 | 0,158 | não | não |
| 40 | 20,86 | 267,34 | 7/12 | 17/71 | 0,344 | não | não |
| 50 | 12,35 | 215,19 | 6/12 | 10/71 | 0,359 | sim | não |
| 60 | 7,02 | 160,28 | 4/12 | 4/71 | 0,277 | sim | não |
| 80 | 1,70 | 90,67 | 2/12 | 2/71 | 0,138 | sim | não |
| 100 | 0,43 | 44,49 | 0/12 | 0/71 | 0,000 | sim | não |
| 130 | 0,00 | 12,13 | 0/12 | 0/71 | 0,000 | sim | sim |

**Escolhido: i_eq = 130 mm/h** (emenda 2, commit `aa0681d` da api), o único que cumpre as duas condições. Com ele o núcleo não
dá ALERTA em Ibura nos 4,70 anos calculados. A condição 2 é a que decide: a ATENÇÃO (0,6 × i_eq no q95) liga em mais de 25,46
dias por ano até 100 mm/h.

## Etapa 2 — transferência sem ajuste (30/11/2026)

Comando: `python -m mapi_ai.flood.avaliacao_generico etapa2 --i-eq 130`. Saída: `etapa2.json` (SHA-256 `dc09589e…`) e
`etapa2.log`.

- **Dias:** os do catálogo em que os três modelos têm nível no ponto.
- **IC 95%:** bootstrap de dias, separado por tipo (B = 2000, semente 20261130).
- **Hoje:** as regras no ar desde 29/11 (`conferencia_fase13.ADOTADAS`).
- **Só chuva:** ALERTA se a soma de 60 min passou de 25,15 mm no ponto, no dia de Recife.
- **Seleção dos dias sem relato:** pelo catálogo do ADR 0034, são dias com 15 a 40 mm medidos e sem relato a até 2 km.

| Ponto | FORTE/ano | Genérico: ALERTA/ano (ALERTA ou ATENÇÃO) | Hoje: ALERTA/ano (ALERTA ou ATENÇÃO) | Peirce genérico | Peirce hoje | Peirce só chuva |
|---|---|---|---|---|---|---|
| Ibura | 12,73 | 0,00 (12,13) | 0,00 (193,91) | 0,000 (0/12; 0/71) | 0,000 (0/12; 0/71) | 0,442 (7/12; 10/71) [0,137; 0,735] |
| CIn | 16,92 | 0,00 (15,03) | 0,00 (43,65) | 0,000 (0/6; 0/67) | 0,000 (0/6; 0/67) | 0,201 (3/6; 20/67) [−0,192; 0,609] |
| Derby | 17,08 | 0,00 (0,00) | 9,68 (21,53) | 0,000 (0/10; 0/74) | 0,319 (4/10; 6/74) [0,019; 0,632] | 0,143 (4/10; 19/74) [−0,157; 0,470] |
| Jaboatão | 11,84 | 0,00 (0,00) | 0,00 (0,20) | sem dia com relato (0/72) | sem dia com relato (0/72) | sem dia com relato (13/72) |
| Mascarenhas | 11,25 | 0,00 (3,76) | 21,70 (217,66) | 0,000 (0/12; 0/76) | 0,197 (6/12; 23/76) [−0,105; 0,500] | 0,329 (6/12; 13/76) [0,039; 0,623] |

Somado (contagens somadas antes da razão):

| Pontos | Genérico | Hoje | Só chuva | Genérico − hoje | Genérico − só chuva |
|---|---|---|---|---|---|
| 5 pontos (40 com relato; 360 sem) | 0,000 [0,000; 0,000] | 0,169 (10/40; 29/360) [0,021; 0,332] | 0,292 (20/40; 75/360) [0,026; 0,553] | [−0,332; −0,021] | [−0,553; −0,026] |
| 4 transferidos (sem Ibura) | 0,000 | 0,257 (10/28; 29/289) [0,037; 0,495] | 0,239 (13/28; 65/289) [−0,021; 0,511] | [−0,495; −0,037] | [−0,511; 0,021] |

**Critério da seção 6:**

1. Genérico ≥ hoje: **não** (0,000 contra 0,169).
2. Genérico > só chuva: **não** (0,000 contra 0,292).
3. ALERTA ≤ FORTE em pelo menos 4 dos 5 pontos: sim (5 de 5).

**Não passa.** O genérico fica como resultado da dissertação, e o modelo de hoje continua.

## Leitura

- **O balde genérico vira um limiar de intensidade.**
  - As depressões do MDT nos pontos guardam pouco: em Ibura, 5,9 m³ até 15 cm acima da rua.
  - Sem maré, o ALERTA só depende de a chuva prevista num passo passar de i_eq.
  - As duas condições contra alerta demais empurram i_eq para a ponta da grade, onde ele não liga nunca.
  - Sem dado do lugar (bomba, comporta, cano), o núcleo não tem o que separar um ponto do outro.
- **A regra só de chuva teve o maior Peirce somado** nestes dias (0,292). Ela é genérica, mas os IC dos três se sobrepõem, e
  ela não foi pré-registrada como candidata a modelo do ar, só como comparação. Avaliar essa regra como modelo exige
  pré-registro próprio e a validação de 2027.
- **Os 18 dias com relato já tinham sido olhados antes** (ADR 0031, Fases 12 e 13). Tudo aqui é desenvolvimento.
