# Fase 15 — chuva do ponto e checagem do portão de Ibura (sem rótulo)

- Rodado em 30/11/2026: `python -m mapi_ai.flood.checagem_fase15`. Saída em `checagem_ibura.json` e `checagem_ibura.log`.
- **Séries:** `data/chuva_ponto/<método>/`, exportadas de `GET /api/alerta/serie-10min.csv?metodo=...`, com a API na main
  `e6cbdf3` (ADR 0037).
  - Período: 01/09/2021 a 01/11/2026, com 271.728 passos de 10 min por ponto.
- **Rótulos:** nenhum. Nenhum dia com relato foi lido.

## 1. A série nova

| Ponto | Total por ano: máximo / mais próxima / IDW | Dias de chuva forte por ano: máximo / mais próxima / IDW | 06/02/2023: máximo / mais próxima |
|---|---|---|---|
| Ibura | 4.706 / 2.185 / 2.169 mm | 12,73 / **4,45** / 3,64 | 196,7 / **98,4** mm |
| CIn | 5.445 / 2.217 / 2.262 mm | 16,92 / 4,08 / 2,53 | 147,8 / 48,2 mm |
| Derby | 4.956 / 2.107 / 2.148 mm | 15,97 / 3,94 / 3,55 | 247,5 / 162,2 mm |
| Jaboatão | 3.614 / 2.452 / 2.456 mm | 9,92 / 4,56 / 4,56 | 78,8 / 78,8 mm |
| Mascarenhas | 3.949 / 2.007 / 2.030 mm | 9,52 / 3,24 / 2,84 | 142,6 / 98,4 mm |

- **A normal do Recife é de 2.155,5 mm por ano** (INMET 1991–2020, estação 82900). Com a estação mais próxima, os 5 pontos
  ficam entre 2.007 e 2.452 mm por ano; com o máximo a cada passo, entre 3.614 e 5.445 mm.
- **Ibura em 06/02/2023: 98,4 mm**, igual ao total da estação 261160621A, a 0,70 km. Esse é o aceite da etapa.
- **Conferência do MAXIMO:** a série nova é idêntica à antiga, passo a passo, em Ibura e no CIn.
  - Em Derby, Jaboatão e Mascarenhas difere, porque a série antiga (`data/bucket10/`, exportada em 17/11) é da posição dos
    pontos **antes** do alinhamento de 21/11. Ela usa outro conjunto de estações; em Mascarenhas, por exemplo, entra a
    260790106A e sai a 261160619A.
  - Isso afeta as reconstruções das Fases 13 e 14 nesses três pontos (seção 4).

## 2. Checagem do portão em Ibura (cenário central, chuva medida como projeção de 6 h)

Dias de ALERTA por ano, com C_ef nas pontas da faixa das 3 bocas e no teto do cano de 0,6 m:

| Série | Chuva forte por ano | Regras | C_ef 0,084 m³/s | C_ef 0,335 m³/s | C_ef 0,896 m³/s |
|---|---|---|---|---|---|
| máximo | 12,73 | A (hoje, sem maré) | 44,5 | 0,0 | 0,0 |
| máximo | 12,73 | A + B | 127,3 | 78,2 | 71,3 |
| máximo | 12,73 | A + D | 101,7 | 51,3 | 36,8 |
| **mais próxima** | **4,45** | A (hoje, sem maré) | 21,0 | 0,0 | 0,0 |
| **mais próxima** | **4,45** | **A + B** | **76,2** | **42,4** | **39,4** |
| **mais próxima** | **4,45** | **A + D** | **60,2** | **24,3** | **16,2** |
| IDW | 3,64 | A + B | 76,0 | 44,5 | 42,8 |
| IDW | 3,64 | A + D | 54,6 | 18,8 | 12,3 |

- Com o canal ao lado (D), a saída do ponto segue o nível do canal, e a regra B não muda nada.
- **Pela ficha, Ibura teria D ligado:** o canal está a 13 m e a rua fica 5 cm abaixo da margem.

### Choques do pessimista, um por vez (série mais próxima)

| Regras | Choque | C_ef 0,084 | C_ef 0,335 | C_ef 0,896 |
|---|---|---|---|---|
| A + B | entupimento −40% | 96,0 | 49,7 | 40,2 |
| A + B | maré +0,3 m | **121,9** | **99,8** | **97,8** |
| A + D | entupimento −40% | 80,8 | 30,9 | 19,6 |
| A + D | maré +0,3 m | 62,2 | 25,5 | 17,4 |
| A + D | uma bomba parada | 63,9 | 28,1 | 20,4 |
| A + D | sem comporta | **182,5** | **155,2** | **150,6** |

O limite da ATENÇÃO é 2 × 4,45 = 8,9 dias por ano.

### Δ do datum ±0,37 m (série mais próxima, central)

| Regras | Maré 0,37 m mais alta que o terreno | Δ atual | Maré 0,37 m mais baixa que o terreno |
|---|---|---|---|
| A + B | 133,4 / 115,4 / 113,2 | 76,2 / 42,4 / 39,4 | 39,8 / **3,4** / **1,8** |
| A + D | 62,9 / 25,7 / 18,2 | 60,2 / 24,3 / 16,2 | 58,4 / 22,4 / 13,5 |

- "Maré mais baixa que o terreno" é o cenário de viés do ADR 0009: o MDT fica 0,37 m abaixo das RRNN em chapa (n = 17),
  mas isso não foi medido no terreno nu.
- Só nesse cenário A + B passa no portão 2, com C_ef ≥ 0,335 m³/s.

## 3. Leitura

1. **A troca da chuva é a mudança grande.** Os dias de chuva forte caem cerca de 3 vezes (12,7 para 4,45 em Ibura), e os
   totais voltam para a normal. O portão fica mais duro, porque o limite cai junto.
2. **Ibura não passa no portão 2 com o desenho pedido** (A e B sempre ligadas, D automático), com nenhum C_ef da faixa nem
   com o cano no limite.
   - Com A + B, o piso é de cerca de 39 dias por ano, vindo da maré: quando ela passa da rua, a saída fecha, e qualquer chuva
     enche a depressão de 5,9 m³.
   - Com A + D, o piso é de cerca de 16 dias por ano, vindo do canal, que transborda na avenida.
   - Sem maré nem canal (A), o balde passa de 21 dias para 0. Ele vira o limiar de intensidade da Fase 14.
3. **O sinal da maré está dentro do erro do datum.** Com A + B, deslocar a referência 0,37 m muda o resultado de 3 para
   115 dias por ano. Enquanto o pedido 03 (datum e geoide do MDT) não chegar, a física da maré em Ibura não decide nada.
4. **A comporta é o choque dominante no pessimista** (150 a 183 dias por ano). Como ela é "presumida", o pessimista de Ibura
   fica muito acima de 2 × chuva forte com qualquer C_ef.
5. Pela seção 5 do pedido, **a etapa para aqui e volta ao Lucas.** Nenhuma regra específica de Ibura foi criada.

## 4. Efeito colateral nas Fases 13 e 14

As reconstruções das Fases 13 e 14 em Derby, Jaboatão e Mascarenhas usaram a série de 17/11, da posição antiga dos pontos.
Os números delas nesses três pontos ficam como histórico. Refazer exige rodar de novo com `data/chuva_ponto/MAXIMO/`, a
série da posição atual. Ibura e o CIn não mudam.
