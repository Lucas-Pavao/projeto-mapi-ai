# Radar da APAC, bloco R1: conferência da legenda contra os pluviômetros (30/11/2026)

- **Decisões do Lucas (30/11):** reabrir o radar no ADR 0033; pySTEPS aprovado como dependência; **pedido 10 à APAC não
  enviado**. Por isso a legenda segue inferida (`mapi_ai/radar/legenda.py`, `INFERIDA = True`).
- **Nada derivado do radar vai à tela pública** até o termo de uso chegar.
- **Dados:** 2.536 CAPPI de 12/11 18h25 a 30/11 21h55 UTC (66 ausentes) e os blocos da PED com duração de 10 a 60 min, de
  12/11 a 30/11, exportados do `canonical_rain_block_v` (`data/radar/estacoes_10min.csv.gz`, SHA-256 `f918bba0…1191`).
- **Regra escrita antes:** a docstring de `mapi_ai/radar/conferencia.py`. O PARE estava em acerto < 0,7 ou razão de volume
  fora de 0,1 a 10.

## Resultado pela regra (`reports/radar/conferencia_pluviometros.json`)

| Medida | Oeste a leste | Leste a oeste |
|---|---|---|
| Blocos comparados | 9.384 | 8.188 |
| Acerto (chove / não chove) | 0,979 | 0,976 |
| Acerto balanceado | 0,535 | 0,498 |
| POD / FAR / CSI | 0,074 / 0,75 / 0,061 | 0 / 1 / 0 |
| Razão de volume radar ÷ pluviômetro (blocos molhados) | 0,29 (0,19 a 0,35 pelos limites da classe) | 0,63 |

- **Orientação:** fica oeste a leste. Leste a oeste não acerta nenhum bloco, mesmo com vizinhança de 14 px.
- **O PARE da regra não disparou.** O acerto alto vem dos 98% de blocos secos.
- **Na prática a conferência falhou:** o pixel calculado da estação vê 7% dos blocos em que o pluviômetro marca chuva, e 3 de
  cada 4 avisos do radar são falsos.

## Diagnóstico depois da regra (exploratório; `reports/radar/diagnostico.json`)

1. **Cinza 200,200,200 não é chuva.** Aparece em 5,4% dos blocos molhados e em 6,9% dos secos.
2. **As cores separam chuva de seco.** No máximo da janela, cor ≥ 0,5 mm/h aparece em 10,8% dos blocos molhados e em 0,7%
   dos secos.
3. **Há um deslocamento.** A melhor separação fica **4 linhas ao sul** do pixel calculado (cerca de 3 km), com 24,9% dos
   molhados contra 0,5% dos secos. Esticar a imagem linear em latitude, e não em Mercator, explica só cerca de 1,5 linha.
   O resto não tem explicação com fonte.
4. **Mesmo deslocado, o radar vê um quarto da chuva medida.** É compatível com chuva fraca abaixo da menor classe, mas não
   foi verificado.

## O que isso quer dizer para R2 a R5

- A extrapolação (R2) e a avaliação de antecedência (R3) usariam um campo com posição incerta em cerca de 3 km. Esse é o
  tamanho da vizinhança de um ponto crítico.
- O campo também perde três quartos da chuva que os pluviômetros medem.
- Corrigir o deslocamento com estes mesmos dados é calibrar sem rótulo de alagamento, o que é permitido. Mas seria um número
  sem fonte, que a APAC poderia confirmar (geometria e legenda, pedido 10).
- **Parei aqui.** A decisão está no PR.

# Prompt de 08/12 (sem API paga): blocos B1 e B2 (30/11/2026, noite)

## B1 — Legenda e máscara

- **Legenda v2:** `legenda-apac-cappi-inferida-v2`, com 15 classes.
  - As duas do topo nunca apareceram nas imagens de 12/11 a 30/11. A cor delas veio da própria legenda
    (`legenda_radar_apac.png`, SHA `badc7ad0…`): 194,0,0 para 213–365 mm/h e 255,0,255 para ≥ 365 mm/h. Ficam marcadas
    `NAO_OBSERVADAS`.
  - O valor de cada pixel é o limite inferior da classe (`legenda.valor`).
- **As cores da legenda não são as das imagens.** Por exemplo, a legenda usa 170,255,255 e a imagem 165,255,255. O casamento
  segue inferido.
- **Máscara fixa:** são os pixels coloridos em ≥ 90% das 20 imagens com menos pixels visíveis (`campo.mascara_fixa`), mais o
  que fica fora dos 250 km.
- **Só Chã Grande, sem mosaico:** em 847 imagens (uma em cada 3), o eco colorido vai no máximo a **252,8 km** do radar, ou
  seja, a borda do círculo de 250 km mais cerca de um pixel e o erro de posição. Não há eco além disso.
- **Teste:** a imagem de 13/11 12h05 (SHA `97f41d30…`) tem a contagem por classe fixada no teste. O extrato não trazia
  contagem por imagem, então a referência é a contagem de 30/11. Cor desconhecida vira "sem valor".

## B2 — Conferência radar × pluviômetro: **PARE**

O prompt pede a classe do radar no pixel da estação contra a chuva medida nos mesmos 10 min. Na PED, blocos de 10 min só
existem quando chove; em tempo seco os blocos são de 60 min. A tabela traz os dois.

| Comparação | Blocos | Acerto | POD | Razão de volume radar ÷ pluviômetro |
|---|---|---|---|---|
| Mesmos 10 min (pedido do prompt) | 88 | **0,31** | 0,10 | **0,06** |
| Blocos de 10 a 60 min | 9.384 | 0,98 (quase tudo seco) | 0,07 | 0,29 |
| Sensibilidade, 4 linhas ao sul, mesmos 10 min | 92 | 0,38 | 0,21 | 0,22 |

**Viés por faixa do pluviômetro.** Na mediana, o radar marca **0 mm/h em todas as faixas**, inclusive em 4 blocos de 15 a
43 mm/h, mesmo com o deslocamento:

| Faixa medida no pluviômetro | Blocos | Mediana no pluviômetro | Mediana no radar |
|---|---|---|---|
| 0 a 0,5 mm/h | 61 | 0,3 mm/h | 0 |
| 0,5 a 2 mm/h | 64 | 1,2 mm/h | 0 |
| 2 a 5 mm/h | 29 | 3,5 mm/h | 0 |
| 5 a 15 mm/h | 17 | 7,2 mm/h | 0 |
| 15 a 43 mm/h | 4 | 19,5 mm/h | 0 |

As duas condições do PARE do prompt disparam: acerto abaixo de 0,7 e viés de ordem de grandeza. **A legenda, a posição ou as
duas podem estar erradas, e a demo não deve ir para a apresentação.** B3 a B5 não foram rodados.

Fontes: `reports/radar/conferencia_pluviometros.json` e `conferencia_pluviometros_desloc4.json`
(`python -m mapi_ai.radar.conferencia [linhas]`).
