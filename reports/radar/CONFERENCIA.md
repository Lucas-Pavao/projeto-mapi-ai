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
