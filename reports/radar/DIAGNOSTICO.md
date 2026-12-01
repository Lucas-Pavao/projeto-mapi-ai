# Radar da APAC: diagnóstico da leitura (decisões do Lucas de 30/11; prazo 02/12 à noite)

**Regras escritas em 30/11/2026, antes de rodar qualquer conta deste diagnóstico.** O commit que cria este arquivo vem antes
dos commits com os resultados.

## Pergunta

O B2 deu acerto 0,31 e razão de volume 0,06 nos mesmos 10 min, com mediana 0 do radar em toda faixa do pluviômetro. Isso é
um erro de leitura (hora, posição ou legenda) ou um limite do radar?

## Regras

### a. Atraso e deslocamento (busca em grade, escolha na 1ª metade, medida uma vez na 2ª)

- **Unidade:** os blocos da PED de **10 min** (`CEMADEN_PED`, duração 10 min), de 12/11 a 30/11, em que a estação está dentro
  do alcance. O radar entra com a imagem de instante t + atraso, cuja janela de 10 min cobre o bloco: o instante da imagem
  (minuto terminado em 5) está dentro de (início, fim] do bloco deslocado pelo atraso.
- **Valor do radar:** o limite inferior da classe (`legenda.valor`), em mm/h × 10/60, no pixel (linha + dl, coluna + dc) da
  orientação oeste a leste. Pixel transparente vale 0. Cor fora da legenda ou máscara: o bloco sai da conta para aquele
  candidato.
- **Chove:** ≥ 0,2 mm em 10 min, nos dois lados.
- **Grade de candidatos:**
  - atraso de −180 a +180 min, a cada 10 min (37 valores);
  - dl e dc de −10 a +10 pixels (21 × 21).
  - São 16.317 candidatos.
- **Divisão:** os blocos de 10 min em que o pluviômetro OU o radar no pixel calculado indica chuva, ordenados pelo fim do
  bloco e cortados ao meio pela mediana do instante. A primeira metade escolhe; a segunda mede.
  - O pedido fala em "blocos com chuva". Como a PED manda bloco de 10 min só quando chove, quase todos os blocos de 10 min já
    são com chuva. O corte é pelo instante, não por estação.
- **Escolha:** o candidato com o maior acerto "chove / não chove" na primeira metade.
  - Desempate, nesta ordem: menor |atraso|, menor |dl| + |dc|, menor atraso, menor dl, menor dc.
  - Candidato com menos de 80% dos blocos da metade com valor do radar não concorre.
- **Medida:** na segunda metade, uma vez, com o candidato escolhido: acerto, acerto balanceado, POD, FAR e razão de volume
  (radar ÷ pluviômetro nos blocos em que algum dos dois chove). Também o candidato (0, 0, 0) na mesma metade, como referência.
- **Saída:** `reports/radar/diagnostico_grade.json`, com o acerto de cada candidato na primeira metade.

### b. Conferência visual

1. **Estações sobre a chuva:** a imagem do arquivo com mais pixels ≥ 25 mm/h a até 30 km do Recife, com as estações do Cemaden
   sobrepostas. A cor de cada estação vem da chuva medida no bloco de 10 min que contém o instante; cinza = sem bloco. Uma
   versão com a posição calculada e outra com o candidato escolhido em a.
2. **Gravado × painel:** uma imagem gravada contra a imagem que o painel da APAC mostra no mesmo horário, para ver a posição
   do eco em relação à costa.
   - O painel só serve as imagens dos últimos dias. A comparação usa o horário mais recente com eco perto da costa que o
     painel ainda tenha.
   - Se o painel não tiver eco perto da costa nesse período, digo isso, e a comparação vira a mesma imagem sobre a linha
     de costa.
- **Saídas:** `reports/radar/figuras/estacoes_sobre_radar_*.png` e `reports/radar/figuras/gravado_x_painel_*.png`.

### c. Chuva em cinza ou na máscara

- Para cada bloco de 10 min com pluviômetro ≥ 0,2 mm, classifico o pixel da estação na imagem do bloco (posição calculada,
  sem atraso) em: cor da legenda, transparente, cinza 200,200,200, outra cor fora da legenda, ou máscara fixa.
- Relato a contagem e o volume medido em cada categoria.
- **A máscara apagou eco** se mais de 10% dos blocos molhados caírem na máscara, ou se algum pixel da máscara tiver cor da
  legenda em mais de 5% das imagens com eco a até 30 km.

### d / e. Decisão (do Lucas)

- **Acerto na segunda metade ≥ 0,7:** é um achado de depois de ver, não confirmatório.
  - Corrijo a georreferência ou a hora no módulo.
  - Se houver tempo até 05/12, faço só o GIF offline do B5. Sem bloco C.
- **Acerto < 0,7:** é resultado negativo. A frase é: "a leitura da imagem do radar da APAC (legenda inferida e
  georreferência) não reproduz os pluviômetros", com as causas que este diagnóstico descartou. Nunca "o radar não vê a chuva".

---

# Resultados (30/11/2026, noite, depois do commit das regras `b01a35a`)

## a. Atraso e deslocamento (`diagnostico_grade.json`)

- **Amostra:** 72 blocos de 10 min, em 21 estações.
  - O corte pela mediana caiu em 13/11 07h20 UTC: 39 blocos na primeira metade e 33 na segunda.
  - Quase todos os blocos de 10 min da PED ficam em 12 e 13/11. A amostra é pequena e concentrada em dois dias.
  - Como a PED só manda bloco de 10 min quando chove, todos os blocos são molhados no pluviômetro. Aqui, "acerto" é POD.
- **Escolhido na primeira metade:** atraso **0 min**, 2 linhas ao sul e 6 colunas a oeste, com acerto 0,39. O candidato
  sem correção (0, 0, 0) dava 0,05.
- **Medida na segunda metade, uma vez:**

| Candidato | Blocos | Acerto | Razão de volume |
|---|---|---|---|
| Escolhido (0 min, +2, −6) | 33 | **0,06** | 0,02 |
| Sem correção (0, 0, 0) | 31 | 0,10 | 0,04 |

- **O atraso não é a causa.** O melhor acerto por atraso tem pico em 0 min (0,39) e cai dos dois lados: 0,22 em −10 min,
  0,28 em +10 min e 0,05 a 0,18 nos demais.
- **O deslocamento escolhido não se repete fora da metade em que foi escolhido.** Na segunda metade ele fica pior que a
  posição calculada. O deslocamento de 4 linhas do R1 e este de (+2, −6) também não concordam entre si.

## b. Conferência visual (`diagnostico_visual.json`; `figuras/`)

1. **Estações sobre a chuva:** a imagem com mais pixels ≥ 25 mm/h a até 30 km do Recife é a de 16/11 11h45, com 8 pixels.
   - Nenhuma estação tinha bloco de 10 min nesse horário.
   - O eco forte é uma faixa de pancadas no mar, cerca de 20 km a leste da costa (`estacoes_sobre_radar_202611161145.png`).
   - Não houve no arquivo um caso de chuva forte sobre a rede.
2. **Gravado × painel:**
   - **6 de 6** imagens recentes têm o SHA-256 igual ao do arquivo servido ao painel (`barramento2.apac.pe.gov.br`). O
     MAPi grava a mesma imagem que o painel mostra.
   - Sobre o contorno dos bairros, na extensão do painel (`gravado_x_painel_202611301025.png`), o cinza 200,200,200 cobre a
     terra e para perto da costa. Os ecos coloridos ficam no mar. É o desenho esperado de eco de solo em terra e pancadas
     sobre o oceano: a posição está certa em escala de alguns km, sem precisão de pixel.

## c. Chuva em cinza ou na máscara (`diagnostico_visual.json`)

| Pixel da estação nos 72 blocos de 10 min com pluviômetro ≥ 0,2 mm | Blocos | mm medidos |
|---|---|---|
| Transparente (radar sem eco) | **58** | 44,1 |
| Cor da legenda | 10 | 9,7 |
| Cinza 200,200,200 | 4 | 1,4 |
| Máscara fixa | 0 | 0 |

- **A máscara não apagou eco.** Ela ficou vazia: nenhum pixel aparece colorido em ≥ 90% das imagens mais limpas.
- **O cinza não esconde a chuva:** só 4 blocos.
- **A chuva medida cai, quase toda, em pixel sem eco.**

## Exploratório, depois de ver (`diagnostico_exploratorio.json`; não confirmatório)

| Pergunta | Molhados (10 min) | Secos (60 min, amostra) |
|---|---|---|
| CAPPI com eco no pixel da estação | 10 de 72 | 0 de 488 |
| CAPPI com eco a até 3 px (cerca de 2 km) | **42 de 72** | 1 de 488 |
| Acum1h com eco a até 3 px | 50 de 72 | 7 de 488 |

Com o máximo do raio de 3 px, em 92 blocos de 10 min (todos, sem o filtro da regra a):

| Leitura | Acerto | POD | Razão de volume |
|---|---|---|---|
| Pixel, tudo | 0,27 | 0,07 | 0,05 |
| Raio de 3 px, tudo | 0,62 | 0,51 | **0,83** |
| Raio de 3 px, segunda metade | 0,64 | 0,46 | 0,67 |

- O radar tem eco **perto** das estações quando chove, e quase nunca quando não chove.
- O valor da legenda tem a ordem de grandeza certa quando se olha a vizinhança: 0,67 a 0,83 do volume.
- A falha está na leitura pixel a pixel: são células pequenas, de 1 a 2 km, contra um pluviômetro pontual.

## Decisão pela regra (e)

- **O acerto na segunda metade é 0,06, abaixo de 0,7: o resultado é negativo.** O exploratório com raio de 2 km também fica
  abaixo de 0,7 (0,64).
- **Frase para a apresentação:** "a leitura da imagem do radar da APAC (legenda inferida e georreferência) não reproduz os
  pluviômetros".
- **Causas descartadas:**
  - atraso de hora (o melhor é 0 min);
  - arquivo diferente do painel (6 de 6 iguais);
  - máscara (vazia);
  - eco escondido em cinza (4 de 72);
  - legenda com erro de ordem de grandeza (na vizinhança de 2 km a razão de volume é 0,67 a 0,83; exploratório).
- **Causas não descartadas:**
  - posição fina, de 1 a 3 km;
  - célula pequena contra pluviômetro pontual;
  - amostra de 72 blocos em dois dias;
  - eco fraco abaixo da menor classe.
- **Sem GIF e sem bloco C.**
