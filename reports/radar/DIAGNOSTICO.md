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
