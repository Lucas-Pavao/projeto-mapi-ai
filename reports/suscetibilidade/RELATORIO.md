# Suscetibilidade do lugar com muitos lugares (onda 19, etapa 3)

- Pré-registro: `projeto-mapi-api/docs/estudos/suscetibilidade/PRE-REGISTRO-SUSCETIBILIDADE.md`, commit `b4455f3`, gravado antes de geocodificar.
- Rodado em 2026-12-05: `python -m mapi_ai.replicavel.suscetibilidade` (`suscetibilidade.json`, `descritores.png`).

## Lugares

- **28 lugares citados** pela CTTU na imprensa, de 2022 a 2026: 33 de 36 itens geocodificados, depois juntados a 150 m.
  - Fonte de cada um: `projeto-mapi-api/docs/extratos/lugares-alagamento/`.
  - Conferência: o trecho "entre os números 2557 e 2857" da Av. Mascarenhas caiu exatamente no ponto do alinhamento de 21/11
    (−8,107134; −34,911454).
- **376 pontos de comparação** sorteados na malha do OSM, em 64 blocos de 2 km.
- Pela regra escrita antes (< 60 positivos), a etapa é **descritiva**: não há modelo de suscetibilidade treinado.
- **Ressalva:** "não estar na lista" não prova que não alaga. A lista da CTTU é de vias de trânsito, e a de vias pequenas
  fica de fora.

## Cada descritor sozinho (AUC, sentido que separa; IC95 por bootstrap de blocos de 2 km)

| Descritor | AUC | IC95 | AUC fora do bloco | Mediana citados | Mediana comparação |
|---|---|---|---|---|---|
| **HAND (m), menor = mais suscetível** | **0,775** | 0,707 a 0,835 | **0,775** | 1,16 | 2,23 |
| Rua menos preamar média (m), menor | 0,755 | 0,687 a 0,839 | 0,755 | 0,93 | 2,30 |
| log área a montante a 50 m, maior | 0,723 | 0,641 a 0,797 | 0,723 | 5,35 | 4,26 |
| Profundidade da depressão (m), maior | 0,685 | 0,610 a 0,776 | 0,685 | 0,13 | 0,04 |
| log área a 5 m, maior | 0,575 | 0,434 a 0,727 | 0,575 | 4,02 | 3,11 |
| Declividade a 50 m (%) | 0,511 | 0,384 a 0,607 | 0,338 | 3,64 | 3,67 |

Fonte: `suscetibilidade.json`.

## Leitura

1. **Onde a cidade alaga (no que a CTTU registra), o lugar é baixo em relação à drenagem.** O HAND separa melhor, e o
   intervalo fica todo acima de 0,5. A cota em relação à maré e a área que escoa vêm logo atrás. Os três dizem o mesmo:
   fundo de vale perto de canal.
2. **A declividade local não separa nada.** Numa planície, a inclinação a 50 m não diz se o lugar acumula água.
3. **Suscetibilidade dos 5 pontos** (percentil do HAND entre os 376 pontos de comparação, invertido):

   | Ponto | Suscetibilidade |
   |---|---|
   | Mascarenhas | 0,90 |
   | Ibura | 0,89 |
   | Derby | 0,85 |
   | CIn | 0,28 |
   | Jaboatão | 0,22 |

   Os três pontos com mais registro da Defesa Civil são os três mais suscetíveis pelo MDT, sem que o rótulo tenha sido usado
   aqui.
4. Pela regra, o HAND vira a entrada "lugar" da etapa 4.
