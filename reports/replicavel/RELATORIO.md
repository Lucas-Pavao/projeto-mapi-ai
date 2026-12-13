# Modelo replicável gatilho × lugar × saída: teste de deixar um ponto de fora (onda 19, etapas 4 e 5)

- Pré-registro: `projeto-mapi-api/docs/estudos/modelo-replicavel/PRE-REGISTRO-MODELO-REPLICAVEL.md`, commit `e8952b7`, gravado antes de treinar e
  antes do resultado da etapa 3.
- Rodado em 2026-12-05: `python -m mapi_ai.replicavel.run`.
  - Saídas: `replicavel.json` e `dataset_replicavel.csv` (SHA-256 `da356c92…`); artefato em `models/replicavel/`.
- **Natureza:** os 18 dias da Defesa Civil já tinham sido olhados. Isto é teste de **transferência entre pontos**, não a
  validação de 2027.

## Dados e modelo

- 4.715 ponto-dias, 38 positivos: Ibura 11, Mascarenhas 11, Derby 10, CIn 6, Jaboatão 0.
- **Entradas:**
  - chuva de 6 h (estação mais próxima);
  - suscetibilidade do lugar: percentil do HAND (etapa 3); Ibura 0,89, Mascarenhas 0,90, Derby 0,85, CIn 0,28, Jaboatão 0,22;
  - saída: maré máxima prevista nas 6 h seguintes menos a cota da rua no NR, cortada em −2 m. Média por ponto: Ibura −0,19 m,
    Mascarenhas −1,05 m, Derby −1,31 m, CIn e Jaboatão −2 m ("sem saída para o mar").
- **Modelo final** (os 5 pontos, τ = 1):
  - logit = −6,20 + 0,61·(chuva_6h/10) + 0,26·(chuva_6h/10)·(susc − 0,5) − 0,13·saída;
  - interceptos dos pontos: Ibura +0,53, Mascarenhas +0,48, Derby +0,19, CIn +0,04, Jaboatão −1,31.
  - Fonte: `replicavel.json`, `modelo_final`.

## Deixar um ponto de fora (τ = 1; limiar que marca a mesma fração da regra no treino)

O ponto de fora é previsto só com a parte comum e a ficha dele. As ocorrências a ≤ 2 km dele saem do treino.

| Ponto | Positivos | Modelo: Peirce · POD · FAR · falsos/ponto-mês | Regra 6 h ≥ 25 mm | R60 | Diferença de Peirce (modelo − regra) [IC95] | Passa? |
|---|---|---|---|---|---|---|
| **Ibura** | 11 | **0,702** · 0,73 · 0,75 · **0,75** | 0,681 · 0,73 · 0,85 · 1,38 | 0,167 · 0,18 · 0,88 · 0,44 | **+0,021** [+0,013; +0,030] | sim |
| Mascarenhas | 11 | 0,697 · 0,73 · 0,78 · 0,91 | 0,695 · 0,73 · 0,80 · 0,98 | 0,264 · 0,27 · 0,73 · 0,25 | +0,002 [0,000; +0,005] | sim |
| Derby | 10 | 0,858 · 0,90 · 0,82 · 1,25 | 0,864 · 0,90 · 0,80 · 1,10 | 0,088 · 0,10 · 0,92 · 0,37 | −0,005 [−0,010; −0,001] | não |
| CIn | 6 | **0,000** · 0 · — · 0,00 | 0,941 · 1,00 · 0,91 · 1,78 | 0,152 · 0,17 · 0,93 · 0,44 | **−0,941** [−0,956; −0,927] | não |
| Jaboatão | 0 | — · — · 1,00 · 2,05 | — · — · 1,00 · 1,90 | — · — · 1,00 · 0,46 | — | sim (falsos ≤ 1,5 × regra) |

- **Critério escrito antes:** pelo menos 3 dos 4 pontos com rótulo. Passaram 2 (Ibura e Mascarenhas). **Resultado negativo.**
  O modelo não vai à sombra, e a etapa 6 (rota de sombra, migração e tela) **não foi feita**, pela regra.
- **Sensibilidade do prior do intercepto:** com τ = 0,5, não passa; com τ = 2, passaria. Mas o τ do pré-registro é 1. A
  sensibilidade fica registrada e não muda o resultado.
- **EBM** (mesmas 3 entradas, sem efeito por ponto):
  - Ibura: Peirce 0,93 com 2,0 falsos por ponto-mês;
  - Mascarenhas: 0,95 com 1,6;
  - Derby: 0,85;
  - CIn: 0,49;
  - Jaboatão: 1,40 falsos por ponto-mês.
  - Ele marca mais que a regra e passa do teto de falsos em Ibura e Mascarenhas.

## Leitura, ponto a ponto (Ibura primeiro)

- **Ibura:** é onde o modelo mais ajuda. Com o mesmo POD da regra (8 de 11), ele corta os alarmes falsos quase pela metade
  (0,75 contra 1,38 por ponto-mês). O lugar suscetível (HAND baixo) e a maré perto da rua (saída −0,19 m) fazem a mesma chuva
  pesar mais ali, e com isso o limiar pode subir sem perder acerto.
- **Mascarenhas:** empata com a regra, com um pouco menos de falsos.
- **Derby:** empata na prática (−0,005); o IC fica abaixo de 0 por pouco. Os falsos sobem de 1,10 para 1,25.
- **CIn:** é onde o modelo falha. O HAND do CIn é alto (3,77 m), a suscetibilidade fica em 0,28, e a interação tira peso da
  chuva. Sem o intercepto próprio (ponto novo), o modelo não alerta nunca, e os 6 dias com registro são perdidos.
  - Os alagamentos registrados perto do CIn (BR-101, campus) não seguem o padrão "fundo de vale perto de canal" que a lista da
    CTTU ensinou.
  - Isso aponta uma limitação da etapa 3: a lista é de grandes vias da planície, e o CIn está em outro tipo de lugar.
- **Jaboatão:** sem rótulo. Marca 2,05 falsos por ponto-mês contra 1,90 da regra, dentro do teto.

## O que isto diz para a dissertação

1. A receita é replicável **no tipo de lugar que a etapa 3 conhece** (planície baixa perto de canal). Ali, ficha mais maré
   melhoram ou igualam a regra só de chuva, sem nenhum ajuste por ponto.
2. Fora desse tipo (CIn), a ficha empurra o modelo na direção errada. Um ponto novo diferente dos lugares da lista não pode
   receber o modelo sem conferência.
3. A regra de 6 h continua sendo a linha de base difícil de bater. A R60 (candidata de 2027) fica muito abaixo das duas neste
   rótulo diário: Peirce de 0,09 a 0,26.
4. **Próximo passo, se houver nova rodada pré-registrada:** uma lista de lugares que cubra campus e vias pequenas, ou o
   intercepto por tipo de lugar em vez de por ponto. Não feito aqui.
