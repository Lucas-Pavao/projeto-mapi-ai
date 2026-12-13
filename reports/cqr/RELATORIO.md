# CQR do rain_v1: a garantia é na média (onda 16, Fase 9.3)

- Data: 2026-11-28 · Pré-registro: `projeto-mapi-api/docs/estudos/cqr-rain-v1/PRE-REGISTRO-CQR-RAIN-V1.md` (commit 4db67a0 da api, antes de rodar)
- Código: `mapi_ai/rain/cqr.py` · Números: `reports/cqr/cqr.json` · Comando: `python -m mapi_ai.rain.cqr`
- Calibração: validação do rain_v1 (282 mil linhas); teste: 329 mil linhas, 458 dias. IC 95% por bootstrap de bloco de dia.

**O ajuste conforme não muda nada (Q ≈ 0 mm em todos os prazos), porque o q95 já cobre mais de 95% na média. A falha
aparece quando chove: com chuva já caindo no ponto, o q95 cobre 93% a 94%; nas horas em que a chuva forte de fato veio,
cobre 19% a 41%.**

## Cobertura do q95 no teste (original = ajustado, porque Q ≈ 0)

| Recorte | 1 h (gb_rede) | 3 h (gb_rede_om) | 6 h (gb_rede_om) |
|---|---|---|---|
| Todas as linhas | 96,4% (96,1 a 96,6) | 97,1% (96,8 a 97,5) | 97,0% (96,5 a 97,4) |
| Já chove no ponto (≥ 5,03 mm em 60 min; 5.474 linhas, 168 dias) | 93,6% (91,9 a 95,1) | 94,0% (91,2 a 96,4) | 93,2% (86,5 a 97,4) |
| Já chove forte no ponto (≥ 25,15 mm em 60 min; 163 linhas, 15 dias) | 92,0% (82,5 a 96,8) | 93,9% (88,7 a 97,9) | 97,6% (94,6 a 100) |
| Diagnóstico: a chuva forte veio depois (≥ 25,15 mm no prazo) | 19,0% (4,8 a 29,2; 163 linhas) | 40,8% (26,7 a 50,2; 1.217) | 40,1% (32,4 a 47,6; 3.421) |

Fonte: `reports/cqr/cqr.json`. O q80 segue o mesmo padrão (88,1% a 89,7% no geral, 73,6% a 81,6% com chuva forte já
caindo; mesmo arquivo).

## O que isso quer dizer

- **Por que Q ≈ 0:** mais de 95% das linhas de calibração são secas com previsão zero; o escore y − q é zero nelas, e o
  quantil de 95% dos escores cai em zero. O CQR marginal só corrige quando a cobertura média está abaixo da meta, e ela não
  está.
- **Quando chove, a faixa clara fica um pouco curta** (93% a 94% em vez de 95%), com IC que às vezes encosta em 95%.
- **O recorte de diagnóstico** condiciona no que aconteceu depois: por construção, a cobertura ali é baixa. Ele mostra o
  tamanho do problema: quando a chuva forte vem, ela passa do q95 em 6 de cada 10 vezes (3 e 6 h) ou em 8 de cada 10 (1 h).
- A frase da tela ("em 19 de cada 20 casos parecidos, a chuva ficou abaixo da faixa clara", Fase 8.3) vale na média.
  Com chuva já caindo, o número honesto é perto de 19 em 20 (93% a 94%); para chuva forte que ainda vai cair, a faixa clara
  não protege.

## O que muda

Nada no serviço nesta onda (pré-registro, seção 5). Entra no pré-registro da validação de 2027 como limitação declarada, e
fica como proposta para depois dela: CQR condicionado ao regime (Mondrian, calibrando em separado "já chove" e "seco"), que
**não foi rodado** porque não estava pré-registrado.

## Limitações

- Linhas de 10 min dos 5 pontos são muito dependentes; a garantia de amostra finita do CQR supõe trocabilidade. O IC usa
  bloco de dia para não exagerar a precisão.
- "Já chove forte" tem só 163 linhas em 15 dias no teste: IC largo.
- Dados: DADOS DA REDE OBSERVACIONAL DO CEMADEN/MCTIC.
