# rain_v2: treino e avaliação fora do bloco (sem o teste)

- Pré-registro: projeto-mapi-api/docs/PRE-REGISTRO-RAIN-V2.md (api f94f81f), com as mudanças da seção 7.
- Rodada: 14/12/2026, no computador do Lucas, commit 6f870d2. O treino levou 123 s.
- IFS: `data/rain_v2/ifs_single_run.csv.gz`, com 298.240 linhas e sha256 `2b3d1d87…3a74`.
- Fonte dos números: `reports/rain_v2/bases.json`. O IC 95% vem de bootstrap em blocos de dia.
- **Isto não é o veredito.** O veredito sai do teste de 2026, que não foi aberto.
- No treino, as previsões do rain_v2 vêm de modelos que não viram aquele bloco. A climatologia, porém, é ajustada no
  próprio treino, o que a favorece.

## Treino (14/03/2024 a 30/09/2025; 33 eventos de 10 mm/h)

| Janela | Pinball do rain_v2 | Ganho sobre a persistência (IC) | Cobertura P10–P90 com chuva | Cobertura em ≥ 10 mm/h | BSS 10 mm/h (IC) | BSS 10 mm/h do IFS |
|---|---:|---:|---:|---:|---:|---:|
| 0–1 h | 0,088 | 0,35 (0,31 a 0,38) | 0,63 | 0,02 | 0,015 (−0,006 a 0,033) | −0,029 |
| 1–2 h | 0,104 | 0,34 (0,30 a 0,37) | 0,61 | 0,00 | −0,010 (−0,023 a 0,006) | −0,043 |
| 2–3 h | 0,108 | 0,35 (0,31 a 0,38) | 0,62 | 0,00 | −0,015 (−0,024 a −0,003) | −0,043 |
| 3–4 h | 0,110 | 0,37 (0,33 a 0,40) | 0,61 | 0,00 | −0,015 (−0,024 a −0,002) | −0,043 |

Pinball das bases no treino:
- persistência: 0,135 a 0,172;
- climatologia: 0,119;
- IFS bruto: 0,172 a 0,173.

Janela 0–1 h, aviso de 10 mm/h:
- O rain_v2 avisa 20 dos 33 eventos, com antecedência mediana de **0 min**. A persistência avisa 25, também com mediana
  de 0 min.
- Tabela do rain_v2: 34 acertos, 277 falsos e 195 perdidos. SEDI 0,50, contra 0,51 da persistência.
- O rain_v3 não prevê 10 mm/h, então essa comparação não existe. No P50 da janela 0–1 h, nas horas cheias, o rain_v3
  fica em 0,111 e o rain_v2 em 0,113.

## Conferência (out–dez/2025; nenhum evento de 10 mm/h)

- Pinball do rain_v2: 0,028 a 0,032.
- Climatologia: 0,028 a 0,030. Empatam.
- Persistência: 0,038 a 0,040.
- IFS: 0,063 a 0,069.

## Leitura provisória pelos critérios do pré-registro

| Critério | Situação no treino (fora do bloco) |
|---|---|
| Ganho de pinball sobre a persistência, IC > 0 | passa nas 4 janelas |
| Cobertura de 80% ± 5% nas linhas com chuva | **falha**: 0,61 a 0,63 |
| Cobertura ≥ 60% em ≥ 10 mm/h | **falha**: 0,00 a 0,02 |
| 0–1 h: antecedência mediana ≥ 30 min em 10 mm/h | **falha**: 0 min |
| 1–2 h: BSS > 0 em 10 mm/h, IC > 0 | **falha**: −0,010 |
| 2–4 h: BSS > 0 e melhor que o IFS | **falha** no BSS > 0. O rain_v2 é melhor que o IFS, mas os dois ficam abaixo de 0 |

O rain_v2 erra menos que as bases na quantidade de chuva típica. Mas a faixa P10–P90 é estreita demais quando chove, e
ele não avisa chuva de 10 mm/h antes de ela começar. Pela regra de desempate, se o teste repetir isto, cada janela
publica a melhor base.
