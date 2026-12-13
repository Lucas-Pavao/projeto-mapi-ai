# rain_v2, fase 6: rótulos, bases e métricas (Ibura)

Plano do rain_v2 de 12/12/2026, fase 6. As regras estão no ADR 0049 do projeto-mapi-api. O teste (2026) não foi montado
nem lido: `mapi_ai.rain_v2.rotulos.linhas` recusa o bloco.

Para refazer:

```bash
python -m mapi_ai.rain_v2.rotulos         # data/rain_v2/rotulos_AV_RECIFE_IBURA.csv.gz
python -m mapi_ai.rain_v2.avaliar_bases   # reports/rain_v2/bases.json
python -m pytest tests/test_rain_v2_fase6.py
```

Entradas: `data/rain/ped_10min.csv.gz` e `data/qc_pluviometros/flags.csv.gz`, com os sha256 impressos pelo
`rotulos`. O IFS entra quando `scripts/rain_v2_extrair_previsoes.sh` rodar no mapi-db.

## 1. Rótulos

São 81.481 emissões no treino (14/03/2024 a 30/09/2025) e 13.225 na calibração (01/10 a 31/12/2025), a cada 10 min.
A emissão cuja janela de 4 h atravessa um corte fica de fora. O alvo é válido em 91,3% das linhas.

Eventos na janela 0–1 h, agrupados a 6 h (fonte: `metricas.eventos` sobre o arquivo de rótulos):

| Limiar | Treino | Calibração |
|---|---:|---:|
| 5,4 mm em 10 min | 25 | 2 |
| 10 mm/h | 33 | 0 |
| 25,15 mm em 60 min | 2 (06/05/2024 e 28/01/2025) | 0 |

Achados:
- **A calibração cai na estação seca.** Ela tem 0 eventos de 10 mm/h e de chuva forte. Dezembro de 2025 tem alvo válido em
  só 14% das horas, e dezembro de 2024 em 0%.
- **A estação do alvo muda ao longo do treino.** Em 2024 o alvo vem quase todo de Areias (0,7 km). Em 2025 vem de
  Imbiribeira (2,1 km), porque o QC tira Areias. O alvo não é a mesma série nos dois anos.
- **Na estação chuvosa de 2025 (abril a setembro) há só 5 eventos de 10 mm/h**, contra 28 de março/2024 a março/2025.
- **A cobertura P10–P90 é dominada pelas horas secas.** A climatologia cobre 92% no treino porque y = 0 e P10 = 0 na maior
  parte das linhas. O critério "80% ± 5%" mede pouco assim.

## 2. Bases

Fonte das tabelas: `reports/rain_v2/bases.json`. O IC 95% vem de bootstrap em blocos de dia, com 1.000 reamostras.

### Treino (climatologia dentro da amostra, otimista)

| Base | Janela | Pinball médio (IC 95%) | Ganho sobre a persistência (IC 95%) | Cobertura P10–P90 | BSS 5,4 mm/10 min (IC 95%) |
|---|---|---:|---:|---:|---:|
| persistência | 0–1 h | 0,135 (0,116 a 0,155) | — | 0,789 | −0,488 (−0,738 a −0,257) |
| persistência | 1–2 h | 0,157 (0,135 a 0,181) | — | 0,778 | −0,577 (−0,788 a −0,374) |
| persistência | 2–3 h | 0,166 (0,143 a 0,191) | — | 0,771 | −0,633 (−0,853 a −0,410) |
| persistência | 3–4 h | 0,172 (0,148 a 0,199) | — | 0,765 | −0,633 (−0,830 a −0,403) |
| climatologia | 0–1 h | 0,119 (0,100 a 0,139) | 0,119 (0,030 a 0,196) | 0,923 | 0 (referência) |
| climatologia | 3–4 h | 0,119 (0,100 a 0,140) | 0,310 (0,250 a 0,364) | 0,923 | 0 (referência) |
| rain_v3, hora cheia | 0–1 h | P50: 0,111 (0,093 a 0,129) | — | — | — |

### Calibração (fora da amostra para todas)

| Base | Janela | Pinball médio (IC 95%) | Ganho sobre a persistência (IC 95%) | Cobertura P10–P90 |
|---|---|---:|---:|---:|
| persistência | 0–1 h | 0,038 (0,020 a 0,061) | — | 0,914 |
| climatologia | 0–1 h | 0,028 (0,013 a 0,046) | 0,264 (0,152 a 0,370) | 0,944 |
| climatologia | 3–4 h | 0,030 (0,017 a 0,047) | 0,233 (0,144 a 0,329) | 0,944 |
| rain_v3, hora cheia | 0–1 h | P50: 0,033 (0,015 a 0,056) | — | — |

Chuva forte na janela 0–1 h, no treino: a persistência avisa 1 dos 2 eventos, com antecedência de 0 min. A climatologia
e o rain_v3 não avisam nenhum. Com 2 eventos, isso não sustenta comparação.

## 3. O que falta

- O IFS bruto (Single Runs, V57) e os modelos da V42 precisam da extração do banco. A carga das rodadas avulsas ainda
  está rodando (PR #112 da api). Os modelos da V42 só têm rodadas desde 11/2026, fora do treino e da calibração.
- A persistência supõe que a leitura da PED de t já tinha chegado em t. O arquivo não tem o instante de chegada, e isso
  favorece a base.
