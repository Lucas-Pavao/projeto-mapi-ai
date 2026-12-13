# Relatórios da ia, por estudo

Os scripts gravam e leem `reports/<nome>/`, por isso as pastas não mudam de lugar. Esta tabela junta cada relatório ao
seu estudo. O pré-registro e o README de 5 linhas (pergunta, regra, resultado, decisão) ficam na api, em
[`docs/estudos/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/README.md). Quais modelos estão no ar: README da ia, seção "Modelos".

| Estudo | Relatório | Pré-registro e README na api | Em uma linha |
|---|---|---|---|
| rain-v1 (no ar) | [`v4/rain/RELATORIO.md`](v4/rain/RELATORIO.md) | — | modelo de chuva servido |
| conferencia-semanal-rain | [`v4/rain/RELATORIO.md`](v4/rain/RELATORIO.md) | [`estudos/conferencia-semanal-rain/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/conferencia-semanal-rain/README.md) | regra de monitoramento do rain_v1 |
| cqr-rain-v1 | [`cqr/RELATORIO.md`](cqr/RELATORIO.md) | [`estudos/cqr-rain-v1/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/cqr-rain-v1/README.md) | q95 cobre na média, falha na chuva forte |
| perfil-chuva | [`perfil_chuva/RELATORIO.md`](perfil_chuva/RELATORIO.md) | [`estudos/perfil-chuva/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/perfil-chuva/README.md) | prever o pico de 10 min venceu |
| raio-rain | [`rain_raio/RELATORIO.md`](rain_raio/RELATORIO.md) | [`estudos/raio-rain/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/raio-rain/README.md) | a estação mais próxima venceu |
| rain-v3 | [`rain_v3/RELATORIO.md`](rain_v3/RELATORIO.md) | [`estudos/raio-rain/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/raio-rain/README.md) | rain_v1 com a estação mais próxima; em sombra |
| alerta-20min | [`rain_v1b/SIMULACAO.md`](rain_v1b/SIMULACAO.md) | — | o dado como chega (onda 10) |
| satelite-rain-v2 | [`v4/rain_v2/RELATORIO.md`](v4/rain_v2/RELATORIO.md) | [`estudos/satelite-rain-v2/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/satelite-rain-v2/README.md) | satélite não antecipa o aviso |
| rain-v2 (onda 20) | [`rain_v2/RELATORIO-FASE6.md`](rain_v2/RELATORIO-FASE6.md) | [`../PRE-REGISTRO-RAIN-V2.md`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/PRE-REGISTRO-RAIN-V2.md) | em construção |
| radar-r1 | [`radar/DIAGNOSTICO.md`](radar/DIAGNOSTICO.md) | [`estudos/radar-r1/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/radar-r1/README.md) | diagnóstico da leitura do radar |
| radar-r1 | [`radar/CONFERENCIA.md`](radar/CONFERENCIA.md) | [`estudos/radar-r1/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/radar-r1/README.md) | conferência da legenda contra pluviômetros |
| dia-de-risco | [`day_risk/RELATORIO.md`](day_risk/RELATORIO.md) | [`estudos/dia-de-risco/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/dia-de-risco/README.md) | não vence a climatologia |
| alerta-regressao | [`RELATORIO-REGRESSAO.md`](RELATORIO-REGRESSAO.md) | — | alerta por regressão + física (onda 13) |
| alerta-regressao | [`baseline_regressao.md`](baseline_regressao.md) | — | linha de base da onda 13 |
| fatores-mare-limpeza | [`fatores/RELATORIO.md`](fatores/RELATORIO.md) | [`estudos/entupimento-156/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/entupimento-156/README.md) | efeito de maré e limpeza em 5 anos |
| capacidade-galeria | [`calibracao/RELATORIO.md`](calibracao/RELATORIO.md) | [`estudos/capacidade-galeria/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/capacidade-galeria/README.md) | nenhum κ adotado |
| reconstrucao-5-anos | [`reconstrucao/RELATORIO.md`](reconstrucao/RELATORIO.md) | [`estudos/capacidade-galeria/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/capacidade-galeria/README.md) | quantos alertas em 5 anos |
| indice-caixa-branca | [`indice/RELATORIO.md`](indice/RELATORIO.md) | [`estudos/indice-caixa-branca/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/indice-caixa-branca/README.md) | a regra de 6 h não perdeu |
| fisica-canais | [`fase13/RELATORIO.md`](fase13/RELATORIO.md) | [`estudos/fisica-canais/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/fisica-canais/README.md) | regras por ponto; em sombra |
| balde-generico | [`generico/RELATORIO.md`](generico/RELATORIO.md) | [`estudos/balde-generico/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/balde-generico/README.md) | não passa |
| validacao-2027 | [`fase15/checagem_ibura.md`](fase15/checagem_ibura.md) | [`estudos/validacao-2027/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/validacao-2027/README.md) | checagem do portão em Ibura |
| validacao-2027 | [`fase15/checagem_mascarenhas.md`](fase15/checagem_mascarenhas.md) | [`estudos/validacao-2027/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/validacao-2027/README.md) | checagem em Mascarenhas |
| ibura-v0 | [`ibura_v0/RELATORIO.md`](ibura_v0/RELATORIO.md) | [`estudos/ibura-v0/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/ibura-v0/README.md) | a maré prevista não melhora o aviso |
| suscetibilidade | [`suscetibilidade/RELATORIO.md`](suscetibilidade/RELATORIO.md) | [`estudos/suscetibilidade/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/suscetibilidade/README.md) | descritivo; vence o HAND |
| modelo-replicavel | [`replicavel/RELATORIO.md`](replicavel/RELATORIO.md) | [`estudos/modelo-replicavel/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/modelo-replicavel/README.md) | negativo: 2 de 4 pontos |
| histórico: v3 | [`v3/RELATORIO.md`](v3/RELATORIO.md) | — | classificador com rótulo sintético; fora do serviço |
| histórico: v4 | [`v4/RELATORIO.md`](v4/RELATORIO.md) | — | rótulo pelo balde; fora do serviço |
| histórico: IN1165 | [`synthetic_ground_truth.md`](synthetic_ground_truth.md) | — | fórmula do rótulo sintético |

Outras saídas sem `.md` (JSON, CSV, figuras) ficam ao lado de cada relatório. `qc_pluviometros/` só tem JSON; o
relatório do QC está na api: [`estudos/qc-pluviometros/`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/estudos/qc-pluviometros/README.md).
