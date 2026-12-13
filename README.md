# MAPI AI - Inteligência Artificial e Predição 🧠🌊

O **MAPI AI** é o componente de inteligência do ecossistema MAPI, responsável pela análise avançada de séries temporais e predição de riscos de inundação urbana em tempo real.

> **O que o serviço serve de fato (conferido no código em 21/11/2026).**
> - `POST /v1/predict/flood` foi **removida em 21/11** (commit `864ba40`, decisão de 20/11). Ela servia a **`logreg_v3`** (regressão logística, horizonte de 6 h), treinada com **rótulo sintético** (`NOT_VALIDATED`); o `xgb_v2` só respondia se a v3 não carregasse, e a **LSTM nunca era alcançada**. Os artefatos e relatórios ficam no git e em `reports/`.
> - `POST /v1/forecast/rain` serve o **`rain_v1`**: previsão da chuva **medida** (quantis em 1, 3 e 6 h), validada em `reports/v4/rain/RELATORIO.md`.
> - `POST /v1/flood/forecast` (novo, `mapi_ai/flood/`): **alerta de alagamento por regressão + física**. Chuva prevista pelo `rain_v1` → balde M1a a 10 min → `ALERTA` se a lâmina provável (q50) chega a 15 cm, `ATENCAO` se só a pessimista (q95), `SEM_ALERTA` ou `SEM_DADO` com motivo. Nenhum modelo treinado com rótulo de alagamento. **Experimental**: na validação (Etapa 2) o alerta nunca disparou em 5 anos; ver `reports/RELATORIO-REGRESSAO.md`.
> - `POST /v1/bucket/point10` e `POST /v1/simulate/bucket`: balde M1a (físico, sem treino).
> - `GET /health`: `rain_model_version`, `bucket_version`, `flood_version` e `code_version` (o commit: variável do build ou, rodando local, `git rev-parse HEAD`).
>
> As seções abaixo que descrevem XGBoost e LSTM como "modelo do serviço" contam a história do projeto e ficam para a dissertação.

## Modelos: o que existe e o que está no ar

Conferido em 2026-12-13 no `mapi_ai/app.py` e no `PROGRESSO.md` da api. A lista de todos os estudos, com o relatório de
cada um, está em [`reports/README.md`](reports/README.md). Como as peças se juntam: [`COMO-FUNCIONA.md`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/COMO-FUNCIONA.md).

| Modelo | O que faz | Situação | Relatório |
|---|---|---|---|
| `rain_v1` | chuva medida no ponto em 1, 3 e 6 h (q50, q80, q95) | **no ar**: `POST /v1/forecast/rain` | [`reports/v4/rain/RELATORIO.md`](reports/v4/rain/RELATORIO.md) |
| Balde M1a a 10 min | lâmina na rua a partir da chuva medida e prevista | **no ar**: `POST /v1/bucket/point10` e dentro do alerta | [`sistema/PARAMETROS-MODELO-FISICO.md`](https://github.com/Lucas-Pavao/projeto-mapi-api/blob/main/docs/sistema/PARAMETROS-MODELO-FISICO.md) |
| Alerta único (`mapi_ai/flood`) | `rain_v1` → balde → ALERTA, ATENÇÃO, SEM ALERTA ou SEM DADO | **no ar em modo sombra** (só o ADMIN vê): `POST /v1/flood/forecast` | [`reports/RELATORIO-REGRESSAO.md`](reports/RELATORIO-REGRESSAO.md), [`reports/fase13/RELATORIO.md`](reports/fase13/RELATORIO.md) |
| Balde M1a horário | simulação ilustrativa, não é previsão | no ar: `POST /v1/simulate/bucket` | ADR 0014 da api |
| `rain_v3` | `rain_v1` com a estação mais próxima | em sombra, ao lado do `rain_v1` | [`reports/rain_v3/RELATORIO.md`](reports/rain_v3/RELATORIO.md) |
| `rain_v2` (onda 20) | chuva de 0 a 4 h em Ibura | em construção (fase 6) | [`reports/rain_v2/RELATORIO-FASE6.md`](reports/rain_v2/RELATORIO-FASE6.md) |
| `rain_v1b` | `rain_v1` com o dado como chega | só estudo | [`reports/rain_v1b/SIMULACAO.md`](reports/rain_v1b/SIMULACAO.md) |
| `logreg_v3`, `xgb_v2`, XGBoost legado, LSTM | classificadores de alagamento | **fora do serviço desde 21/11**: rótulo sintético | [`reports/v3/RELATORIO.md`](reports/v3/RELATORIO.md), [`reports/v4/RELATORIO.md`](reports/v4/RELATORIO.md), seção IN1165 abaixo |
| Modelo replicável | gatilho × lugar × saída | rejeitado (2 de 4 pontos) | [`reports/replicavel/RELATORIO.md`](reports/replicavel/RELATORIO.md) |

O guia didático antigo (`GUIA-DO-PROJETO-IA.md`) foi para [`docs/arquivo/`](docs/arquivo/): ele explica o XGBoost e a
LSTM como modelos do serviço, o que deixou de valer em 21/11.

## 🌐 Ecossistema MAPI

Este projeto atua como um **microserviço especializado de inferência síncrona**:

```text
  [ Agências: APAC, ANA, Cemaden, TabuaMare, Open-Meteo, CKAN Recife ]
        │   (coleta por jobs agendados na própria API)
        ▼
  [  MAPI API  ] (Java 21 / Spring Boot / TimescaleDB) 🌊🚀
        │ ▲
        │ │ (Dados em Tempo Real via HTTP POST / Resposta com Probabilidade e Risco)
        ▼ │ <-- (Este Serviço interage aqui de forma síncrona)
  [  MAPI AI  ] (Python / FastAPI / rain_v1 + balde M1a) 🧠
        │
        │ (Consumo da REST API e Exibição Geoespacial)
        ▼
  [ MAPI Front ] (React 19 / MapLibre GL) 💻✨
```

### Interdependência de Fluxo:

1. **Fase de Treinamento (Batch):** O MAPI AI conecta-se ao banco de dados do MAPI API para ler dados históricos consolidados.
2. **Fase de Inferência (Tempo Real):** O MAPI API envia um HTTP POST para o MAPI AI com o estado atual dos sensores. O serviço calcula a predição e retorna o nível de risco imediatamente.

### Componentes do Ecossistema

> O antigo MAPI Edge (Python/MQTT, repositório projeto-mapi-sensores) foi descontinuado; a coleta agora é feita pela MAPI API.

Para o funcionamento completo, o MAPI é dividido em três componentes principais:
- **[MAPI AI](https://github.com/Lucas-Pavao/projeto-mapi-ai) (Este Repositório):** Microserviço de inferência para predição de riscos de inundação.
- **[MAPI API](https://github.com/Lucas-Pavao/projeto-mapi-api) (Backend):** Orquestrador central: coleta agendada das agências (APAC, ANA, Cemaden, TabuaMare, Open-Meteo, CKAN), persistência temporal em TimescaleDB e REST.
- **[MAPI Front](https://github.com/Lucas-Pavao/projeto-mapi-front) (Dashboard):** Interface geoespacial para monitoramento e alertas em tempo real.

## 🛠️ Tecnologias Escolhidas

| Categoria | Tecnologia | Justificativa Técnica |
| :--- | :--- | :--- |
| **Linguagem** | Python 3.10+ | Padrão para ciência de dados e frameworks estáveis de ML. |
| **Framework API** | FastAPI | Alta performance assíncrona e tipagem com Pydantic. |
| **Machine Learning** | XGBoost, TensorFlow (LSTM), Scikit-learn | Gradient Boosting para dados tabulares rápidos e LSTM para memória temporal. |
| **Manipulação de Dados** | Pandas, NumPy, Geopandas | Tratamento de DataFrames e cálculos de proximidade geométrica. |
| **Containerização** | Docker | Isolamento completo das dependências nativas C++ de ML. |

## 📂 Estrutura de Pastas

```text
.
├── Dockerfile                  # Definição do container de runtime
├── main.py                     # Entrypoint (CLI para treino e serviço)
├── mapi_ai/                    # Código-fonte do módulo
│   ├── app.py                  # Definição dos endpoints FastAPI
│   ├── config.py               # Configurações e variáveis de ambiente
│   ├── data_engineering.py     # Pipeline de ETL e extração do banco
│   ├── feature_engineering.py  # Transformações e criação de features
│   ├── models.py               # Arquiteturas dos modelos (LSTM/XGB)
│   └── trainer.py              # Orquestrador do treinamento
├── models/                     # Artefatos binários dos modelos (.joblib, .h5)
└── requirements.txt            # Dependências Python
```

## 🔄 Comunicação entre Sistemas e Fluxo de Dados

- **Treinamento:** Executa o ETL em `data_engineering.py`, puxando as séries históricas do PostgreSQL da API Central (TimescaleDB).
- **Inferência:** a API chama `POST /v1/forecast/rain` (chuva prevista) e `POST /v1/flood/forecast` (alerta por regressão: `ALERTA`, `ATENCAO`, `SEM_ALERTA`, `SEM_DADO`). A rota antiga `POST /v1/predict/flood` (`logreg_v3`) saiu em 21/11.

## 🚀 Como Rodar a Aplicação

### 1. Configuração do Ambiente
Crie um arquivo `.env` baseado nas variáveis lidas em `mapi_ai/config.py`:
```bash
DB_HOST=localhost
DB_PORT=5432
DB_NAME=mapi_db
DB_USER=postgres
DB_PASS=postgres
```

### 2. Instalação Local
```bash
# Criar ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/macOS

# Instalar dependências
pip install -r requirements.txt
```

### 3. Execução
O projeto possui dois modos de operação via `main.py`:

**Modo de Treinamento:**
```bash
python main.py --mode train
```

**Modo de Serviço (API):**
```bash
python main.py --mode serve
```

### 4. Docker Compose (Ecossistema Completo)
Para rodar todo o ecossistema MAPI (API, AI e Front) de forma orquestrada, utilize o Docker Compose centralizado no repositório da API. Este método garante que todas as dependências de rede e banco de dados sejam configuradas automaticamente.

- **Guia de Orquestração:** [MAPI API - Docker Compose Context](https://github.com/Lucas-Pavao/projeto-mapi-api)

## 🔌 Endpoints Principais

- `GET /health`: Diagnóstico de saúde do modelo e status de carregamento.
- `POST /v1/flood/forecast`: alerta de alagamento por regressão (experimental). Entrada: `latitude`, `longitude`, `readings` (as mesmas de `/v1/forecast/rain`), `rain_10min_mm` (chuva medida do ponto a cada 10 min, `null` = lacuna), `point` (terreno, como em `/v1/bucket/point10`), `terrain_status` (`OK`, `SEM_TERRENO`, `EM_REVISAO`). Saída: `level`, `worst_horizon_hours`, `horizons[]` (lâmina q50 e q95 em cm, chuva q50 e q95, validade), `h_now_cm`, `reason` quando `SEM_DADO`, `explanation` (SHAP local do rain_v1, contrafactual, sensibilidade, decomposição do balde a cada 10 min), versões, commit e atribuição.
- `POST /v1/predict/flood`: removida em 21/11 (era a `logreg_v3`, rótulo sintético).
- `POST /v1/simulate/bucket`: simulação ilustrativa (não é previsão) do balde M1a, que chama `avaliacao/balde.py` sem cópia da fórmula (ADR 0014 do backend). Sem maré, sem escrita em disco/banco.
  - Entrada: `P_mm_h` (1 a 72 valores horários, finitos, >= 0); `point` (`slug`, `area_m2` no `snap_m` padrão, `z_curva_m` estritamente crescente, `v_curva_m3` não decrescente e do mesmo tamanho, `rua_rel_m`); `params` opcional só com `f` em {0, 0.2, 0.4, 0.6, 0.8, 1.0} e `curve_scale` em [0.7, 1.3]. `C`, `iT_mm_h`, `hcrit_mm` e `snap_m` são fixos em `Params`; enviar qualquer um deles ou valor fora da faixa devolve 422.
  - Saída: `h_mm[]`, `n_fora_da_curva`, `hmax_mm`, `t_cross_h` (índice da primeira hora com `h >= hcrit_mm`, ou `null`), `params_usados`, `model = "M1a"`, `illustrative = true`.

**Exemplo de Payload de Entrada:**
```json
{
  "station_id": "ANA-12345",
  "lat": -8.05,
  "lon": -34.90,
  "current_rainfall": 12.5,
  "rainfall_3h_accumulated": 45.0,
  "rainfall_6h_accumulated": 60.0,
  "rainfall_12h_accumulated": 80.0,
  "rainfall_24h_accumulated": 100.0,
  "tide_level": 2.1,
  "timestamp": "2026-06-05T14:30:00Z"
}
```

## 📄 Licença

Este projeto está sob a licença **MIT**.


## Projeto final IN1165 (Advanced ML & Explainable AI, CIn/UFPE)

> **DADOS SINTÉTICOS — experimento controlado.** As features são horas reais; o rótulo é gerado por fórmula conhecida
> (`reports/synthetic_ground_truth.md`), porque não há registro real de alagamento suficiente. DADOS DA REDE
> OBSERVACIONAL DO CEMADEN/MCTIC.

### Reproduzir

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/in1165_projeto_final.ipynb   # ou "Run All" no Jupyter
```

Passo a passo, sem notebook:

```bash
python -m mapi_ai.build_labels          # rótulo real: 0 positivos a 500 m -> Plano B
python -m mapi_ai.synthetic             # dataset sintético (5 000 horas reais)
python -m mapi_ai.dataset_report        # reports/dataset_summary.json
python -m mapi_ai.trainer --synthetic   # XGBoost v2 e ablações -> models/
python -m mapi_ai.baselines             # logística e árvore rasa
python -m mapi_ai.evaluate              # métricas, calibração, limiares -> models/metadata.json
python -m mapi_ai.xai.run_all           # SHAP, LIME, contrafactuais
python -m mapi_ai.xai.evaluate_explanations
pytest
```

Os dados vêm de `data/in1165/`, extraídos do banco do projeto-mapi-api (`python -m mapi_ai.sources`, só para regenerar).
Semente 42 em tudo; o gzip é gravado com `mtime=0`, então o SHA-256 do dataset é estável.

### Estrutura de `reports/`

| Arquivo | Conteúdo |
|---|---|
| `dataset_summary.json` | rótulo real, decisão do Plano B, dataset, split, SHA-256 das fontes |
| `synthetic_ground_truth.md` / `.json` | fórmula geradora e de onde vem cada escala |
| `metrics.csv`, `significance.csv` | modelos no teste; IC 95% por bootstrap pareado |
| `baseline_tree.txt`, `baselines.json` | regras da árvore e coeficientes da logística |
| `xai_cases.json` | SHAP e LIME dos casos TP/FN/FP; contrafactuais |
| `explanation_eval.csv` / `.json` | concordância, estabilidade, deleção, comparação com a fórmula |
| `figures/` | confusão, PR, ROC, calibração, SHAP, LIME, deleção, árvore |

### Resultados (teste, sintético)

| Modelo | PR-AUC | ROC-AUC | Recall (HIGH) | Precisão (HIGH) | Brier |
|---|---|---|---|---|---|
| nunca_alaga | 0.063 | 0.5 | 0.0 | 0.0 | 0.059 |
| logistica | 0.8 | 0.928 | 0.794 | 0.505 | 0.049 |
| arvore_rasa | 0.67 | 0.925 | 0.825 | 0.374 | 0.057 |
| xgb_v2 | 0.764 | 0.923 | 0.778 | 0.426 | 0.037 |
| xgb_v2_calibrado | 0.764 | 0.923 | 0.778 | 0.426 | 0.026 |
| xgb_v2_sem_local | 0.792 | 0.934 | 0.778 | 0.48 | 0.049 |
| xgb_v2_reanalise | 0.318 | 0.797 | 0.714 | 0.139 | 0.15 |

Limiares (validação): MEDIUM = 0.0159, HIGH = 0.2441.
SHAP recupera as 4 features da fórmula no top-4 e na ordem verdadeira; LIME, 3 de 4.

### Limitações conhecidas

- **Rótulo:** 0 ocorrências a 500 m e nenhuma com hora no CKAN; tudo é sintético. O "recall" de qualquer rótulo real
  futuro será recall sobre o que foi notificado.
- **Fórmula logística:** favorece a regressão logística, que vence o XGBoost aqui.
- **Fonte da chuva:** o rótulo vem da chuva medida (Cemaden), então a ablação contra a reanálise favorece o Cemaden por
  construção.
- **Correlação entre os acumulados de chuva (1 a 24 h):** SHAP intervencional e LIME podem dividir ou trocar o crédito
  entre eles.
- **Calibração:** o critério pré-fixado (ECE de validação > 0,05) não aplicou o Platt; no teste o calibrado teria
  Brier menor.
