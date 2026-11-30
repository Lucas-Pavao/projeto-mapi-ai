import numpy as np
import xgboost as xgb
from mapi_ai.config import PREDICTION_WINDOW_HOURS

def get_xgboost_classifier(**params):
    """XGBoost para is_flooded. Sem padronização: árvores dividem por limiar e não dependem de escala, e manter as
    unidades físicas (mm, m) faz SHAP, LIME e contrafactuais saírem em mm e m, não em z-scores."""
    base = dict(n_estimators=100, max_depth=6, learning_rate=0.1, objective="binary:logistic",
                random_state=42, eval_metric="logloss", tree_method="hist", n_jobs=1)
    base.update(params)
    return xgb.XGBClassifier(**base)


def get_lstm_model(input_shape):
    """LSTM do nível do rio (caminho legado de treino, fora do serviço desde 21/11/2026). O TensorFlow não vai na imagem do
    serviço (30/11/2026): para treinar, instale requirements-legado.txt."""
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
    except ImportError as e:
        raise ImportError("LSTM legada: o TensorFlow não está instalado; instale requirements-legado.txt") from e
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(1) # Predicting water level
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def create_sequences(data, target, window_size):
    """Utility to create sequences for LSTM training."""
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i:(i + window_size)])
        y.append(target[i + window_size])
    return np.array(X), np.array(y)
