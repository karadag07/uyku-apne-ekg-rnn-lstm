"""RNN / LSTM modeli: mimari aynı, tek fark tekrarlayan hücre tipi."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

CELLS = {"rnn": layers.SimpleRNN, "lstm": layers.LSTM}


def build_model(cell: str, cfg: dict, n_features: int = 2) -> keras.Model:
    """Input(L,F) -> Cell(u, seq) -> Dropout -> Cell(u) -> Dropout -> Dense(relu) -> Dense(sigmoid)."""
    Cell = CELLS[cell]
    m, t, p = cfg["model"], cfg["train"], cfg["preprocess"]
    model = keras.Sequential([
        keras.Input(shape=(p["window_len"], n_features)),
        Cell(m["units"], return_sequences=True),
        layers.Dropout(m["dropout"]),
        Cell(m["units"]),
        layers.Dropout(m["dropout"]),
        layers.Dense(m["dense_units"], activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ], name=cell)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=t["lr"]),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc"), keras.metrics.BinaryAccuracy(name="acc")],
    )
    return model


def shared_hparams(cfg: dict) -> dict:
    """İki model için ortak hiperparametreler (log'a yazılır, eşitlik kanıtı)."""
    return {**cfg["model"], **cfg["train"], "window_len": cfg["preprocess"]["window_len"]}
