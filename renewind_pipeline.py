"""Scikit-learn compatible wrapper so the whole ReneWind model is one Pipeline:
SimpleImputer(median) -> StandardScaler -> KerasEnsembleClassifier."""
import io, os, tempfile
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _keras():
    from tensorflow import keras
    return keras


def build_network(n_features, seed, kind="improved"):
    keras = _keras()
    keras.utils.set_random_seed(seed)
    if kind == "baseline":  # original model2
        m = keras.Sequential([keras.Input((n_features,)),
            keras.layers.Dense(64, activation="relu"), keras.layers.Dense(32, activation="relu"),
            keras.layers.Dropout(0.5), keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer=keras.optimizers.Adam(1e-4), loss="binary_crossentropy")
        return m
    layers = [keras.Input((n_features,))]
    for units in (128, 64, 32):
        layers += [keras.layers.Dense(units, kernel_initializer="he_normal",
                                      kernel_regularizer=keras.regularizers.l2(1e-4)),
                   keras.layers.BatchNormalization(), keras.layers.Activation("relu"),
                   keras.layers.Dropout(0.3)]
    layers += [keras.layers.Dense(1, activation="sigmoid")]
    m = keras.Sequential(layers)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")])
    return m


class KerasEnsembleClassifier(BaseEstimator, ClassifierMixin):
    """Trains one network per seed (20% of the data held out for early stopping)
    and averages their failure probabilities. predict() uses `threshold`."""

    def __init__(self, kind="improved", seeds=(812, 1, 2, 3, 4), threshold=0.5):
        self.kind = kind
        self.seeds = seeds
        self.threshold = threshold

    def fit(self, X, y):
        keras = _keras()
        X, y = np.asarray(X, dtype="float32"), np.asarray(y)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        X_a, X_v, y_a, y_v = train_test_split(X, y, test_size=0.2, stratify=y, random_state=1)
        self.models_ = []
        for s in self.seeds:
            m = build_network(X.shape[1], s, self.kind)
            if self.kind == "baseline":
                es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
                m.fit(X_a, y_a, validation_data=(X_v, y_v), epochs=100, batch_size=32, callbacks=[es], verbose=0)
            else:
                es = keras.callbacks.EarlyStopping(monitor="val_pr_auc", mode="max", patience=15, restore_best_weights=True)
                m.fit(X_a, y_a, validation_data=(X_v, y_v), epochs=150, batch_size=64, callbacks=[es], verbose=0)
            self.models_.append(m)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype="float32")
        p = np.mean([m.predict(X, verbose=0).ravel() for m in self.models_], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    # save the Keras networks inside the pickle so joblib.dump/load works
    def __getstate__(self):
        state = self.__dict__.copy()
        if "models_" in state:
            blobs = []
            with tempfile.TemporaryDirectory() as d:
                for i, m in enumerate(state["models_"]):
                    p = os.path.join(d, f"m{i}.keras"); m.save(p)
                    blobs.append(open(p, "rb").read())
            state["models_"] = blobs
        return state

    def __setstate__(self, state):
        if "models_" in state:
            keras = _keras()
            models = []
            with tempfile.TemporaryDirectory() as d:
                for i, b in enumerate(state["models_"]):
                    p = os.path.join(d, f"m{i}.keras"); open(p, "wb").write(b)
                    models.append(keras.models.load_model(p))
            state["models_"] = models
        self.__dict__.update(state)


def make_renewind_pipeline(kind="improved", seeds=(812, 1, 2, 3, 4), threshold=0.5):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", KerasEnsembleClassifier(kind=kind, seeds=seeds, threshold=threshold)),
    ])
