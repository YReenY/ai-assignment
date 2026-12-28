# -*- coding: utf-8 -*-
"""Эксперимент: точность первичного отбора (сеть vs 1 % по Δv).

Пробуем выжать максимум: расширенные признаки (все орбитальные элементы,
углы, sin/cos, q, moid, класс орбиты), широкая сеть, ансамбль.
Метрики: MAE, RMSE, медианная относительная ошибка, % в пределах 1/5/10 %,
точность фильтра A-03 (Δv ≤ 20 км/с).
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV = r"C:\Users\Freezen\Desktop\ИИ\nea_catalog.csv"
df = pd.read_csv(CSV, sep=";", encoding="utf-8", low_memory=False)
good = df["condition_code"].fillna(0) < 7
df = df[good & (df["best_dv_kms"] <= 50)].reset_index(drop=True)
print("строк:", len(df))

# ---- признаки ----
def build_features(d):
    X = pd.DataFrame(index=d.index)
    for c in ("a_au", "e", "i_deg", "om_deg", "w_deg", "ma_deg",
              "q_au", "moid_au", "H", "diameter_km"):
        X[c] = d[c].fillna(d[c].median()).astype(float)
    for c in ("om_deg", "w_deg", "ma_deg", "i_deg"):
        r = np.radians(X[c])
        X[c + "_sin"] = np.sin(r)
        X[c + "_cos"] = np.cos(r)
    X["a2"] = X["a_au"] ** 2
    X["e2"] = X["e"] ** 2
    X["ae"] = X["a_au"] * X["e"]
    X["q_moid"] = X["q_au"] / X["moid_au"].clip(lower=1e-6)
    cls = pd.get_dummies(d["orbit_class"].fillna("?"), prefix="cls")
    X = pd.concat([X, cls], axis=1)
    return X


X_all = build_features(df)
y_all = df["best_dv_kms"].values.astype(float)
print("признаков:", X_all.shape[1])

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2,
                                          random_state=42)
sc = StandardScaler()
X_tr_s = sc.fit_transform(X_tr)
X_te_s = sc.transform(X_te)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import r2_score, mean_absolute_error


def build():
    m = keras.Sequential([
        layers.Input(shape=(X_tr_s.shape[1],)),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="linear"),
    ])
    m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
              loss="mse", metrics=["mae"])
    return m


def report(name, pred):
    err = pred - y_te
    rel = np.abs(err) / np.maximum(y_te, 1e-6) * 100
    print(f"[{name}]")
    print(f"  MAE={np.abs(err).mean():.3f} км/с | RMSE="
          f"{np.sqrt((err ** 2).mean()):.3f} | R2={r2_score(y_te, pred):.3f}")
    print(f"  медианная отн. ошибка: {np.median(rel):.2f} % | средняя: "
          f"{rel.mean():.2f} %")
    for tol in (1, 3, 5, 10):
        print(f"  в пределах ±{tol} % от Δv: {(rel <= tol).mean() * 100:.1f} %")
    acc = ((pred <= 20) == (y_te <= 20)).mean()
    print(f"  точность фильтра A-03 (Δv≤20): {acc * 100:.1f} %")
    return rel


np.random.seed(42)
tf.random.set_seed(42)

# ансамбль из 3 сетей
preds = []
t0 = time.perf_counter()
for seed in (42, 7, 123):
    tf.random.set_seed(seed)
    np.random.seed(seed)
    m = build()
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=30,
                                        restore_best_weights=True),
          keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                            patience=12, min_lr=1e-5)]
    m.fit(X_tr_s, y_tr, validation_split=0.2, epochs=300, batch_size=256,
          verbose=0, callbacks=cb)
    preds.append(m.predict(X_te_s, verbose=0).ravel())
t_train = time.perf_counter() - t0
ens = np.mean(preds, axis=0)

print("=" * 62)
print(f"обучение ансамбля: {t_train:.0f} с")
report("АНСАМБЛЬ (25 признаков)", ens)
# базовая конфигурация ЛР 9-10 для сравнения
Xb_tr = X_tr[["a_au", "e", "i_deg", "H", "diameter_km"]]
Xb_te = X_te[["a_au", "e", "i_deg", "H", "diameter_km"]]
scb = StandardScaler()
Xb_tr_s = scb.fit_transform(Xb_tr)
Xb_te_s = scb.transform(Xb_te)
np.random.seed(42)
tf.random.set_seed(42)
mb = keras.Sequential([
    layers.Input(shape=(5,)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.1),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="linear"),
])
mb.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
           loss="mse", metrics=["mae"])
mb.fit(Xb_tr_s, y_tr, validation_split=0.2, epochs=60, batch_size=256,
       verbose=0)
pb = mb.predict(Xb_te_s, verbose=0).ravel()
rel_base = report("БАЗА (ЛР 9-10, 5 признаков)", pb)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(y_te, ens, s=6, alpha=0.5, color="seagreen")
lim = [0, max(y_te.max(), ens.max()) * 1.05]
axes[0].plot(lim, lim, "r--")
axes[0].set_xlabel("Истинная Δv, км/с")
axes[0].set_ylabel("Прогноз ансамбля, км/с")
axes[0].set_title("Ансамбль: факт–прогноз")
axes[0].grid(alpha=0.3)
axes[1].hist(rel_base, bins=60, alpha=0.6, label="база (5 призн.)",
             color="steelblue")
rel_ens = np.abs(ens - y_te) / np.maximum(y_te, 1e-6) * 100
axes[1].hist(rel_ens, bins=60, alpha=0.6, label="ансамбль (25 призн.)",
             color="seagreen")
axes[1].axvline(1, color="r", ls="--", lw=1.5)
axes[1].set_xlabel("Относительная ошибка, %")
axes[1].set_title("Распределение относительной ошибки (красная — цель 1 %)")
axes[1].legend()
axes[1].grid(alpha=0.3)
plt.tight_layout()
here = os.path.dirname(os.path.abspath(__file__))
png = os.path.join(here, "точность_отбора.png")
plt.savefig(png, dpi=130)
print(f"\nграфик: {png}")
