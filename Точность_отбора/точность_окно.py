# -*- coding: utf-8 -*-
"""Эксперимент 2: точность сети на ФИКСИРОВАННОМ окне старта.

Цель — не минимум по окну дат (шумная, зависит от фаз), а точная Δv
конкретной миссии из каталога (дата старта и длительности известны).
Цель считается по колонкам v_inf_* — это детерминированная функция
геометрии, её сеть может аппроксимировать на порядок точнее.
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV = r"C:\Users\Freezen\Desktop\ИИ\nea_catalog.csv"
MU_E = 3.986004418e5
R0 = 6378.137 + 200.0

df = pd.read_csv(CSV, sep=";", encoding="utf-8", low_memory=False)
good = df["condition_code"].fillna(0) < 7
df = df[good & (df["best_dv_kms"] <= 50)].reset_index(drop=True)

# цель: полная Δv выбранной миссии (отлёт с НОО + прибытие + возврат)
v_dep = df["v_inf_dep_kms"].fillna(0).values
v_arr = df["v_inf_arr_kms"].fillna(0).values
v_ret = df["v_inf_ret_kms"].fillna(0).values
dv_leo = np.sqrt(v_dep ** 2 + 2 * MU_E / R0) - np.sqrt(MU_E / R0)
y = dv_leo + v_arr + v_ret
print("строк:", len(y), "| Δv миссии: мин %.2f, мед %.2f, макс %.2f" %
      (y.min(), np.median(y), y.max()))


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
    # фаза даты старта: юлианская дата по модулю синодических периодов
    dep = pd.to_datetime(df["departure_date"], errors="coerce")
    X["dep_jd"] = dep.astype("int64") / 8.64e13
    X["tof_out"] = df["tof_out_days"].fillna(0) / 365.25
    cls = pd.get_dummies(d["orbit_class"].fillna("?"), prefix="cls")
    return pd.concat([X, cls], axis=1)


X_all = build_features(df)
print("признаков:", X_all.shape[1])

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_tr, X_te, y_tr, y_te = train_test_split(X_all, y, test_size=0.2,
                                          random_state=42)
sc = StandardScaler()
X_tr_s = sc.fit_transform(X_tr)
X_te_s = sc.transform(X_te)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import r2_score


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
err = ens - y_te
rel = np.abs(err) / np.maximum(y_te, 1e-6) * 100

print("=" * 62)
print(f"обучение ансамбля: {t_train:.0f} с")
print(f"MAE={np.abs(err).mean():.3f} км/с | RMSE="
      f"{np.sqrt((err ** 2).mean()):.3f} | R2={r2_score(y_te, ens):.4f}")
print(f"медианная отн. ошибка: {np.median(rel):.2f} % | средняя: "
      f"{rel.mean():.2f} %")
for tol in (0.1, 0.5, 1, 2, 5):
    print(f"в пределах ±{tol} % от Δv: {(rel <= tol).mean() * 100:.1f} %")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(y_te, ens, s=6, alpha=0.5, color="seagreen")
lim = [0, max(y_te.max(), ens.max()) * 1.05]
axes[0].plot(lim, lim, "r--")
axes[0].set_xlabel("Δv миссии (по каталогу), км/с")
axes[0].set_ylabel("Прогноз, км/с")
axes[0].set_title("Фиксированное окно: факт–прогноз")
axes[0].grid(alpha=0.3)
axes[1].hist(np.clip(rel, 0, 20), bins=60, color="seagreen")
axes[1].axvline(1, color="r", ls="--", lw=1.5)
axes[1].set_xlabel("Относительная ошибка, %")
axes[1].set_title("Цель 1 % (красная линия)")
axes[1].grid(alpha=0.3)
plt.tight_layout()
here = os.path.dirname(os.path.abspath(__file__))
png = os.path.join(here, "точность_фиксированное_окно.png")
plt.savefig(png, dpi=130)
print(f"\nграфик: {png}")
