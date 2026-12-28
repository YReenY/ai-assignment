# -*- coding: utf-8 -*-
"""Цена ошибки нейросети ЛР 9-10: ошибка Δv -> топливо, деньги, риск миссии.

Логика:
  * ошибка переоценки (сеть завысила Δv) -> лишнее топливо и лишние деньги;
  * ошибка недооценки (сеть занизила Δv) -> спроектированная миссия рискует
    не долететь: запас Δv (5 % по ТЗ A-04) может быть «съеден» ошибкой.
  * масса топлива — формула Циолковского: mт = mсух · (exp(Δv/(Isp·g0)) − 1).
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV = r"C:\Users\Freezen\Desktop\ИИ\nea_catalog.csv"
G0 = 9.80665
M_DRY = 500.0            # сухая масса аппарата, кг
PRICE_PER_KG = 10000.0   # стоимость вывода 1 кг к орбите, $ (консервативно)
MARGIN = 0.05            # проектный запас Δv по ТЗ (5 %)
ISP_CHEM = 300.0         # химический двигатель, с
ISP_EP = 3000.0          # электроракетный, с


def propellant(dv, m_dry, isp):
    """dv — км/с; возвращает массу топлива, кг (формула Циолковского)."""
    dv_ms = np.clip(dv, 0, None) * 1000.0
    return m_dry * (np.exp(dv_ms / (isp * G0)) - 1.0)


df = pd.read_csv(CSV, sep=";", encoding="utf-8", low_memory=False)
features = ["a_au", "e", "i_deg", "H", "diameter_km"]
good = df["condition_code"].fillna(0) < 7
df_model = df.loc[good, features + ["best_dv_kms"]].dropna().copy()
df_model = df_model[df_model["best_dv_kms"] <= 50]
X = df_model[features]
y = df_model["best_dv_kms"].values

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2,
                                          random_state=42)
sc = StandardScaler()
X_tr_s = sc.fit_transform(X_tr)
X_te_s = sc.transform(X_te)

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

np.random.seed(42)
tf.random.set_seed(42)
model = keras.Sequential([
    layers.Input(shape=(5,)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.1),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="linear"),
])
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
              loss="mse", metrics=["mae"])
t0 = time.perf_counter()
model.fit(X_tr_s, y_tr, validation_split=0.2, epochs=60, batch_size=256,
          verbose=0)
t_train = time.perf_counter() - t0
pred = model.predict(X_te_s, verbose=0).ravel()

err = pred - y_te                       # >0 — переоценка, <0 — недооценка
over = err > 0
under = err < 0

print("=" * 62)
print(f"Обучение: {t_train:.0f} с | объектов в тесте: {len(y_te)}")
print("=" * 62)
print(f"MAE  = {np.abs(err).mean():.2f} км/с")
print(f"RMSE = {np.sqrt((err ** 2).mean()):.2f} км/с")
print(f"Переоценок (лишнее топливо): {(over).mean() * 100:.1f} %")
print(f"Недооценок (риск миссии):    {(under).mean() * 100:.1f} %")

# критические недооценки: ошибка съедает проектный запас 5 %
crit = (pred < y_te * (1 - MARGIN))
print(f"КРИТИЧЕСКИХ недооценок (запас 5 % съеден): "
      f"{crit.mean() * 100:.1f} % — таких миссий не долетит")

for isp_name, isp in (("хим. 300 с", ISP_CHEM), ("ЭРД 3000 с", ISP_EP)):
    m_true = propellant(y_te, M_DRY, isp)
    m_pred = propellant(pred, M_DRY, isp)
    dm = m_pred - m_true
    over_dm = np.where(over, dm, np.nan)       # лишнее топливо (переоценка)
    under_dm = np.where(under, -dm, np.nan)   # дефицит топлива (недооценка)
    print("-" * 62)
    print(f"Двигатель {isp_name}:")
    print(f"  медианная переоценка топлива: "
          f"{np.nanmedian(over_dm):,.0f} кг "
          f"(≈ {np.nanmedian(over_dm) * PRICE_PER_KG / 1e6:.2f} млн $) на миссию")
    print(f"  медианный дефицит топлива:    "
          f"{np.nanmedian(under_dm):,.0f} кг "
          f"(≈ {np.nanmedian(under_dm) * PRICE_PER_KG / 1e6:.2f} млн $) на миссию")
    print(f"  P90 ошибки в топливе:         "
          f"{np.nanpercentile(np.abs(dm), 90):,.0f} кг")

# графики
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes[0, 0].scatter(y_te, pred, s=6, alpha=0.5, color="seagreen")
lim = [0, max(y_te.max(), pred.max()) * 1.05]
axes[0, 0].plot(lim, lim, "r--")
axes[0, 0].fill_between(lim, [0, 0], [lim[1] * (1 - MARGIN)] * 2,
                        alpha=0.15, color="red")
axes[0, 0].set_xlabel("Истинная Δv, км/с")
axes[0, 0].set_ylabel("Прогноз сети, км/с")
axes[0, 0].set_title("Красная зона — недооценка более проектного запаса 5 %")
axes[0, 0].grid(alpha=0.3)
axes[0, 1].hist(err, bins=50, color="steelblue")
axes[0, 1].axvline(0, color="k", ls="--")
axes[0, 1].axvspan(-50, 0, alpha=0.15, color="red")
axes[0, 1].set_xlabel("Ошибка сети (прогноз − истина), км/с")
axes[0, 1].set_title("Распределение ошибки: слева — риск, справа — перерасход")
axes[0, 1].grid(alpha=0.3)
dm_chem = propellant(pred, M_DRY, ISP_CHEM) - propellant(y_te, M_DRY, ISP_CHEM)
cap = np.nanpercentile(np.abs(dm_chem), 99)
axes[1, 0].hist(np.clip(dm_chem, -cap, cap), bins=50, color="orange")
axes[1, 0].axvline(0, color="k", ls="--")
axes[1, 0].set_xlabel("Ошибка в массе топлива (хим. 300 с), кг (обрезано по P99)")
axes[1, 0].set_title("Цена ошибки в топливе")
axes[1, 0].grid(alpha=0.3)
axes[1, 1].bar(["Переоценка\n(лишние деньги)", "Недооценка\n(риск миссии)"],
               [np.nanmedian(over_dm) * PRICE_PER_KG / 1e6 if over.any() else 0,
                np.nanmedian(under_dm) * PRICE_PER_KG / 1e6 if under.any() else 0],
               color=["orange", "red"])
axes[1, 1].set_ylabel("Медианная цена ошибки, млн $ на миссию")
axes[1, 1].set_title("Денежный эквивалент ошибки (ставка 10 000 $/кг)")
plt.tight_layout()
here = os.path.dirname(os.path.abspath(__file__))
png = os.path.join(here, "цена_ошибки.png")
plt.savefig(png, dpi=130)
print(f"\nГрафик: {png}")
print("Вывод: сеть — фильтр; точный Δv для проектирования — только Ламберт.")
