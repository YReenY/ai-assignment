# -*- coding: utf-8 -*-
"""Почему выбор — за нелинейными моделями: линейная vs лес vs сеть.

Считает и рисует:
  1) R² / MAE моделей: линейная, +log10(диаметр), +полином 2-й степени,
     случайный лес, нейросеть (по ЛР 9–10);
  2) MAE по диапазонам истинной Δv — где линейная «проваливается»;
  3) средний остаток (истина − прогноз) по децилям прогноза — у линейной
     систематический изгиб, у леса — около нуля.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

CSV = r"C:\Users\Freezen\Desktop\ИИ\nea_catalog.csv"
OUT = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(CSV, sep=";", encoding="utf-8", low_memory=False)
good = df["condition_code"].fillna(0) < 7
feat = ["a_au", "e", "i_deg", "H", "diameter_km"]
d = df.loc[good, feat + ["best_dv_kms"]].dropna()
d = d[d["best_dv_kms"] <= 50]
X = d[feat].copy()
y = d["best_dv_kms"].values
print("строк:", len(d))

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler()
Xtr_s = sc.fit_transform(Xtr)
Xte_s = sc.transform(Xte)

# --- модели
lin = LinearRegression().fit(Xtr_s, ytr)
res = [("линейная\n(5 признаков)", lin)]
Xl_tr = Xtr.copy(); Xl_te = Xte.copy()
Xl_tr["diameter_km"] = np.log10(Xl_tr["diameter_km"])
Xl_te["diameter_km"] = np.log10(Xl_te["diameter_km"])
sc2 = StandardScaler()
lin_log = LinearRegression().fit(sc2.fit_transform(Xl_tr), ytr)
res.append(("линейная\n+log10(D)", lin_log))
Xl_tr_s = sc2.transform(Xl_tr); Xl_te_s = sc2.transform(Xl_te)

pf = PolynomialFeatures(2, include_bias=False)
lin_poly = LinearRegression().fit(pf.fit_transform(Xtr_s), ytr)
res.append(("линейная\n+полином 2 ст.", lin_poly))

rf = RandomForestRegressor(n_estimators=100, max_depth=15,
                           random_state=42, n_jobs=1).fit(Xtr_s, ytr)
res.append(("случайный\nлес", rf))

names, r2s, maes, preds = [], [], [], []
for name, mdl in res:
    if mdl is lin:
        p = lin.predict(Xte_s)
    elif mdl is lin_log:
        p = lin_log.predict(Xl_te_s)
    elif mdl is lin_poly:
        p = lin_poly.predict(pf.transform(Xte_s))
    else:
        p = rf.predict(Xte_s)
    names.append(name); preds.append(p)
    r2s.append(r2_score(yte, p)); maes.append(mean_absolute_error(yte, p))
    print("%-30s R2=%.3f MAE=%.2f" % (name.replace("\n", " "), r2s[-1], maes[-1]))

# известные значения нейросети из ЛР 9–10 (Keras MLP 64→32, 60 эпох)
r2_nn, mae_nn = 0.600, 3.08

labels = names + ["нейросеть\n(ЛР 9–10)"]
r2_all = r2s + [r2_nn]
mae_all = maes + [mae_nn]
cols = ["#9db4d6", "#9db4d6", "#7f9dc9", "#2e8b57", "#e87a2a"]

fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2),
                         gridspec_kw={"width_ratios": [1.45, 1.25, 1.2]})

# 1) R² (и MAE подписью)
ax = axes[0]
bars = ax.barh(range(len(labels))[::-1], r2_all, color=cols, height=0.66)
ax.set_yticks(range(len(labels))[::-1])
ax.set_yticklabels(labels, fontsize=9.5)
ax.set_xlim(0, 0.78)
ax.set_xlabel("R² (чем больше — тем лучше)", fontsize=10)
ax.set_title("Качество моделей на тесте", fontsize=11, fontweight="bold")
for i, (bb, v, m) in enumerate(zip(bars, r2_all, mae_all)):
    ax.text(v + 0.01, bb.get_y() + bb.get_height() / 2,
            "%.3f  (MAE %.2f км/с)" % (v, m), va="center", fontsize=9)
ax.set_xlim(0, 0.82)
ax.grid(axis="x", alpha=0.3)

# 2) MAE по диапазонам истинной Δv
ax = axes[1]
bins = [0, 10, 15, 20, 25, 30, 50]
lbl = ["<10", "10–15", "15–20", "20–25", "25–30", ">30"]
g = pd.cut(yte, bins)
mae_lin = pd.Series(np.abs(yte - preds[0])).groupby(g, observed=True).mean().values
mae_rf = pd.Series(np.abs(yte - preds[3])).groupby(g, observed=True).mean().values
xx = np.arange(len(lbl))
ax.bar(xx - 0.19, mae_lin, width=0.38, color="#5b7fb3", label="линейная")
ax.bar(xx + 0.19, mae_rf, width=0.38, color="#2e8b57", label="случайный лес")
ax.set_xticks(xx); ax.set_xticklabels(lbl, fontsize=9)
ax.set_xlabel("истинная Δv, км/с", fontsize=10)
ax.set_ylabel("MAE, км/с", fontsize=10)
ax.set_title("Где линейная «проваливается»", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.5, loc="upper left")
for i in range(len(lbl)):
    ax.text(xx[i] - 0.19, mae_lin[i] + 0.1, "%.1f" % mae_lin[i], ha="center", fontsize=7.5)
    ax.text(xx[i] + 0.19, mae_rf[i] + 0.1, "%.1f" % mae_rf[i], ha="center", fontsize=7.5)
ax.set_ylim(0, 8.2)
ax.grid(axis="y", alpha=0.3)

# 3) средний остаток по децилям прогноза
ax = axes[2]
q = pd.qcut(preds[0], 10, duplicates="drop")
res_lin = pd.Series(yte - preds[0]).groupby(q, observed=True).mean().values
q_rf = pd.qcut(preds[3], 10, duplicates="drop")
res_rf = pd.Series(yte - preds[3]).groupby(q_rf, observed=True).mean().values
xx = np.arange(10)
ax.axhline(0, color="0.3", lw=1)
ax.bar(xx - 0.19, res_lin, width=0.38, color="#5b7fb3", label="линейная")
ax.bar(xx + 0.19, res_rf, width=0.38, color="#2e8b57", label="случайный лес")
ax.set_xticks(xx); ax.set_xticklabels([str(i + 1) for i in xx], fontsize=8)
ax.set_xlabel("дециль прогноза (1 — самые «дешёвые»)", fontsize=10)
ax.set_ylabel("средний остаток (истина − прогноз), км/с", fontsize=9)
ax.set_title("Систематическая ошибка линейной", fontsize=11, fontweight="bold")
ax.legend(fontsize=8.5, loc="lower left")
ax.set_ylim(-1.4, 1.4)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
png = os.path.join(OUT, "почему_нелинейные_модели.png")
plt.savefig(png, dpi=130)
plt.close(fig)
print("сохранено:", png)

# --- числа для подписей
print("MAE по диапазонам (лин):", [round(v, 1) for v in mae_lin])
print("MAE по диапазонам (лес):", [round(v, 1) for v in mae_rf])
print("средний остаток по децилям (лин):", [round(v, 2) for v in res_lin])
print("средний остаток по децилям (лес):", [round(v, 2) for v in res_rf])
print("истинных > 30: %d | линейная предсказала >30: %d | лес: %d"
      % ((yte > 30).sum(), (preds[0] > 30).sum(), (preds[3] > 30).sum()))
