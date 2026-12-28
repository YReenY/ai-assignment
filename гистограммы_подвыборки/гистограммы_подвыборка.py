# -*- coding: utf-8 -*-
"""Подвыборка 1 500 для гистограмм диаметра и массы (где на полной
выборке 43 119 всё «слиплось» в один столбец)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV = r"C:\Users\Freezen\Desktop\ИИ\nea_catalog.csv"
OUT = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(CSV, sep=";", encoding="utf-8", low_memory=False)
s = df[["diameter_km", "mass_est_kg"]].dropna()
smp = s.sample(1500, random_state=42)
print("полная выборка:", len(s), "| подвыборка:", len(smp))

fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))
plt.rcParams.update({"font.size": 10})

ax = axes[0, 0]
ax.hist(smp["diameter_km"], bins=40, range=(0, 1.5), color="steelblue",
        edgecolor="white", linewidth=0.5)
ax.set_title("Диаметр, км — линейная шкала, фокус 0–1,5 км (99 % данных)",
             fontsize=10.5, fontweight="bold")
ax.set_xlabel("Диаметр, км")
ax.set_ylabel("Число астероидов")
ax.axvline(smp["diameter_km"].median(), color="r", ls="--", lw=1.2)
ax.text(0.97, 0.93, "медиана 0,054 км\nподвыборка n = 1 500", ha="right",
        va="top", transform=ax.transAxes, fontsize=9.5,
        bbox=dict(fc="white", ec="0.7", alpha=0.9))
ax.grid(alpha=0.25)

ax = axes[0, 1]
ax.hist(np.log10(smp["diameter_km"]), bins=40, color="seagreen",
        edgecolor="white", linewidth=0.5)
ax.set_title("Диаметр: log10(км) — весь диапазон 0,0006 … 37,7 км",
             fontsize=10.5, fontweight="bold")
ax.set_xlabel("log10(диаметр, км)")
ax.set_ylabel("Число астероидов")
ax.grid(alpha=0.25)
ax.text(0.97, 0.93, "n = 1 500", ha="right", va="top",
        transform=ax.transAxes, fontsize=9.5,
        bbox=dict(fc="white", ec="0.7", alpha=0.9))

ax = axes[1, 0]
ax.hist(smp["mass_est_kg"], bins=40, color="orange", edgecolor="white",
        linewidth=0.5)
ax.set_title("Масса, кг — линейная шкала: всё в одном столбце",
             fontsize=10.5, fontweight="bold")
ax.set_xlabel("Масса, кг")
ax.set_ylabel("Число астероидов")
ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
ax.text(0.55, 0.93, "100 % значений — в первом бине:\nтак линейная шкала не работает",
        ha="left", va="top", transform=ax.transAxes, fontsize=9.5,
        bbox=dict(fc="white", ec="0.7", alpha=0.9))
ax.grid(alpha=0.25)

ax = axes[1, 1]
ax.hist(np.log10(smp["mass_est_kg"]), bins=40, color="seagreen",
        edgecolor="white", linewidth=0.5)
ax.set_title("Масса: log10(кг) — распределение 10² … 10¹⁷ кг",
             fontsize=10.5, fontweight="bold")
ax.set_xlabel("log10(масса, кг)")
ax.set_ylabel("Число астероидов")
ax.grid(alpha=0.25)
ax.text(0.97, 0.93, "n = 1 500", ha="right", va="top",
        transform=ax.transAxes, fontsize=9.5,
        bbox=dict(fc="white", ec="0.7", alpha=0.9))

fig.suptitle("Диаметр и масса: случайная подвыборка 1 500 из 43 119 астероидов",
             fontsize=13, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.95])
png = os.path.join(OUT, "гистограммы_диаметр_масса_подвыборка.png")
plt.savefig(png, dpi=130)
plt.close(fig)
print("сохранено:", png)

# быстрые числа
d = s["diameter_km"].values
h, _ = np.histogram(d, bins=50)
print("диаметр: доля значений в первом бине (0–38 км, 50 бинов): %.1f %%"
      % (h.max() / len(d) * 100))
m = s["mass_est_kg"].values
h2, _ = np.histogram(m, bins=50)
print("масса: доля в первом бине: %.1f %%" % (h2.max() / len(m) * 100))
print("диаметр 99%% = %.2f км, 99.9%% = %.2f км" % (
    np.percentile(d, 99), np.percentile(d, 99.9)))
print("масса: min %.3g, медиана %.3g, max %.3g кг" % (
    m.min(), np.median(m), m.max()))
