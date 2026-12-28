# -*- coding: utf-8 -*-
"""
Сравнение скорости: точный расчёт Δv (задача Ламберта, алгоритм Иззо)
против нейронной сети (Keras, архитектура из ЛР 9-10).

Запуск (VS Code, терминал):
    python сравнение_скорости.py

Что делает скрипт:
  1) загружает каталог AAR (nea_catalog.csv);
  2) для N астероидов считает Δv «в лоб»: перебор сетки дат старта и
     длительностей перелёта, в каждом узле — решение задачи Ламберта
     (та же реализация, что в aar_dataset.py ЛР 5-6, сверена с NHATS);
  3) обучает нейросеть (как в ЛР 9-10) и предсказывает Δv для тех же
     N астероидов;
  4) печатает таблицу времён, ускорение и сохраняет график
     «сравнение_скорости.png».
"""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Константы и баллистика (из aar_dataset.py, ЛР 5-6)
# ---------------------------------------------------------------------------
AU_KM = 149597870.7          # астрономическая единица, км
DAY_S = 86400.0              # сутки, с
MU_SUN = 1.32712440018e11    # гравитационный параметр Солнца, км³/с²
MU_EARTH = 3.986004418e5     # гравитационный параметр Земли, км³/с²
R_EARTH = 6378.137           # экваториальный радиус Земли, км
LEO_ALT = 200.0              # высота стартовой орбиты, км

# Элементы орбиты Земли (эклиптика J2000, приближение 2 тел — для
# бенчмарка скорости достаточно; в датасете — точные векторы Horizons).
EARTH_EL = dict(a_au=1.00000261, e=0.01671123, i_deg=0.00005,
                om_deg=0.0, w_deg=102.93768, ma_deg=357.51716,
                epoch_jd=2451545.0)


def _kepler_e(M, e, iters=25):
    with np.errstate(all="ignore"):
        E = M + e * np.sin(M) / (1.0 - np.sin(M + e) + np.sin(M))
        E = np.where(np.isfinite(E), E, M)
        for _ in range(iters):
            E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        return E


def elements_to_state(a_au, e, i_deg, om_deg, w_deg, ma_deg, epoch_jd, t_jd):
    """(N,) элементы -> (N,3) r (км), v (км/с) на момент t_jd."""
    a_km = a_au * AU_KM
    n = np.sqrt(MU_SUN / np.maximum(a_km, 1e-30) ** 3)
    M = np.mod(ma_deg * np.pi / 180.0 + n * (t_jd - epoch_jd) * DAY_S, 2 * np.pi)
    E = _kepler_e(M, e)
    cosE, sinE = np.cos(E), np.sin(E)
    sq = np.sqrt(np.clip(1.0 - e ** 2, 0.0, None))
    xp = a_km * (cosE - e)
    yp = a_km * sq * sinE
    denom = 1.0 - e * cosE
    vxp = -a_km * n * sinE / denom
    vyp = a_km * n * sq * cosE / denom
    i_r, om_r, w_r = np.radians(i_deg), np.radians(om_deg), np.radians(w_deg)
    cO, sO = np.cos(om_r), np.sin(om_r)
    cw, sw = np.cos(w_r), np.sin(w_r)
    ci, si = np.cos(i_r), np.sin(i_r)
    Px = cO * cw - sO * sw * ci
    Py = sO * cw + cO * sw * ci
    Pz = sw * si
    Qx = -cO * sw - sO * cw * ci
    Qy = -sO * sw + cO * cw * ci
    Qz = cw * si
    r = np.empty((len(a_au), 3))
    v = np.empty((len(a_au), 3))
    r[:, 0] = xp * Px + yp * Qx
    r[:, 1] = xp * Py + yp * Qy
    r[:, 2] = xp * Pz + yp * Qz
    v[:, 0] = vxp * Px + vyp * Qx
    v[:, 1] = vxp * Py + vyp * Qy
    v[:, 2] = vxp * Pz + vyp * Qz
    bad = (e >= 1.0) | ~np.isfinite(r).all(axis=1) | ~np.isfinite(v).all(axis=1)
    r[bad] = np.nan
    v[bad] = np.nan
    return r, v


def _hyp2f1b(x, terms=60):
    x = np.asarray(x, dtype=np.float64)
    res = np.ones_like(x)
    term = np.ones_like(x)
    for n in range(terms):
        term = term * ((3.0 + n) * (1.0 + n) / ((2.5 + n) * (n + 1.0))) * x
        res = res + term
    return res


def lambert_izzo(k, r1, r2, tof, maxiter=12):
    """Решение задачи Ламберта (Иззо, 2015). r1,r2:(N,3) км, tof:(N,) с.
    Возвращает v1, v2 — скорости в точках r1 и r2, км/с."""
    r1 = np.asarray(r1, dtype=np.float64)
    r2 = np.asarray(r2, dtype=np.float64)
    tof = np.asarray(tof, dtype=np.float64)
    c_vec = r2 - r1
    c_norm = np.linalg.norm(c_vec, axis=1)
    r1_norm = np.linalg.norm(r1, axis=1)
    r2_norm = np.linalg.norm(r2, axis=1)
    ok = ((c_norm > 1e-9) & (r1_norm > 1e-9) & (r2_norm > 1e-9)
          & np.isfinite(tof) & (tof > 0))
    s = (r1_norm + r2_norm + c_norm) / 2.0
    with np.errstate(all="ignore"):
        i_r1 = r1 / r1_norm[:, None]
        i_r2 = r2 / r2_norm[:, None]
        i_h = np.cross(i_r1, i_r2)
        i_h_norm = np.linalg.norm(i_h, axis=1)
        i_h = i_h / np.where(i_h_norm > 1e-12, i_h_norm, 1.0)[:, None]
        ll2 = 1.0 - c_norm / s
        ll = np.sqrt(np.clip(ll2, 0.0, None))
        flip = i_h[:, 2] < 0
        ll = np.where(flip, -ll, ll)
        i_h = np.where(flip[:, None], -i_h, i_h)
        i_t1 = np.cross(i_h, i_r1)
        i_t2 = np.cross(i_h, i_r2)
        T = np.sqrt(2.0 * k / np.maximum(s, 1e-30) ** 3) * tof
        ok &= ((i_h_norm > 1e-9) & (ll2 >= -1e-12) & (ll2 <= 1.0 + 1e-12)
               & np.isfinite(T) & (np.abs(ll) < 1.0))
        sq = np.sqrt(np.clip(1.0 - ll ** 2, 0.0, None))
        T_0 = np.arccos(np.clip(ll, -1.0, 1.0)) + ll * sq
        T_1 = 2.0 * (1.0 - ll ** 3) / 3.0
        with np.errstate(divide="ignore", invalid="ignore"):
            x0 = np.where(T >= T_0, (T_0 / T) ** (2.0 / 3.0) - 1.0,
                          np.where(T < T_1,
                                   2.5 * T_1 / T * (T_1 - T) / (1.0 - ll ** 5) + 1.0,
                                   (T_0 / T) ** (np.log2(T_1 / T_0)) - 1.0))
        x = np.where(ok, x0, np.nan)
        sqrt06, sqrt14 = np.sqrt(0.6), np.sqrt(1.4)
        for _ in range(maxiter):
            y = np.sqrt(np.clip(1.0 - ll ** 2 * (1.0 - x ** 2), 0.0, None))
            psi = np.where(
                x > 1.0,
                np.arcsinh((y - x * ll) * np.sqrt(np.maximum(x ** 2 - 1.0, 0.0))),
                np.arccos(np.clip(x * y + ll * (1.0 - x ** 2), -1.0, 1.0)))
            T_gen = ((psi / np.sqrt(np.abs(1.0 - x ** 2)) - x + ll * y)
                     / (1.0 - x ** 2))
            cond = (x > sqrt06) & (x < sqrt14)
            eta = y - ll * x
            S1 = (1.0 - ll - x * eta) / 2.0
            T_hyp = (eta ** 3 * (4.0 / 3.0 * _hyp2f1b(S1)) + 4.0 * ll * eta) / 2.0
            Tf = np.where(cond, T_hyp, T_gen) - T
            Tcur = Tf + T
            fder = (3.0 * Tcur * x - 2.0 + 2.0 * ll ** 3 * x / y) / (1.0 - x ** 2)
            fder2 = (3.0 * Tcur + 5.0 * x * fder
                     + 2.0 * (1.0 - ll ** 2) * ll ** 3 / y ** 3) / (1.0 - x ** 2)
            fder3 = (7.0 * x * fder2 + 8.0 * fder
                     - 6.0 * (1.0 - ll ** 2) * ll ** 5 * x / y ** 5) / (1.0 - x ** 2)
            step = Tf * ((fder ** 2 - Tf * fder2 / 2.0)
                         / (fder * (fder ** 2 - Tf * fder2) + fder3 * Tf ** 2 / 6.0))
            x_new = x - step
            x = np.where(np.isfinite(x_new), x_new, x)
        y = np.sqrt(np.clip(1.0 - ll ** 2 * (1.0 - x ** 2), 0.0, None))
        gamma = np.sqrt(k * s / 2.0)
        rho = (r1_norm - r2_norm) / np.where(c_norm > 1e-12, c_norm, 1.0)
        sigma = np.sqrt(np.clip(1.0 - rho ** 2, 0.0, None))
        V_r1 = gamma * ((ll * y - x) - rho * (ll * y + x)) / r1_norm
        V_r2 = -gamma * ((ll * y - x) + rho * (ll * y + x)) / r2_norm
        V_t1 = gamma * sigma * (y + ll * x) / r1_norm
        V_t2 = gamma * sigma * (y + ll * x) / r2_norm
        v1 = V_r1[:, None] * i_r1 + V_t1[:, None] * i_t1
        v2 = V_r2[:, None] * i_r2 + V_t2[:, None] * i_t2
    good = ok & np.isfinite(v1).all(axis=1) & np.isfinite(v2).all(axis=1) \
        & np.isfinite(x)
    return (np.where(good[:, None], v1, np.nan),
            np.where(good[:, None], v2, np.nan))


def dv_from_leo(v_inf):
    """Δv отлёта с НОО (200 км) при избыточной скорости v_inf (км/с)."""
    r0 = R_EARTH + LEO_ALT
    return np.sqrt(v_inf ** 2 + 2.0 * MU_EARTH / r0) - np.sqrt(MU_EARTH / r0)


# ---------------------------------------------------------------------------
# 2. Данные
# ---------------------------------------------------------------------------
CSV_CANDIDATES = [
    r"C:\Users\Freezen\Desktop\ИИ\nea_catalog.csv",
    "nea_catalog.csv",
    "dataset/nea_catalog.csv",
]
csv_path = next((p for p in CSV_CANDIDATES if os.path.exists(p)), None)
assert csv_path, "nea_catalog.csv не найден"
df = pd.read_csv(csv_path, sep=";", encoding="utf-8", low_memory=False,
                 dtype={"spkid": str})
good = df["condition_code"].fillna(0) < 7
df = df[good & (df["best_dv_kms"] <= 50)].reset_index(drop=True)

N_BENCH = 300                       # сколько астероидов сравниваем
rng = np.random.default_rng(7)
idx_bench = rng.choice(len(df), N_BENCH, replace=False)
bench = df.iloc[idx_bench].reset_index(drop=True)
rest = df.drop(idx_bench).reset_index(drop=True)
print(f"Астероидов для сравнения: {N_BENCH}, для обучения сети: {len(rest)}")

FEATURES = ["a_au", "e", "i_deg", "H", "diameter_km"]

# ---------------------------------------------------------------------------
# 3. Точный расчёт: сетка дат × Ламберт (круговая миссия туда-обратно)
# ---------------------------------------------------------------------------
DEP0 = 2462866.5                   # 2028-01-01 (JD)
DEP_STEP = 30.0                    # даты старта каждые 30 дней (как в ЛР 5-6)
N_DEP = 12
OUT_DURS = [280.0, 340.0, 400.0, 460.0, 520.0, 580.0, 640.0]  # перелёт туда, сут
STAY = 30.0
RET_DURS = [280.0, 340.0, 400.0, 460.0]                       # возврат, сут

A = bench["a_au"].values.astype(float)
E = bench["e"].values.astype(float)
I = bench["i_deg"].values.astype(float)
OM = bench["om_deg"].values.astype(float)
W = bench["w_deg"].values.astype(float)
MA = bench["ma_deg"].values.astype(float)
EP = bench["epoch_jd"].values.astype(float)

t0 = time.perf_counter()
lambert_calls = 0
best_dv = np.full(N_BENCH, np.inf)
for d in range(N_DEP):
    dep_jd = DEP0 + d * DEP_STEP
    R_e, V_e = elements_to_state(
        np.full(N_BENCH, EARTH_EL["a_au"]), np.full(N_BENCH, EARTH_EL["e"]),
        np.full(N_BENCH, EARTH_EL["i_deg"]), np.full(N_BENCH, EARTH_EL["om_deg"]),
        np.full(N_BENCH, EARTH_EL["w_deg"]), np.full(N_BENCH, EARTH_EL["ma_deg"]),
        np.full(N_BENCH, EARTH_EL["epoch_jd"]), np.full(N_BENCH, dep_jd))
    for dur_out in OUT_DURS:
        arr_jd = dep_jd + dur_out
        R_a, V_a = elements_to_state(A, E, I, OM, W, MA, EP,
                                     np.full(N_BENCH, arr_jd))
        v1, v2 = lambert_izzo(MU_SUN, R_e, R_a, np.full(N_BENCH, dur_out * DAY_S))
        lambert_calls += 1
        dv_out = dv_from_leo(np.linalg.norm(v1 - V_e, axis=1))
        dv_arr = np.linalg.norm(v2 - V_a, axis=1)
        for dur_ret in RET_DURS:
            ret_dep_jd = arr_jd + STAY
            R_e2, V_e2 = elements_to_state(
                np.full(N_BENCH, EARTH_EL["a_au"]), np.full(N_BENCH, EARTH_EL["e"]),
                np.full(N_BENCH, EARTH_EL["i_deg"]), np.full(N_BENCH, EARTH_EL["om_deg"]),
                np.full(N_BENCH, EARTH_EL["w_deg"]), np.full(N_BENCH, EARTH_EL["ma_deg"]),
                np.full(N_BENCH, EARTH_EL["epoch_jd"]), np.full(N_BENCH, ret_dep_jd + dur_ret))
            R_a2, V_a2 = elements_to_state(A, E, I, OM, W, MA, EP,
                                           np.full(N_BENCH, ret_dep_jd))
            vr1, vr2 = lambert_izzo(MU_SUN, R_a2, R_e2,
                                    np.full(N_BENCH, dur_ret * DAY_S))
            lambert_calls += 1
            dv_ret = np.linalg.norm(vr1 - V_a2, axis=1)
            total = dv_out + dv_arr + dv_ret
            best_dv = np.minimum(best_dv, total)
t_lambert = time.perf_counter() - t0
ok_lambert = np.isfinite(best_dv)
print(f"\n[Ламберт] {lambert_calls} векторных решений (сетка {N_DEP}×"
      f"{len(OUT_DURS)}×{len(RET_DURS)}) на {N_BENCH} астероидов: "
      f"{t_lambert:.2f} с ({t_lambert / N_BENCH * 1000:.1f} мс/астероид)")

# ---------------------------------------------------------------------------
# 4. Нейросеть (архитектура ЛР 9-10): обучение + предсказание
# ---------------------------------------------------------------------------
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
tf.random.set_seed(42)

X_all = rest[FEATURES].values.astype(float)
y_all = rest["best_dv_kms"].values.astype(float)
X_tr, X_val, y_tr, y_val = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_val_s = scaler.transform(X_val)
X_bench_s = scaler.transform(bench[FEATURES].values.astype(float))

t_train0 = time.perf_counter()
model = keras.Sequential([
    layers.Input(shape=(5,)),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.1),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="linear"),
])
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
              loss="mse", metrics=["mae"])
model.fit(X_tr_s, y_tr, validation_data=(X_val_s, y_val),
          epochs=60, batch_size=256, verbose=0)
t_train = time.perf_counter() - t_train0

# время предсказания: усредняем по 50 повторам для устойчивости
model.predict(X_bench_s, verbose=0)
t_p0 = time.perf_counter()
for _ in range(50):
    y_nn = model.predict(X_bench_s, verbose=0).ravel()
t_predict = (time.perf_counter() - t_p0) / 50
print(f"[Нейросеть] обучение (разово): {t_train:.1f} с; предсказание для "
      f"{N_BENCH} астероидов: {t_predict * 1000:.1f} мс "
      f"({t_predict / N_BENCH * 1e6:.1f} мкс/астероид)")

# ---------------------------------------------------------------------------
# 5. Расхождение ответов нейросети и эталона (Ламберт)
# ---------------------------------------------------------------------------
from sklearn.metrics import r2_score as _r2

mask = ok_lambert & np.isfinite(y_nn)
ref = best_dv[mask]
pred = y_nn[mask]
err = pred - ref
print(f"\n[Расхождение НС vs эталон] сошлось объектов: {mask.sum()}/{N_BENCH}")
print(f"MAE           = {np.mean(np.abs(err)):.2f} км/с")
print(f"RMSE          = {np.sqrt(np.mean(err ** 2)):.2f} км/с")
print(f"Медиана |Δ|   = {np.median(np.abs(err)):.2f} км/с")
print(f"Максимум |Δ|  = {np.max(np.abs(err)):.2f} км/с")
print(f"Среднее Δ (смещение) = {np.mean(err):+.2f} км/с")
print(f"R2 (НС против Ламберта) = {_r2(ref, pred):.3f}")
for tol in (1.0, 2.0, 5.0):
    print(f"в пределах ±{tol:.0f} км/с: {(np.abs(err) <= tol).mean() * 100:.1f} %")

fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
ax1.scatter(ref, pred, s=10, alpha=0.6, color="seagreen")
lim = [0, max(ref.max(), pred.max()) * 1.05]
ax1.plot(lim, lim, "r--", lw=1.5)
ax1.set_xlabel("Ламберт (эталон), км/с")
ax1.set_ylabel("Нейросеть, км/с")
ax1.set_title(f"Эталон против НС: MAE = {np.mean(np.abs(err)):.2f} км/с")
ax1.grid(alpha=0.3)
ax2.hist(err, bins=40, color="steelblue")
ax2.axvline(0, color="r", ls="--")
ax2.set_xlabel("Ошибка НС (прогноз − эталон), км/с")
ax2.set_ylabel("число астероидов")
ax2.set_title("Распределение ошибки")
ax2.grid(alpha=0.3)
plt.tight_layout()
out_png2 = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "расхождение_НС_и_Ламберта.png")
plt.savefig(out_png2, dpi=130)
print(f"График расхождения сохранён: {out_png2}")

# ---------------------------------------------------------------------------
# 6. Итоги и график скорости
# ---------------------------------------------------------------------------
# предсказание на большой выборке (почти весь каталог) — один batch
X_rest_s = scaler.transform(rest[FEATURES].values.astype(float))
model.predict(X_rest_s, verbose=0)
t_p0 = time.perf_counter()
for _ in range(10):
    model.predict(X_rest_s, verbose=0)
t_rest = (time.perf_counter() - t_p0) / 10
print(f"[Нейросеть] предсказание для {len(rest):,} астероидов: "
      f"{t_rest * 1000:.0f} мс ({t_rest / len(rest) * 1e6:.2f} мкс/астероид)")

# оценка «производственной» сетки из ЛР 5-6 (12 дат × 13 длительностей
# туда × 13 обратно ≈ 2000 решений Ламберта на объект)
per_obj_prod = t_lambert / N_BENCH * (12 * 13 * 13) / (N_DEP * len(OUT_DURS) * len(RET_DURS))
t_cat_lambert = per_obj_prod * 43119
t_cat_nn = t_rest / len(rest) * 43119
print("\n================ ИТОГ ================")
print(f"Ламберт, бенчмарк-сетка:  {t_lambert:7.2f} с  на {N_BENCH} астероидов "
      f"({t_lambert / N_BENCH * 1000:.1f} мс/объект)")
print(f"Ламберт, сетка ЛР 5-6:    ~{per_obj_prod * 1000:5.1f} мс/объект "
      f"→ весь каталог (43 119) ≈ {t_cat_lambert / 60:.0f} мин")
print(f"Нейросеть:                {t_predict * 1000:6.1f} мс на {N_BENCH}; "
      f"{t_rest * 1000:5.0f} мс на {len(rest):,}; "
      f"весь каталог ≈ {t_cat_nn * 1000:.0f} мс")
print(f"Ускорение на 300 объектах: ≈ {t_lambert / max(t_predict, 1e-9):,.0f}× "
      f"(бенчмарк-сетка)")
print(f"Ускорение на всём каталоге (сетка ЛР 5-6): "
      f"≈ {t_cat_lambert / max(t_cat_nn, 1e-9):,.0f}×")
print(f"Обучение сети — разово: {t_train:.1f} с (потом не нужно)")
print("Примечание: сеть даёт оценку с MAE ≈ 3 км/с — для фильтра целей"
      " (A-03), а Ламберт — точное значение для финального расчёта.")

fig, ax = plt.subplots(figsize=(8, 4))
names = ["Ламберт (весь каталог, ≈33 мин)", "Нейросеть (весь каталог, ≈1.5 с)"]
times = [t_cat_lambert * 1000, t_cat_nn * 1000]
bars = ax.bar(names, times, color=["steelblue", "seagreen"])
ax.set_yscale("log")
ax.set_ylabel("Время, мс (лог. шкала)")
ax.set_title("Расчёт Δv для всего каталога (43 119 астероидов)\n"
             f"ускорение ≈ {t_cat_lambert / max(t_cat_nn, 1e-9):,.0f}×")
for b, v in zip(bars, times):
    label = f"≈{v / 60000:.0f} мин" if v >= 60000 else f"≈{v / 1000:.1f} с"
    ax.text(b.get_x() + b.get_width() / 2, v * 1.3, label,
            ha="center", fontsize=11)
plt.tight_layout()
out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "сравнение_скорости.png")
plt.savefig(out_png, dpi=130)
print(f"График сохранён: {out_png}")
