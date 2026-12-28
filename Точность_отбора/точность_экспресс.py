# -*- coding: utf-8 -*-
"""Эксперимент 3: «Ламберт-экспресс» для первичного отбора.

Физика вместо аппроксимации: быстрая сетка дат (336 решений Ламберта)
против полной сетки из ЛР 5-6 (~2000 решений). Показывает, что точность
первичного отбора ≤ 1 % достигается физическим расчётом, а не сетью.
"""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---- баллистика (та же, что в ЛР 5-6 / сравнение_скорости.py) ----
AU_KM = 149597870.7
DAY_S = 86400.0
MU_SUN = 1.32712440018e11
MU_EARTH = 3.986004418e5
R_EARTH = 6378.137
LEO_ALT = 200.0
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
    r0 = R_EARTH + LEO_ALT
    return np.sqrt(v_inf ** 2 + 2.0 * MU_EARTH / r0) - np.sqrt(MU_EARTH / r0)


def grid_dv(bench, n, dep_step, out_durs, ret_durs, stay):
    A = bench["a_au"].values.astype(float)
    E = bench["e"].values.astype(float)
    I = bench["i_deg"].values.astype(float)
    OM = bench["om_deg"].values.astype(float)
    W = bench["w_deg"].values.astype(float)
    MA = bench["ma_deg"].values.astype(float)
    EP = bench["epoch_jd"].values.astype(float)
    best = np.full(n, np.inf)
    for d in range(12):
        dep_jd = 2462866.5 + d * dep_step
        R_e, V_e = elements_to_state(
            np.full(n, EARTH_EL["a_au"]), np.full(n, EARTH_EL["e"]),
            np.full(n, EARTH_EL["i_deg"]), np.full(n, EARTH_EL["om_deg"]),
            np.full(n, EARTH_EL["w_deg"]), np.full(n, EARTH_EL["ma_deg"]),
            np.full(n, EARTH_EL["epoch_jd"]), np.full(n, dep_jd))
        for dur_out in out_durs:
            arr_jd = dep_jd + dur_out
            R_a, V_a = elements_to_state(A, E, I, OM, W, MA, EP,
                                         np.full(n, arr_jd))
            v1, v2 = lambert_izzo(MU_SUN, R_e, R_a,
                                  np.full(n, dur_out * DAY_S))
            dv_out = dv_from_leo(np.linalg.norm(v1 - V_e, axis=1))
            dv_arr = np.linalg.norm(v2 - V_a, axis=1)
            for dur_ret in ret_durs:
                ret_dep_jd = arr_jd + stay
                R_e2, V_e2 = elements_to_state(
                    np.full(n, EARTH_EL["a_au"]), np.full(n, EARTH_EL["e"]),
                    np.full(n, EARTH_EL["i_deg"]), np.full(n, EARTH_EL["om_deg"]),
                    np.full(n, EARTH_EL["w_deg"]), np.full(n, EARTH_EL["ma_deg"]),
                    np.full(n, EARTH_EL["epoch_jd"]),
                    np.full(n, ret_dep_jd + dur_ret))
                R_a2, V_a2 = elements_to_state(A, E, I, OM, W, MA, EP,
                                               np.full(n, ret_dep_jd))
                vr1, vr2 = lambert_izzo(MU_SUN, R_a2, R_e2,
                                        np.full(n, dur_ret * DAY_S))
                dv_ret = np.linalg.norm(vr1 - V_a2, axis=1)
                best = np.minimum(best, dv_out + dv_arr + dv_ret)
    return best


CSV = r"C:\Users\Freezen\Desktop\ИИ\nea_catalog.csv"
df = pd.read_csv(CSV, sep=";", encoding="utf-8", low_memory=False)
good = df["condition_code"].fillna(0) < 7
df = df[good & (df["best_dv_kms"] <= 50)].reset_index(drop=True)
rng = np.random.default_rng(7)
bench = df.iloc[rng.choice(len(df), 300, replace=False)].reset_index(drop=True)
N = 300

t0 = time.perf_counter()
dv_fast = grid_dv(bench, N, 30.0, [280., 340., 400., 460., 520., 580., 640.],
                  [280., 340., 400., 460.], 30.0)
t_fast = time.perf_counter() - t0

t0 = time.perf_counter()
dv_full = grid_dv(bench, N, 30.0,
                  [280., 310., 340., 370., 400., 430., 460., 490., 520., 550.,
                   580., 610., 640.],
                  [280., 310., 340., 370., 400., 430., 460., 490., 520., 550.,
                   580., 610., 640.], 30.0)
t_full = time.perf_counter() - t0

mask = np.isfinite(dv_fast) & np.isfinite(dv_full)
rel = (dv_fast[mask] - dv_full[mask]) / dv_full[mask] * 100
print("=" * 62)
print("Ламберт-экспресс (336 решений/объект) vs полная сетка (2028)")
print("=" * 62)
print(f"экспресс: {t_fast:.2f} с | полная: {t_full:.2f} с на {N} объектов")
print(f"завышение экспресс-оценки (консервативно, миссия безопасна):")
print(f"  медиана: {np.median(rel):.2f} % | P90: {np.percentile(rel, 90):.2f} %")
print(f"максимальное завышение: {rel.max():.2f} %")
print(f"доля объектов с завышением ≤ 1 %: {(rel <= 1).mean() * 100:.1f} %")
print(f"доля объектов с завышением ≤ 3 %: {(rel <= 3).mean() * 100:.1f} %")
print(f"экспресс НЕ занижает (безопасен): {np.all(rel >= -1e-9)}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(dv_full[mask], dv_fast[mask], s=8, alpha=0.6, color="steelblue")
lim = [0, max(dv_full[mask].max(), dv_fast[mask].max()) * 1.05]
axes[0].plot(lim, lim, "r--")
axes[0].set_xlabel("Полная сетка, км/с")
axes[0].set_ylabel("Экспресс-сетка, км/с")
axes[0].set_title("Ламберт-экспресс против полной сетки")
axes[0].grid(alpha=0.3)
axes[1].hist(np.clip(rel, 0, 10), bins=40, color="steelblue")
axes[1].axvline(1, color="r", ls="--", lw=1.5)
axes[1].set_xlabel("Завышение экспресс-оценки, %")
axes[1].set_title("Консервативность первичного отбора (цель ≤ 1 %)")
axes[1].grid(alpha=0.3)
plt.tight_layout()
here = os.path.dirname(os.path.abspath(__file__))
png = os.path.join(here, "точность_ламберт_экспресс.png")
plt.savefig(png, dpi=130)
print(f"\nграфик: {png}")
