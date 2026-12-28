# -*- coding: utf-8 -*-
"""Общий код для экспериментов по числу эпох (версия 2).

Отличия от версии 1 (которая давала грустный результат):
  * признаки предварительно «винзоризуются» (обрезка хвостов 1–99 %) —
    огромные значения a^2 (до 10^5 у кометоподобных орбит) ломали
    обучение: сеть застревала на предсказании среднего;
  * убраны BatchNormalization-слои (на этих данных с ними сеть
    застревала на val_loss ≈ 38 вместо 15 у базовой);
  * в каждом прогоне для честности обучаются ОБЕ сети: базовая
    (5 признаков, 64→32 — как в ЛР 9-10) и улучшенная (10 признаков,
    128→64→32) — сравнение печатается рядом.
"""

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Баллистика (Кеплер 2 тела + Ламберт-Иззо; сверено с NASA NHATS)
# ---------------------------------------------------------------------------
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


def lambert_reference(bench, n_bench=300):
    DEP0, DEP_STEP, N_DEP = 2462866.5, 30.0, 12
    OUT_DURS = [280.0, 340.0, 400.0, 460.0, 520.0, 580.0, 640.0]
    STAY = 30.0
    RET_DURS = [280.0, 340.0, 400.0, 460.0]
    A = bench["a_au"].values.astype(float)
    E = bench["e"].values.astype(float)
    I = bench["i_deg"].values.astype(float)
    OM = bench["om_deg"].values.astype(float)
    W = bench["w_deg"].values.astype(float)
    MA = bench["ma_deg"].values.astype(float)
    EP = bench["epoch_jd"].values.astype(float)
    best_dv = np.full(n_bench, np.inf)
    for d in range(N_DEP):
        dep_jd = DEP0 + d * DEP_STEP
        R_e, V_e = elements_to_state(
            np.full(n_bench, EARTH_EL["a_au"]), np.full(n_bench, EARTH_EL["e"]),
            np.full(n_bench, EARTH_EL["i_deg"]), np.full(n_bench, EARTH_EL["om_deg"]),
            np.full(n_bench, EARTH_EL["w_deg"]), np.full(n_bench, EARTH_EL["ma_deg"]),
            np.full(n_bench, EARTH_EL["epoch_jd"]), np.full(n_bench, dep_jd))
        for dur_out in OUT_DURS:
            arr_jd = dep_jd + dur_out
            R_a, V_a = elements_to_state(A, E, I, OM, W, MA, EP,
                                         np.full(n_bench, arr_jd))
            v1, v2 = lambert_izzo(MU_SUN, R_e, R_a,
                                  np.full(n_bench, dur_out * DAY_S))
            dv_out = dv_from_leo(np.linalg.norm(v1 - V_e, axis=1))
            dv_arr = np.linalg.norm(v2 - V_a, axis=1)
            for dur_ret in RET_DURS:
                ret_dep_jd = arr_jd + STAY
                R_e2, V_e2 = elements_to_state(
                    np.full(n_bench, EARTH_EL["a_au"]), np.full(n_bench, EARTH_EL["e"]),
                    np.full(n_bench, EARTH_EL["i_deg"]), np.full(n_bench, EARTH_EL["om_deg"]),
                    np.full(n_bench, EARTH_EL["w_deg"]), np.full(n_bench, EARTH_EL["ma_deg"]),
                    np.full(n_bench, EARTH_EL["epoch_jd"]),
                    np.full(n_bench, ret_dep_jd + dur_ret))
                R_a2, V_a2 = elements_to_state(A, E, I, OM, W, MA, EP,
                                               np.full(n_bench, ret_dep_jd))
                vr1, vr2 = lambert_izzo(MU_SUN, R_a2, R_e2,
                                        np.full(n_bench, dur_ret * DAY_S))
                dv_ret = np.linalg.norm(vr1 - V_a2, axis=1)
                best_dv = np.minimum(best_dv, dv_out + dv_arr + dv_ret)
    return best_dv


# ---------------------------------------------------------------------------
# Признаки: базовые + q, moid + полиномы; с винзоризацией хвостов
# ---------------------------------------------------------------------------
BASE_F = ["a_au", "e", "i_deg", "H", "diameter_km"]
EXTRA_F = ["q_au", "moid_au"]

CSV_CANDIDATES = [
    r"C:\Users\Freezen\Desktop\ИИ\nea_catalog.csv",
    "nea_catalog.csv",
]


def winsorize(df_cols, q=0.01):
    out = df_cols.copy()
    for c in out.columns:
        out[c] = out[c].fillna(out[c].median())
        lo, hi = out[c].quantile([q, 1 - q])
        out[c] = out[c].clip(lo, hi)
    return out


def make_features(d):
    X = winsorize(d[BASE_F + EXTRA_F].astype(float))
    X["a2"] = X["a_au"] ** 2
    X["e2"] = X["e"] ** 2
    X["i2"] = X["i_deg"] ** 2
    X["ae"] = X["a_au"] * X["e"]
    return X


def make_features_base(d):
    return winsorize(d[BASE_F].astype(float))


# ---------------------------------------------------------------------------
# Главная функция: обучает ОБЕ сети (базовая и улучшенная) и сравнивает
# ---------------------------------------------------------------------------
def run(n_epochs):
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score, mean_absolute_error
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    np.random.seed(42)
    tf.random.set_seed(42)

    df = pd.read_csv(CSV_CANDIDATES[0], sep=";", encoding="utf-8",
                     low_memory=False, dtype={"spkid": str})
    good = df["condition_code"].fillna(0) < 7
    df = df[good & (df["best_dv_kms"] <= 50)].reset_index(drop=True)

    N_BENCH = 300
    rng = np.random.default_rng(7)
    idx_bench = rng.choice(len(df), N_BENCH, replace=False)
    bench = df.iloc[idx_bench].reset_index(drop=True)
    rest = df.drop(idx_bench).reset_index(drop=True)

    Xb_all = make_features_base(rest)
    Xi_all = make_features(rest)
    y_all = rest["best_dv_kms"].values.astype(float)
    Xb_tr, Xb_te, y_tr, y_te = train_test_split(Xb_all, y_all,
                                                test_size=0.2, random_state=42)
    Xi_tr = Xi_all.loc[Xb_tr.index]
    Xi_te = Xi_all.loc[Xb_te.index]

    sc_b = StandardScaler()
    Xb_tr_s = sc_b.fit_transform(Xb_tr.values)
    Xb_te_s = sc_b.transform(Xb_te.values)
    Xb_bench_s = sc_b.transform(make_features_base(bench).values)
    sc_i = StandardScaler()
    Xi_tr_s = sc_i.fit_transform(Xi_tr.values)
    Xi_te_s = sc_i.transform(Xi_te.values)
    Xi_bench_s = sc_i.transform(make_features(bench).values)

    def base_net():
        m = keras.Sequential([
            layers.Input(shape=(Xb_tr_s.shape[1],)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.1),
            layers.Dense(32, activation="relu"),
            layers.Dense(1, activation="linear"),
        ])
        m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss="mse", metrics=["mae"])
        return m

    def improved_net():
        m = keras.Sequential([
            layers.Input(shape=(Xi_tr_s.shape[1],)),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.15),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.15),
            layers.Dense(32, activation="relu"),
            layers.Dense(1, activation="linear"),
        ])
        m.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                  loss="mse", metrics=["mae"])
        return m

    print(f"Обучение базовой сети ({n_epochs} эпох)...")
    t0 = time.perf_counter()
    mb = base_net()
    mb.fit(Xb_tr_s, y_tr, validation_data=(Xb_te_s, y_te),
           epochs=n_epochs, batch_size=256, verbose=0)
    tb = time.perf_counter() - t0
    print(f"Обучение улучшенной сети ({n_epochs} эпох)...")
    t0 = time.perf_counter()
    mi = improved_net()
    hi = mi.fit(Xi_tr_s, y_tr, validation_data=(Xi_te_s, y_te),
                epochs=n_epochs, batch_size=256, verbose=0)
    ti = time.perf_counter() - t0

    p_b = mb.predict(Xb_te_s, verbose=0).ravel()
    p_i = mi.predict(Xi_te_s, verbose=0).ravel()

    ref = lambert_reference(bench, N_BENCH)
    mask = np.isfinite(ref)
    pb = mb.predict(Xb_bench_s, verbose=0).ravel()[mask]
    pi = mi.predict(Xi_bench_s, verbose=0).ravel()[mask]
    err_b = pb - ref[mask]
    err_i = pi - ref[mask]

    print("\n" + "=" * 58)
    print(f"ЭПОХ: {n_epochs} | обучение: базовая {tb:.0f} с, "
          f"улучшенная {ti:.0f} с")
    print("=" * 58)
    print(f"БАЗОВАЯ (5 призн.):    тест R2={r2_score(y_te, p_b):.3f}, "
          f"MAE={mean_absolute_error(y_te, p_b):.2f} | эталон MAE="
          f"{np.mean(np.abs(err_b)):.2f}, ±5 км/с: "
          f"{(np.abs(err_b) <= 5).mean() * 100:.0f} %")
    print(f"УЛУЧШЕННАЯ (10 призн.): тест R2={r2_score(y_te, p_i):.3f}, "
          f"MAE={mean_absolute_error(y_te, p_i):.2f} | эталон MAE="
          f"{np.mean(np.abs(err_i)):.2f}, R2={r2_score(ref[mask], pi):.3f}, "
          f"±5 км/с: {(np.abs(err_i) <= 5).mean() * 100:.0f} %")
    print(f"val_loss: базовая {mb.evaluate(Xb_te_s, y_te, verbose=0)[0]:.1f} | "
          f"улучшенная {mi.evaluate(Xi_te_s, y_te, verbose=0)[0]:.1f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.plot(hi.history["loss"], label="улучшенная train")
    ax1.plot(hi.history["val_loss"], label="улучшенная val")
    ax1.set_title(f"Кривые обучения улучшенной сети ({n_epochs} эпох)")
    ax1.set_xlabel("эпоха")
    ax1.set_ylabel("MSE")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.scatter(ref[mask], pb, s=10, alpha=0.5, label="базовая",
                color="steelblue")
    ax2.scatter(ref[mask], pi, s=10, alpha=0.5, label="улучшенная",
                color="seagreen")
    lim = [0, max(ref[mask].max(), pi.max()) * 1.05]
    ax2.plot(lim, lim, "r--")
    ax2.set_xlabel("Ламберт (эталон), км/с")
    ax2.set_ylabel("Сеть, км/с")
    ax2.set_title(f"Эталон против сетей ({n_epochs} эпох)")
    ax2.legend()
    ax2.grid(alpha=0.3)
    plt.tight_layout()
    png = os.path.join(HERE, f"эпох_{n_epochs}.png")
    plt.savefig(png, dpi=120)
    plt.close(fig)

    csv_path = os.path.join(HERE, "результаты_эпох.csv")
    new_file = not os.path.exists(csv_path)
    with open(csv_path, "a", encoding="utf-8") as f:
        if new_file:
            f.write("эпох;R2_база;MAE_база;MAE_эталон_база;"
                    "R2_улучш;MAE_улучш;MAE_эталон_улучш;R2_эталон_улучш;"
                    "проц_в_±5_улучш;время_база_с;время_улучш_с\n")
        f.write(f"{n_epochs};{r2_score(y_te, p_b):.4f};"
                f"{mean_absolute_error(y_te, p_b):.3f};"
                f"{np.mean(np.abs(err_b)):.3f};"
                f"{r2_score(y_te, p_i):.4f};"
                f"{mean_absolute_error(y_te, p_i):.3f};"
                f"{np.mean(np.abs(err_i)):.3f};"
                f"{r2_score(ref[mask], pi):.4f};"
                f"{(np.abs(err_i) <= 5).mean() * 100:.1f};{tb:.0f};{ti:.0f}\n")
    print(f"График: {os.path.basename(png)} | строка добавлена в "
          f"результаты_эпох.csv")


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    run(n)
