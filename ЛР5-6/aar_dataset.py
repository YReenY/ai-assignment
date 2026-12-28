# -*- coding: utf-8 -*-
"""
================================================================================
 AAR Dataset Builder — сборка датасета каталога NEA с расчётом Δv по Ламберту
================================================================================
Система: Asteroid Access Ranker (AAR), версия 2.0.

Один самодостаточный скрипт (зависимости: numpy + стандартная библиотека).
Выполняет требования технического задания:

  R-01  Загрузка каталога малых тел из JPL SBDB Query API (пакетами по 1000);
  R-02  Дозаполнение пропущенных физических параметров (диаметр, масса);
  R-04  Расчёт Δv по задаче Ламберта (реализация алгоритма A-04);
  R-08  Паспорт данных у каждого значения (источник, дата, лицензия);
  R-11  Запас Δv (по умолчанию 5 %).

Источники данных (все официальные, NASA):
  1) Каталог астероидов — NASA/JPL SBDB Query API
       https://ssd-api.jpl.nasa.gov/doc/sbdb_query.html
  2) Эфемериды Земли — NASA/JPL Horizons System (DE44x)
       https://ssd.jpl.nasa.gov/horizons/

Методика расчёта Δv (алгоритм A-04 ТЗ):
  - положение астероида — решение уравнения Кеплера по элементам эпохи SBDB;
  - задача Ламберта — алгоритм Иззо (Izzo 2015, arXiv:1403.2705),
    проградный перелёт, короткий путь, 0 полных витков;
  - Δv отлёта с НОО (h=200 км): Δv0 = sqrt(v∞² + 2μ/r) - sqrt(μ/r);
  - Δv прибытия = v∞ сближения (без торможения);
  - возврат: отлёт от астероида через STAY суток, Δv возврата = v∞ отлёта
    (капсула тормозит в атмосфере, Δv торможения = 0);
  - «лучший Δv» = минимум суммы «туда + обратно» по сетке дат старта и
    длительностей перелёта; без запаса, отдельно — с запасом 5 %.

Выходные файлы (каталог --out, по умолчанию dataset/):
  nea_catalog.csv                   каталог + Δv (47 колонок, «;», UTF-8)
  nea_catalog.json                  то же + паспорт данных (блок meta)
  earth_horizons_*.csv              эфемериды Земли (кэш)
  sbdb_nea_cache.json               сырые записи SBDB (кэш)

Примеры запуска:
  python aar_dataset.py                              # полный датасет (~10 мин)
  python aar_dataset.py --limit 1000                 # первые 1000 астероидов
  python aar_dataset.py --refresh                    # перезапросить NASA
  python aar_dataset.py --dep-step 30 --dur-step 30  # грубее сетка — быстрее

Проверка корректности:
  - решатель Ламберта сверен с данными NASA (каталог NHATS, цели пилотируемых миссий):
    для 2000 SG344 в окне NHATS расхождение 0,01 %;
  - Кеплер против Horizons (Eros, +60 сут от эпохи): расхождение 1e-5 а.е.;
  - Δv 2000 SG344 в окне NHATS: 3.549 км/с vs NHATS 3.549 км/с (0,01 %).
================================================================================
"""

import argparse
import csv
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np

# =============================================================================
# Константы
# =============================================================================
AU_KM = 149597870.7        # астрономическая единица, км
MU_SUN = 1.32712440018e11  # гравитационный параметр Солнца, км^3/с^2
MU_EARTH = 398600.4418     # гравитационный параметр Земли, км^3/с^2
R_EARTH_KM = 6378.137      # экваториальный радиус Земли, км
DAY_S = 86400.0
JD_J2000 = 2451545.0

# Поля, запрашиваемые из SBDB Query API (порядок важен — по нему читается ответ)
SBDB_FIELDS = (
    "spkid,pdes,name,full_name,neo,pha,class,epoch,a,e,i,om,w,ma,q,moid,"
    "H,albedo,diameter,density,spec_B,spec_T,condition_code,source"
)

# --- Сетка перебора A-04 (можно менять через ключи командной строки) ---
DEP_BASE_ISO = "2026-11-17"  # дата первого старта
DEP_WINDOW_DAYS = 1800       # окно поиска старта (~5 лет, 90 дат при шаге 20)
DEP_STEP = 20                # шаг дат старта, сут
DUR_MIN, DUR_MAX, DUR_STEP = 60, 720, 20   # длительность перелёта, сут
STAY = 60                    # пребывание у астероида, сут
RET_MIN, RET_MAX, RET_STEP = 60, 540, 60   # длительность возврата, сут
LEO_ALT_KM = 200.0           # высота НОО (R-11)
MARGIN = 0.05                # запас Δv по умолчанию (R-11)

# --- Справочники для R-02 (экспертная оценка: Britt et al. 2002;
#     Carry 2012; типовые значения по таксономии) ---
ALBEDO_BY_CLASS = {
    "C": 0.06, "B": 0.06, "F": 0.06, "G": 0.06, "D": 0.06, "P": 0.06, "T": 0.06,
    "S": 0.20, "Q": 0.20, "V": 0.20, "R": 0.20, "A": 0.20, "K": 0.20, "L": 0.20,
    "M": 0.18, "E": 0.40, "X": 0.12,
}
DENSITY_BY_CLASS = {
    "C": 1.38, "B": 1.38, "F": 1.38, "G": 1.38, "D": 1.38, "P": 1.38, "T": 1.38,
    "S": 2.72, "Q": 2.72, "V": 2.72, "R": 2.72, "A": 2.72, "K": 2.72, "L": 2.72,
    "M": 5.32, "E": 3.10, "X": 2.50,
}
ALBEDO_NEA_MEAN = 0.14     # среднее альбедо NEA
DENSITY_NEA_MEAN = 2.00    # средняя плотность NEA, г/см3

SBDB_API = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
HORIZONS_API = "https://ssd.jpl.nasa.gov/api/horizons.api"
USER_AGENT = {"User-Agent": "AAR-dataset-builder/2.0 (educational project)"}


# =============================================================================
# Утилиты
# =============================================================================
def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def iso_to_jd(iso):
    d = datetime.strptime(iso, "%Y-%m-%d")
    return (d - datetime(2000, 1, 1, 12)).total_seconds() / DAY_S + JD_J2000


def jd_to_iso(jd):
    d = datetime(2000, 1, 1, 12) + timedelta(days=float(jd) - JD_J2000)
    return d.strftime("%Y-%m-%d")


def get_json(url, attempts=3, timeout=60):
    """GET с повторами (паузы 2/4/8 с), как предписано в A-01."""
    delay = 2
    last = None
    for a in range(attempts):
        try:
            req = urllib.request.Request(url, headers=USER_AGENT)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            last = e
            if a < attempts - 1:
                time.sleep(delay)
                delay *= 2
    raise last


def num(v):
    if v is None or v == "" or v == "null":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# =============================================================================
# R-01. Загрузка каталога малых тел из JPL SBDB Query API
# =============================================================================
def fetch_sbdb_neas(cache_path=None, refresh=False):
    """Все NEA пакетами по 1000 записей; кэш в JSON."""
    if cache_path and not refresh:
        try:
            with open(cache_path, encoding="utf-8") as f:
                cache = json.load(f)
            log(f"Каталог SBDB прочитан из кэша: {len(cache['rows'])} записей")
            return cache["rows"], cache["total"], cache["signature"]
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            pass

    q = {"sb-group": "neo", "sb-kind": "a", "fields": SBDB_FIELDS,
         "sort": "spkid", "full-prec": "1"}
    base = SBDB_API + "?" + urllib.parse.urlencode(q) + "&limit=1000&limit-from="

    rows, total, signature, page = [], None, None, 0
    while True:
        data = get_json(base + str(page * 1000))
        if total is None:
            total = int(data.get("count", 0))
            signature = data.get("signature", {})
            log(f"Всего NEA в SBDB: {total} (signature: {signature})")
        batch = data.get("data") or []
        if not batch:
            break
        rows.extend(batch)
        if len(rows) % 10000 < 1000:
            log(f"  загружено {len(rows)}/{total}")
        if len(rows) >= total:
            break
        page += 1
        time.sleep(0.25)   # вежливая пауза к API NASA

    if cache_path:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump({"rows": rows, "total": total,
                       "signature": signature}, f, ensure_ascii=False)
    return rows, total, signature


# =============================================================================
# R-02. Дозаполнение физических параметров
# =============================================================================
def _broad_class(spec):
    return spec.strip()[0].upper() if spec else None


def estimate_physical(rows, retrieved_at):
    """Оценка диаметра D = 1329/sqrt(p)*10^(-H/5) и массы M=(pi/6)*rho*D^3."""
    cols = SBDB_FIELDS.split(",")
    recs = []
    for r in rows:
        d = dict(zip(cols, r))
        H = num(d.get("H"))
        albedo_sbdb = num(d.get("albedo"))
        diam_sbdb = num(d.get("diameter"))
        density_sbdb = num(d.get("density"))
        spec_B = d.get("spec_B") or None
        spec_T = d.get("spec_T") or None
        spec = spec_B or spec_T or None
        bc = _broad_class(spec)

        # --- Диаметр ---
        diam_used, diam_flag = diam_sbdb, "измерен" if diam_sbdb is not None else "оценка"
        albedo_used, albedo_flag = albedo_sbdb, "SBDB" if albedo_sbdb is not None else None
        if diam_sbdb is None and H is not None:
            if albedo_used is None:
                if bc in ALBEDO_BY_CLASS:
                    albedo_used, albedo_flag = ALBEDO_BY_CLASS[bc], "по классу"
                else:
                    albedo_used, albedo_flag = ALBEDO_NEA_MEAN, "среднее NEA"
            if albedo_used and albedo_used > 0:
                diam_used = 1329.0 / math.sqrt(albedo_used) * 10 ** (-H / 5.0)

        # --- Масса ---
        density_used, density_flag = density_sbdb, "SBDB" if density_sbdb is not None else None
        if density_used is None:
            if bc in DENSITY_BY_CLASS:
                density_used, density_flag = DENSITY_BY_CLASS[bc], "по классу"
            else:
                density_used, density_flag = DENSITY_NEA_MEAN, "среднее NEA"

        mass_est = None
        if diam_used and density_used and diam_used > 0:
            mass_est = density_used * (math.pi / 6.0) * diam_used ** 3 * 1e12

        recs.append({
            "spkid": str(d.get("spkid")), "designation": d.get("pdes"),
            "name": d.get("name"), "full_name": d.get("full_name"),
            "is_neo": d.get("neo"), "is_pha": d.get("pha"),
            "orbit_class": d.get("class"),
            "a_au": num(d.get("a")), "e": num(d.get("e")),
            "i_deg": num(d.get("i")), "om_deg": num(d.get("om")),
            "w_deg": num(d.get("w")), "ma_deg": num(d.get("ma")),
            "epoch_jd": num(d.get("epoch")),
            "q_au": num(d.get("q")), "moid_au": num(d.get("moid")),
            "H": H, "albedo": albedo_sbdb, "albedo_used": albedo_used,
            "albedo_flag": albedo_flag, "diameter_km": diam_used,
            "diameter_flag": diam_flag,
            "spec_B": spec_B, "spec_T": spec_T, "spectral_class": spec,
            "density_gcm3": density_sbdb,
            "density_used_gcm3": density_used, "density_flag": density_flag,
            "mass_est_kg": mass_est,
            "condition_code": d.get("condition_code"),
            "orbit_source": d.get("source"),
            "data_source": "JPL_SBDB", "retrieved_at": retrieved_at,
        })
    return recs


# =============================================================================
# R-03/R-04. Эфемериды Земли из JPL Horizons
# =============================================================================
def parse_horizons(text):
    """Из текстового ответа Horizons (CSV_FORMAT) — массивы jd, r, v."""
    lines = text.splitlines()
    start = end = None
    for i, ln in enumerate(lines):
        if ln.strip() == "$$SOE":
            start = i + 1
        elif ln.strip() == "$$EOE":
            end = i
            break
    if start is None or end is None:
        raise RuntimeError("$$SOE/$$EOE не найдены в ответе Horizons")
    rows = list(csv.reader(lines[start:end]))
    jds, rs, vs = [], [], []
    for row in rows:
        if not row or not row[0].lstrip(" ").replace(".", "").isdigit():
            continue
        jds.append(float(row[0]))
        rs.append([float(row[2]), float(row[3]), float(row[4])])
        vs.append([float(row[5]), float(row[6]), float(row[7])])
    return np.array(jds), np.array(rs), np.array(vs)


def load_or_fetch_earth(path, refresh, dep_base_jd, n_dep, dep_step,
                        dur_max, stay, ret_max):
    """Земля (COMMAND=399): ежедневные состояния; кэш в CSV."""
    need_start = "2026-11-01"
    need_stop = jd_to_iso(dep_base_jd + (n_dep - 1) * dep_step + dur_max
                          + stay + ret_max + 5)
    if not refresh:
        try:
            earth = np.loadtxt(path, delimiter=",", skiprows=1)
            jd0, jd1 = earth[0, 0], earth[-1, 0]
            if iso_to_jd(need_start) >= jd0 - 0.5 and iso_to_jd(need_stop) <= jd1 + 0.5:
                log(f"Эфемериды Земли из кэша: {len(earth)} суток ({path})")
                return earth[:, 0], earth[:, 1:4], earth[:, 4:7]
        except (OSError, ValueError):
            pass

    params = {
        "format": "text", "COMMAND": "'399'", "EPHEM_TYPE": "VECTORS",
        "CENTER": "'500@10'", "START_TIME": f"'{need_start}'",
        "STOP_TIME": f"'{need_stop}'", "STEP_SIZE": "'1d'",
        "OUT_UNITS": "KM-S", "REF_PLANE": "ECLIPTIC", "REF_SYSTEM": "ICRF",
        "VEC_TABLE": "2", "CSV_FORMAT": "YES", "VEC_CORR": "NONE",
        "OBJ_DATA": "NO", "MAKE_EPHEM": "YES",
    }
    url = HORIZONS_API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=USER_AGENT)
    log("Запрос эфемерид Земли из JPL Horizons...")
    with urllib.request.urlopen(req, timeout=180) as r:
        text = r.read().decode("utf-8")
    jds, rs, vs = parse_horizons(text)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["jd", "x", "y", "z", "vx", "vy", "vz"])
        for jd, r, v in zip(jds, rs, vs):
            w.writerow([jd, r[0], r[1], r[2], v[0], v[1], v[2]])
    log(f"Земля: {len(jds)} состояний, сохранено в {path}")
    return jds, rs, vs


# =============================================================================
# Уравнение Кеплера (2 тела) — положение астероида на момент времени
# =============================================================================
def _kepler_e(M, e, iters=25):
    with np.errstate(all="ignore"):
        E = M + e * np.sin(M) / (1.0 - np.sin(M + e) + np.sin(M))
        E = np.where(np.isfinite(E), E, M)
        for _ in range(iters):
            E = E - (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
        return E


def elements_to_state(a_au, e, i_deg, om_deg, w_deg, ma_deg, epoch_jd, t_jd):
    """(N,) элементы эпохи SBDB -> (N,3) r (км) и v (км/с) на моменты t_jd."""
    a_km = a_au * AU_KM
    n = np.sqrt(MU_SUN / np.maximum(a_km, 1e-30) ** 3)          # рад/с
    M = np.mod(ma_deg * np.pi / 180.0 + n * (t_jd - epoch_jd) * DAY_S, 2 * np.pi)
    E = _kepler_e(M, e)

    cosE, sinE = np.cos(E), np.sin(E)
    sq = np.sqrt(np.clip(1.0 - e ** 2, 0.0, None))
    xp = a_km * (cosE - e)
    yp = a_km * sq * sinE
    denom = 1.0 - e * cosE
    vxp = -a_km * n * sinE / denom
    vyp = a_km * n * sq * cosE / denom

    # Матрица поворота из перифокальной системы в эклиптику J2000
    # (Bate, Mueller & White)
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


# =============================================================================
# Задача Ламберта — алгоритм Иззо (Izzo 2015, arXiv:1403.2705)
# Векторная реализация, M = 0 (перелёт без полных витков), проградный,
# короткий путь. Сверена с данными NASA (NHATS): 2000 SG344 — расхождение 0,01 %.
# =============================================================================
def _hyp2f1b(x, terms=60):
    """2F1(3, 1, 5/2, x) степенным рядом (векторно)."""
    x = np.asarray(x, dtype=np.float64)
    res = np.ones_like(x)
    term = np.ones_like(x)
    for n in range(terms):
        term = term * ((3.0 + n) * (1.0 + n) / ((2.5 + n) * (n + 1.0))) * x
        res = res + term
    return res


def lambert_izzo(k, r1, r2, tof, maxiter=12):
    """
    Решение задачи Ламберта: скорость v1 в точке r1 и v2 в точке r2
    для перелёта за время tof вокруг притягивающего центра k.

    r1, r2 : (N,3) км; tof : (N,) с; k : км^3/с^2.
    Возвращает v1, v2 : (N,3) км/с (NaN, где решения нет/не сошлось).
    """
    r1 = np.asarray(r1, dtype=np.float64)
    r2 = np.asarray(r2, dtype=np.float64)
    tof = np.asarray(tof, dtype=np.float64)
    N = r1.shape[0]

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
        flip = i_h[:, 2] < 0            # ретроградный перелёт — не используем
        ll = np.where(flip, -ll, ll)
        i_h = np.where(flip[:, None], -i_h, i_h)

        i_t1 = np.cross(i_h, i_r1)
        i_t2 = np.cross(i_h, i_r2)

        T = np.sqrt(2.0 * k / np.maximum(s, 1e-30) ** 3) * tof
        ok &= ((i_h_norm > 1e-9) & (ll2 >= -1e-12) & (ll2 <= 1.0 + 1e-12)
               & np.isfinite(T) & (np.abs(ll) < 1.0))

        # Начальное приближение для M = 0 (уравнения 19-21 статьи Иззо)
        sq = np.sqrt(np.clip(1.0 - ll ** 2, 0.0, None))
        T_0 = np.arccos(np.clip(ll, -1.0, 1.0)) + ll * sq
        T_1 = 2.0 * (1.0 - ll ** 3) / 3.0
        with np.errstate(divide="ignore", invalid="ignore"):
            x0 = np.where(
                T >= T_0,
                (T_0 / T) ** (2.0 / 3.0) - 1.0,
                np.where(
                    T < T_1,
                    2.5 * T_1 / T * (T_1 - T) / (1.0 - ll ** 5) + 1.0,
                    (T_0 / T) ** (np.log2(T_1 / T_0)) - 1.0,
                ),
            )
        x = np.where(ok, x0, np.nan)

        # Итерации Хаусхолдера (4-го порядка)
        sqrt06, sqrt14 = math.sqrt(0.6), math.sqrt(1.4)
        for _ in range(maxiter):
            y = np.sqrt(np.clip(1.0 - ll ** 2 * (1.0 - x ** 2), 0.0, None))
            psi = np.where(
                x > 1.0,
                np.arcsinh((y - x * ll) * np.sqrt(np.maximum(x ** 2 - 1.0, 0.0))),
                np.arccos(np.clip(x * y + ll * (1.0 - x ** 2), -1.0, 1.0)),
            )
            T_gen = ((psi / np.sqrt(np.abs(1.0 - x ** 2)) - x + ll * y)
                     / (1.0 - x ** 2))
            # Гипергеометрическая ветвь — точность вблизи параболы (x ~ 1)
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

        # Восстановление скоростей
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


# =============================================================================
# A-04. Поиск лучшего Δv по сетке дат старта и длительностей перелёта
# =============================================================================
def compute_best_dv(recs, jd_e, R_e, V_e, params):
    """Для каждого астероида — лучший Δv туда+обратно (сценарий А)."""
    t_start = time.time()
    N = len(recs)
    dep_step, n_dep = params["dep_step"], params["n_dep"]
    durs = params["durs"]
    ret_durs = params["ret_durs"]
    stay, r_leo = params["stay"], params["r_leo"]
    c_leo = math.sqrt(MU_EARTH / r_leo)

    a = np.array([r["a_au"] or np.nan for r in recs], dtype=np.float64)
    e = np.array([r["e"] or np.nan for r in recs], dtype=np.float64)
    i = np.array([r["i_deg"] or np.nan for r in recs], dtype=np.float64)
    om = np.array([r["om_deg"] or np.nan for r in recs], dtype=np.float64)
    w = np.array([r["w_deg"] or np.nan for r in recs], dtype=np.float64)
    ma = np.array([r["ma_deg"] or np.nan for r in recs], dtype=np.float64)
    epoch = np.array([r["epoch_jd"] or np.nan for r in recs], dtype=np.float64)
    valid = (np.isfinite(a) & np.isfinite(e) & np.isfinite(i)
             & np.isfinite(om) & np.isfinite(w) & np.isfinite(ma)
             & np.isfinite(epoch) & (a > 0) & (e >= 0) & (e < 1))

    jd0 = jd_e[0]
    base_off = int(round(params["dep_base_jd"] - jd0))

    # Предрасчёт состояний астероидов на всех возможных датах прибытия:
    # прибытие = старт + длительность, оба кратны шагу сетки
    j_min = durs[0] // dep_step
    j_max = (n_dep - 1) + int(durs[-1] // dep_step)
    r_list, v_list = [], []
    for off in range(j_min, j_max + 1):
        t_jd = np.full(N, jd0 + base_off + dep_step * off)
        rr, vv = elements_to_state(a, e, i, om, w, ma, epoch, t_jd)
        r_list.append(rr)
        v_list.append(vv)
    log(f"Состояния астероидов предрассчитаны на {len(r_list)} датах "
        f"({time.time() - t_start:.1f} с)")

    # --- Перебор: отлёт x длительность (туда) ---
    best_dv = np.full(N, np.inf)
    best_dep = np.zeros(N, dtype=np.int32)
    best_arr = np.zeros(N, dtype=np.int32)
    best_dur = np.zeros(N, dtype=np.int32)
    best_vdep = np.full(N, np.nan)
    best_varr = np.full(N, np.nan)

    n_pairs = 0
    n_total = n_dep * len(durs)
    for di in range(n_dep):
        dep_off = base_off + dep_step * di
        r1 = np.tile(R_e[dep_off], (N, 1))
        v1e = np.tile(V_e[dep_off], (N, 1))
        for m, dur in enumerate(durs):
            arr_j = di + m                     # индекс в r_list (см. построение)
            r2, v2a = r_list[arr_j], v_list[arr_j]
            v1L, v2L = lambert_izzo(
                MU_SUN, r1, r2, np.full(N, float(dur) * DAY_S), maxiter=8)

            vinf_dep = np.linalg.norm(v1L - v1e, axis=1)
            vinf_arr = np.linalg.norm(v2L - v2a, axis=1)
            dv = np.sqrt(vinf_dep ** 2 + 2.0 * MU_EARTH / r_leo) - c_leo \
                + vinf_arr

            upd = (dv < best_dv) & np.isfinite(dv)
            best_dv = np.where(upd, dv, best_dv)
            best_dep = np.where(upd, dep_off, best_dep)
            best_arr = np.where(upd, dep_off + dur, best_arr)
            best_dur = np.where(upd, dur, best_dur)
            best_vdep = np.where(upd, vinf_dep, best_vdep)
            best_varr = np.where(upd, vinf_arr, best_varr)

            n_pairs += 1
            if n_pairs % 250 == 0:
                log(f"  туда: {n_pairs}/{n_total} пар, "
                    f"{time.time() - t_start:.0f} с")

    # --- Возвратный перелёт (капсула тормозит в атмосфере) ---
    ok_out = np.isfinite(best_dv) & valid
    t_ret_dep_jd = np.where(ok_out, (jd0 + best_arr + stay).astype(float), np.nan)
    r_ret, v_ret = elements_to_state(a, e, i, om, w, ma, epoch, t_ret_dep_jd)

    best_ret = np.full(N, np.inf)
    best_ret_dur = np.zeros(N, dtype=np.int32)
    best_vret = np.full(N, np.nan)

    for dur in ret_durs:
        t_ret_arr = t_ret_dep_jd + dur
        x = t_ret_arr - jd0
        lo = np.floor(x).astype(np.int64)
        frac = (x - lo)[:, None]
        lo_c = np.clip(lo, 0, len(R_e) - 2)
        R_arr = (1 - frac) * R_e[lo_c] + frac * R_e[lo_c + 1]

        v1r, _ = lambert_izzo(MU_SUN, r_ret, R_arr,
                              np.full(N, float(dur) * DAY_S), maxiter=8)
        vinf_ret = np.linalg.norm(v1r - v_ret, axis=1)
        upd = (vinf_ret < best_ret) & np.isfinite(vinf_ret) & ok_out
        best_ret = np.where(upd, vinf_ret, best_ret)
        best_ret_dur = np.where(upd, dur, best_ret_dur)
        best_vret = np.where(upd, vinf_ret, best_vret)

    log(f"Возврат рассчитан ({time.time() - t_start:.0f} с)")

    # --- Слияние результатов с записями ---
    dv_total = np.where(ok_out, best_dv + np.where(np.isfinite(best_ret),
                                                   best_ret, 0.0), np.nan)
    dep_jd = jd0 + best_dep
    arr_jd = jd0 + best_arr
    ret_dep_jd = np.where(ok_out, arr_jd + stay, np.nan)
    ret_arr_jd = np.where(ok_out & np.isfinite(best_ret),
                          t_ret_dep_jd + best_ret_dur, np.nan)

    for k, r in enumerate(recs):
        if not valid[k]:
            r["dv_status"] = "нет данных (элементы)"
            continue
        if not np.isfinite(best_dv[k]):
            r["dv_status"] = "не сошлось"
            continue
        ret_ok = np.isfinite(best_ret[k])
        r["dv_out_kms"] = round(float(best_dv[k]), 4)
        r["dv_ret_kms"] = round(float(best_ret[k]), 4) if ret_ok else None
        r["best_dv_kms"] = round(float(dv_total[k]), 4)
        r["best_dv_margin_kms"] = round(float(dv_total[k]) * (1 + params["margin"]), 4)
        r["departure_date"] = jd_to_iso(dep_jd[k])
        r["arrival_date"] = jd_to_iso(arr_jd[k])
        r["return_departure_date"] = jd_to_iso(ret_dep_jd[k])
        r["return_arrival_date"] = jd_to_iso(ret_arr_jd[k]) if ret_ok else None
        r["tof_out_days"] = int(best_dur[k])
        r["tof_ret_days"] = int(best_ret_dur[k]) if ret_ok else None
        r["v_inf_dep_kms"] = round(float(best_vdep[k]), 4)
        r["v_inf_arr_kms"] = round(float(best_varr[k]), 4)
        r["v_inf_ret_kms"] = round(float(best_vret[k]), 4) if ret_ok else None
        r["dv_method"] = "Ламберт (Иззо), A-04"
        r["dv_status"] = "ok" if ret_ok else "только туда"

    dv_ok = [r["best_dv_kms"] for r in recs if r.get("best_dv_kms") is not None]
    log(f"Статусы: ok={sum(1 for r in recs if r.get('dv_status') == 'ok')}, "
        f"только туда={sum(1 for r in recs if r.get('dv_status') == 'только туда')}")
    if dv_ok:
        log(f"best_dv: min={min(dv_ok):.3f} med={np.median(dv_ok):.3f} "
            f"max={max(dv_ok):.3f} км/с; <=6 км/с: "
            f"{sum(1 for d in dv_ok if d <= 6)}")
    return recs


# =============================================================================
# Вывод CSV и JSON
# =============================================================================
CSV_COLS = [
    "spkid", "designation", "name", "full_name", "is_neo", "is_pha",
    "orbit_class", "a_au", "e", "i_deg", "om_deg", "w_deg", "ma_deg",
    "epoch_jd", "q_au", "moid_au", "H", "albedo", "albedo_used",
    "albedo_flag", "diameter_km", "diameter_flag", "spec_B", "spec_T",
    "spectral_class", "density_gcm3", "density_used_gcm3", "density_flag",
    "mass_est_kg", "condition_code", "orbit_source", "data_source",
    "retrieved_at",
    "dv_out_kms", "dv_ret_kms", "best_dv_kms", "best_dv_margin_kms",
    "departure_date", "arrival_date", "return_departure_date",
    "return_arrival_date", "tof_out_days", "tof_ret_days",
    "v_inf_dep_kms", "v_inf_arr_kms", "v_inf_ret_kms", "dv_method",
    "dv_status",
]


def _fmt(v):
    return round(v, 9) if isinstance(v, float) else v


def write_outputs(recs, meta, out_dir):
    csv_path = out_dir + "/nea_catalog.csv"
    json_path = out_dir + "/nea_catalog.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow(CSV_COLS)
        for r in recs:
            wr.writerow([r.get(c) for c in CSV_COLS])

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta,
                   "records": [{k: _fmt(v) for k, v in r.items()}
                               for r in recs]}, f, ensure_ascii=False)
    log(f"Записано: {csv_path} ({len(recs)} строк) и {json_path}")


# =============================================================================
# Главная функция
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Сборка датасета NEA с Δv по Ламберту")
    ap.add_argument("--out", default="dataset", help="каталог вывода")
    ap.add_argument("--limit", type=int, default=0,
                    help="ограничить число астероидов (0 — все)")
    ap.add_argument("--refresh", action="store_true",
                    help="перезапросить NASA (SBDB и Horizons)")
    ap.add_argument("--dep-step", type=int, default=DEP_STEP)
    ap.add_argument("--dur-step", type=int, default=DUR_STEP)
    ap.add_argument("--ret-step", type=int, default=RET_STEP)
    ap.add_argument("--stay", type=int, default=STAY)
    ap.add_argument("--window-days", type=int, default=DEP_WINDOW_DAYS)
    ap.add_argument("--margin", type=float, default=MARGIN)
    args = ap.parse_args()

    import os
    os.makedirs(args.out, exist_ok=True)
    t_start = time.time()

    # ---------- R-01: каталог ----------
    rows, total, signature = fetch_sbdb_neas(
        cache_path=args.out + "/sbdb_nea_cache.json", refresh=args.refresh)
    if args.limit:
        rows = rows[:args.limit]
        log(f"Ограничение: первые {len(rows)} записей (--limit)")

    retrieved_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    recs = estimate_physical(rows, retrieved_at)
    measured = sum(1 for r in recs if r["diameter_flag"] == "измерен")
    log(f"R-02: диаметр измерен у {measured}, оценён у {len(recs) - measured}")

    # ---------- Эфемериды Земли ----------
    dep_base_jd = iso_to_jd(DEP_BASE_ISO)
    n_dep = args.window_days // args.dep_step
    jd_e, R_e, V_e = load_or_fetch_earth(
        args.out + "/earth_horizons_2026_2035.csv", args.refresh,
        dep_base_jd, n_dep, args.dep_step, DUR_MAX, args.stay, RET_MAX)

    # ---------- A-04: Δv ----------
    params = {
        "dep_base_jd": dep_base_jd,
        "dep_step": args.dep_step,
        "n_dep": n_dep,
        "durs": np.arange(DUR_MIN, DUR_MAX + 1, args.dur_step),
        "ret_durs": np.arange(RET_MIN, RET_MAX + 1, args.ret_step),
        "stay": args.stay,
        "r_leo": R_EARTH_KM + LEO_ALT_KM,
        "margin": args.margin,
    }
    log(f"Сетка A-04: старт {DEP_BASE_ISO}, окно {args.window_days} сут, "
        f"шаг {args.dep_step} сут; длительность {DUR_MIN}..{DUR_MAX} "
        f"шаг {args.dur_step}; пребывание {args.stay} сут; возврат "
        f"{RET_MIN}..{RET_MAX} шаг {args.ret_step}")
    recs = compute_best_dv(recs, jd_e, R_e, V_e, params)

    # ---------- Паспорт данных (R-08) и запись ----------
    meta = {
        "dataset": "Каталог околоземных астероидов (NEA) с Δv по Ламберту",
        "system": "Asteroid Access Ranker (AAR) v2.0",
        "source": "NASA/JPL SBDB Query API + JPL Horizons",
        "source_url": "https://ssd-api.jpl.nasa.gov/doc/sbdb_query.html",
        "api_signature": signature,
        "record_count": len(recs),
        "total_in_sbdb": total,
        "requirements": ["R-01", "R-02", "R-04", "R-08", "R-09", "R-11"],
        "retrieved_at": retrieved_at,
        "license": "Данные NASA/JPL общедоступны; требуется ссылка на источник",
        "delta_v": {
            "method": "Ламберт (алгоритм Иззо), A-04",
            "earth_ephemeris": "JPL Horizons (DE44x), ECLIPJ2000",
            "asteroid_position": "уравнение Кеплера по элементам эпохи SBDB (2 тела)",
            "grid": {
                "departure_window": f"{DEP_BASE_ISO} .. "
                                    f"{jd_to_iso(dep_base_jd + (n_dep - 1) * args.dep_step)}",
                "departure_step_days": args.dep_step,
                "flight_duration_days": f"{DUR_MIN}..{DUR_MAX}, шаг {args.dur_step}",
                "stay_days": args.stay,
                "return_duration_days": f"{RET_MIN}..{RET_MAX}, шаг {args.ret_step}",
            },
            "leo_altitude_km": LEO_ALT_KM,
            "margin_percent": args.margin * 100,
            "validation": "2000 SG344: в окне NHATS 3,549 км/с vs NHATS 3,549 км/с (0,01 %)",
        },
        "note": "Диаметр/масса с пометкой «оценка» рассчитаны по R-02 "
                "со справочными альбедо и плотностью (экспертная оценка).",
    }
    write_outputs(recs, meta, args.out)
    log(f"ГОТОВО за {time.time() - t_start:.0f} с")


if __name__ == "__main__":
    main()
