"""Modul 3 & 4 — Model ILP penjadwalan penggantian & mode pengisian (Tahap 2A/2B).

Satu fungsi build_and_solve_ilp membangun model untuk 2A maupun 2B; yang
berbeda hanya c_min dan max_rep.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pandas as pd
import pulp

from . import config
from .tahap1_assignment import MIP_GAP, get_pulp_solver, status_name, var_dicts


def fast_quota(T, fast_ratio=config.FAST_RATIO) -> int:
    return math.floor(round(fast_ratio * T, 9))


def _schedule_frame(df, y, z, C) -> pd.DataFrame:
    sch = df[["t", "C_raw", "delta", "c_norm", "c_fast", "c_rep"]].copy()
    sch["y"] = np.asarray(y, dtype=int)
    sch["z"] = np.asarray(z, dtype=int)
    sch["C"] = np.asarray(C, dtype=float)
    sch["mode"] = np.where(sch["z"] == 1, "Fast", "Normal")
    sch["biaya_charging"] = np.where(sch["z"] == 1, sch["c_fast"], sch["c_norm"])
    sch["biaya_ganti"] = sch["c_rep"] * sch["y"]
    sch["biaya_t"] = sch["biaya_charging"] + sch["biaya_ganti"]
    return sch


def _package(df, y, z, C, status, z_obj, solver, c_min, max_rep, quota, runtime):
    sch = _schedule_frame(df, y, z, C)
    breakdown = {
        "biaya_normal": float((sch["c_norm"] * (1 - sch["z"])).sum()),
        "biaya_fast": float((sch["c_fast"] * sch["z"]).sum()),
        "biaya_ganti": float(sch["biaya_ganti"].sum()),
    }
    return {
        "status": status,
        "Z": float(z_obj),
        "schedule": sch,
        "rep_cycles": sch.loc[sch["y"] == 1, "t"].tolist(),
        "n_rep": int(sch["y"].sum()),
        "n_fast": int(sch["z"].sum()),
        "fast_quota": quota,
        "T": len(df),
        "c_min": c_min,
        "max_rep": max_rep,
        "C_min_tercapai": float(sch["C"].min()),
        "cost_breakdown": breakdown,
        "solver": solver,
        "runtime_s": runtime,
    }


def build_and_solve_ilp(df, c_min=70, max_rep=2, fast_ratio=config.FAST_RATIO,
                        gamma=config.GAMMA, M=config.BIG_M, C0=config.C0,
                        time_limit=120, reset_constraint=True, solver="CBC",
                        fallback="HiGHS", msg=False) -> dict:
    """Bangun dan selesaikan ILP dengan PuLP/CBC.

    df: hasil load_cycle_data (t, delta, c_norm, c_fast, c_rep).
    Variabel: y[t] Binary, z[t] Binary, C[t] Continuous [0, 100].
    Kendala untuk tiap t (C_prev = C0 saat t = 1):
      1  C[t] <= C_prev - d[t] - gamma*z[t] + M*y[t]   (Big-M atas)
      2  C[t] >= C_prev - d[t] - gamma*z[t] - M*y[t]   (Big-M bawah)
      3  C[t] >= 100 - M*(1 - y[t])                    (reset saat ganti)
      4  C[t] <= 100                                   (batas variabel)
      5  C[t] >= c_min                                 (batas aman)
      6  sum(y) <= max_rep                             (kuota ganti)
      7  sum(z) <= floor(fast_ratio*T)                 (kuota fast charging)

    solver: "CBC" (default) atau "HiGHS". Jika solver pertama berhenti tanpa bukti
    optimal (mis. batas waktu), model PuLP yang sama diselesaikan ulang dengan
    `fallback`. Relaksasi Big-M (M = 100) cukup lemah sehingga CBC kadang tidak
    menutup gap dalam 120 detik; HiGHS menutupnya dalam hitungan detik.

    Return: {'status', 'Z', 'schedule': DataFrame(t, y, z, C, biaya_t, ...),
             'rep_cycles', 'n_rep', 'n_fast', 'cost_breakdown', 'solve_log', ...}
    """
    T = len(df)
    quota = fast_quota(T, fast_ratio)
    ts = df["t"].tolist()
    d = dict(zip(ts, df["delta"]))
    cn = dict(zip(ts, df["c_norm"]))
    cf = dict(zip(ts, df["c_fast"]))
    cr = dict(zip(ts, df["c_rep"]))

    m = pulp.LpProblem(f"ILP_cmin{c_min}_rep{max_rep}", pulp.LpMinimize)
    y = var_dicts(m, "y", ts, cat="Binary")
    z = var_dicts(m, "z", ts, cat="Binary")
    C = var_dicts(m, "C", ts, lowBound=0, upBound=C0)   # kendala 4 lewat batas variabel

    m += pulp.lpSum(cn[t] * (1 - z[t]) + cf[t] * z[t] + cr[t] * y[t] for t in ts), "Z2"

    for k, t in enumerate(ts):
        C_prev = C0 if k == 0 else C[ts[k - 1]]
        m += C[t] <= C_prev - d[t] - gamma * z[t] + M * y[t], f"bigM_atas_{t}"
        m += C[t] >= C_prev - d[t] - gamma * z[t] - M * y[t], f"bigM_bawah_{t}"
        if reset_constraint:
            m += C[t] >= C0 - M * (1 - y[t]), f"reset_{t}"
        m += C[t] >= c_min, f"batas_aman_{t}"
    m += pulp.lpSum(y[t] for t in ts) <= max_rep, "kuota_ganti"
    m += pulp.lpSum(z[t] for t in ts) <= quota, "kuota_fast"

    solve_log = []
    used = solver
    t0 = time.perf_counter()
    for used in [solver] + ([fallback] if fallback and fallback != solver else []):
        ts0 = time.perf_counter()
        status = status_name(m.solve(get_pulp_solver(msg=msg, time_limit=time_limit, name=used)))
        obj = pulp.value(m.objective)
        solve_log.append({"solver": used, "status": status,
                          "Z_incumbent": float(obj) if obj is not None else None,
                          "runtime_s": round(time.perf_counter() - ts0, 2)})
        if status in ("Optimal", "Infeasible"):
            break
    runtime = time.perf_counter() - t0
    solver_label = f"PuLP/{used}"

    if status != "Optimal":
        return {"status": status, "Z": float("nan"), "schedule": None, "rep_cycles": [],
                "n_rep": None, "n_fast": None, "fast_quota": quota, "T": T,
                "c_min": c_min, "max_rep": max_rep, "cost_breakdown": None,
                "solver": solver_label, "runtime_s": runtime, "solve_log": solve_log,
                "pesan": (f"Batas aman C_t >= {c_min} tidak dapat dipenuhi dengan kuota "
                          f"ganti {max_rep} kali (status {status}).")}

    yv = [round(y[t].value()) for t in ts]       # solver bisa mengembalikan 0.9999999
    zv = [round(z[t].value()) for t in ts]
    Cv = [C[t].value() for t in ts]
    res = _package(df, yv, zv, Cv, status, pulp.value(m.objective), solver_label,
                   c_min, max_rep, quota, runtime)
    res["model"] = m
    res["solve_log"] = solve_log
    return res


def solve_ilp_scipy(df, c_min=70, max_rep=2, fast_ratio=config.FAST_RATIO,
                    gamma=config.GAMMA, M=config.BIG_M, C0=config.C0,
                    time_limit=120) -> dict:
    """Model yang sama diselesaikan dengan scipy.optimize.milp (HiGHS), untuk cek silang.

    Urutan variabel: [y_1..y_T, z_1..z_T, C_1..C_T].
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    T = len(df)
    quota = fast_quota(T, fast_ratio)
    d = df["delta"].to_numpy(float)
    cn, cf, cr = (df[c].to_numpy(float) for c in ("c_norm", "c_fast", "c_rep"))
    iy, iz, iC = 0, T, 2 * T
    n = 3 * T

    # objektif: sum cn + sum (cf - cn) z + sum cr y  (konstanta sum cn ditambahkan di akhir)
    c = np.zeros(n)
    c[iy:iy + T] = cr
    c[iz:iz + T] = cf - cn

    A = lil_matrix((3 * T + 2, n))
    lb, ub = np.full(3 * T + 2, -np.inf), np.full(3 * T + 2, np.inf)
    r = 0
    for t in range(T):
        # C_t - C_{t-1} + gamma z_t - M y_t <= -d_t      (kendala 1)
        # C_t - C_{t-1} + gamma z_t + M y_t >= -d_t      (kendala 2)
        rhs_shift = C0 if t == 0 else 0.0
        for sign in (-1, +1):
            A[r, iC + t] = 1
            if t > 0:
                A[r, iC + t - 1] = -1
            A[r, iz + t] = gamma
            A[r, iy + t] = sign * M
            if sign < 0:
                ub[r] = -d[t] + rhs_shift
            else:
                lb[r] = -d[t] + rhs_shift
            r += 1
        # C_t - M y_t >= C0 - M    (kendala 3)
        A[r, iC + t] = 1
        A[r, iy + t] = -M
        lb[r] = C0 - M
        r += 1
    A[r, iy:iy + T] = 1; ub[r] = max_rep; r += 1          # kendala 6
    A[r, iz:iz + T] = 1; ub[r] = quota; r += 1            # kendala 7

    integrality = np.r_[np.ones(2 * T), np.zeros(T)]
    bounds = Bounds(np.r_[np.zeros(2 * T), np.full(T, c_min)],   # kendala 5 lewat batas bawah C
                    np.r_[np.ones(2 * T), np.full(T, C0)])
    t0 = time.perf_counter()
    sol = milp(c, constraints=LinearConstraint(A.tocsr(), lb, ub), integrality=integrality,
               bounds=bounds, options={"time_limit": time_limit, "mip_rel_gap": MIP_GAP})
    runtime = time.perf_counter() - t0
    if sol.status != 0:
        return {"status": "Infeasible" if sol.status == 2 else sol.message, "Z": float("nan")}
    x = sol.x
    yv, zv, Cv = np.round(x[iy:iy + T]), np.round(x[iz:iz + T]), x[iC:iC + T]
    return _package(df, yv, zv, Cv, "Optimal", sol.fun + cn.sum(), "scipy.milp/HiGHS",
                    c_min, max_rep, quota, runtime)


def compare_ilp(res_A, res_B, label_A="2A", label_B="2B") -> pd.DataFrame:
    """Baris: siklus ganti, jumlah ganti, jumlah fast charging, proporsi fast (%),
    biaya normal, biaya fast, biaya ganti, Z2. Kolom: 2A, 2B, selisih (B − A)."""
    def row(res):
        bd = res["cost_breakdown"]
        return {
            "Ambang batas aman c_min (%)": res["c_min"],
            "Kuota ganti maksimum": res["max_rep"],
            "Siklus ganti (y_t = 1)": ", ".join(map(str, res["rep_cycles"])) or "-",
            "Jumlah ganti": res["n_rep"],
            "Jumlah fast charging": res["n_fast"],
            "Proporsi fast (%)": 100 * res["n_fast"] / res["T"],
            "Kapasitas minimum tercapai (%)": res["C_min_tercapai"],
            "Biaya normal charging": bd["biaya_normal"],
            "Biaya fast charging": bd["biaya_fast"],
            "Biaya penggantian": bd["biaya_ganti"],
            "Z2 (ribu Rp)": res["Z"],
        }
    a, b = row(res_A), row(res_B)
    out = pd.DataFrame({label_A: a, label_B: b})
    sel = []
    for k in out.index:
        va, vb = a[k], b[k]
        sel.append(vb - va if isinstance(va, (int, float, np.number)) else "")
    out[f"Selisih ({label_B} − {label_A})"] = sel
    out.index.name = "Indikator"
    return out


def sweep_ilp(df, c_min_list=range(70, 81), max_rep_list=(2, 3, 4), time_limit=120,
              solver="HiGHS") -> pd.DataFrame:
    """Jalankan ILP untuk setiap kombinasi (c_min, max_rep).

    Default memakai HiGHS agar 33 run selesai cepat; model PuLP-nya sama.
    Return: tabel c_min, max_rep, status, Z2, n_rep, n_fast, siklus_ganti.
    """
    rows = []
    for mr in max_rep_list:
        for cm in c_min_list:
            r = build_and_solve_ilp(df, c_min=cm, max_rep=mr, time_limit=time_limit,
                                    solver=solver, fallback="CBC")
            rows.append({"c_min": cm, "max_rep": mr, "status": r["status"], "Z2": r["Z"],
                         "n_rep": r["n_rep"], "n_fast": r["n_fast"],
                         "siklus_ganti": ", ".join(map(str, r["rep_cycles"])),
                         "solver": r["solver"],
                         "runtime_s": round(r["runtime_s"], 2)})
    return pd.DataFrame(rows)
