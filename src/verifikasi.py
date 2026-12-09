"""Verifikasi numerik independen dan pencocokan dengan hasil Excel kelompok.

Setiap hasil solver dicek ulang sebelum angkanya masuk laporan. Notebook
memanggil `assert` pada setiap hasil.
"""
from __future__ import annotations

import re

import numpy as np
import openpyxl
import pandas as pd

from . import config
from .tahap1_assignment import enumerate_assignments


# --------------------------------------------------------------------------
# Tahap 1
# --------------------------------------------------------------------------
def brute_force_assignment(cost) -> dict:
    """Coba semua n! permutasi (itertools.permutations); kembalikan Z minimum."""
    allp = enumerate_assignments(cost)
    k = allp["Z"].idxmin()
    return {"Z": float(allp.loc[k, "Z"]), "perm": allp.loc[k, "perm"], "n_perm": len(allp)}


def check_assignment_methods(cost, res_scipy, res_pulp, steps, tol=1e-6) -> pd.DataFrame:
    """Bandingkan Z dari brute force, scipy, PuLP, dan Hungarian manual."""
    bf = brute_force_assignment(cost)
    hung = steps[-1]
    rows = [
        ("Brute force (24 permutasi)", bf["Z"], bf["perm"]),
        ("scipy linear_sum_assignment", res_scipy["Z_scipy"], tuple(res_scipy["scipy_cols"])),
        ("scipy + pemecah seri leksikografis", res_scipy["Z"], tuple(res_scipy["cols"])),
        ("PuLP/CBC", res_pulp["Z"], tuple(res_pulp["cols"])),
        ("Hungarian manual", hung["Z"], tuple(hung["assignment"])),
    ]
    df = pd.DataFrame(rows, columns=["Metode", "Z", "Kolom terpilih per baterai"])
    df["Z sama dengan brute force"] = np.isclose(df["Z"], bf["Z"], atol=tol)
    return df


# --------------------------------------------------------------------------
# Tahap 2
# --------------------------------------------------------------------------
def simulate_capacity(df, y, z, gamma=config.GAMMA, C0=config.C0) -> np.ndarray:
    """Hitung C_t maju dengan rumus piecewise dari y dan z."""
    C, prev = [], C0
    for d, yt, zt in zip(df["delta"], y, z):
        cur = C0 if yt == 1 else prev - d - gamma * zt
        C.append(cur)
        prev = cur
    return np.array(C)


def verify_schedule(df, schedule, c_min, max_rep, fast_quota, Z_solver=None,
                    gamma=config.GAMMA, tol=1e-6) -> dict:
    """Return {'kapasitas_cocok', 'kendala_ok', 'biaya_cocok', 'detail': [...]}."""
    y = schedule["y"].to_numpy(int)
    z = schedule["z"].to_numpy(int)
    C_solver = schedule["C"].to_numpy(float)
    C_sim = simulate_capacity(df, y, z, gamma)
    max_dev = float(np.abs(C_sim - C_solver).max())

    cost = float((df["c_norm"] * (1 - z) + df["c_fast"] * z + df["c_rep"] * y).sum())
    checks = {
        f"C_t >= {c_min} (min simulasi = {C_sim.min():.4f})": bool(C_sim.min() >= c_min - tol),
        "C_t <= 100": bool(C_sim.max() <= 100 + tol),
        f"sum(y) = {y.sum()} <= {max_rep}": bool(y.sum() <= max_rep),
        f"sum(z) = {z.sum()} <= {fast_quota}": bool(z.sum() <= fast_quota),
        "y, z biner": bool(set(np.unique(y)) <= {0, 1} and set(np.unique(z)) <= {0, 1}),
    }
    detail = [f"selisih maks C_simulasi vs C_solver = {max_dev:.2e}"]
    detail += [f"{'OK ' if ok else 'GAGAL'} {k}" for k, ok in checks.items()]
    biaya_cocok = True
    if Z_solver is not None:
        biaya_cocok = abs(cost - Z_solver) < 1e-4
        detail.append(f"biaya hitung ulang = {cost:.4f}, objektif solver = {Z_solver:.4f}")
    return {"kapasitas_cocok": max_dev < tol, "kendala_ok": all(checks.values()),
            "biaya_cocok": biaya_cocok, "biaya_hitung_ulang": cost,
            "C_simulasi": C_sim, "detail": detail}


# --------------------------------------------------------------------------
# Pencocokan dengan file Excel kelompok (Bagian_1A_1B_Penugasan_Kelompok_4.xlsx)
# --------------------------------------------------------------------------
def _route_letter(label) -> str:
    m = re.search(r"Rute[ _]?([A-D])", str(label))
    return m.group(1) if m else str(label)


def _matrix(ws, rng) -> np.ndarray:
    return np.array([[c.value for c in row] for row in ws[rng]], dtype=float)


def read_excel_results(path=config.EXCEL_HASIL_PATH) -> dict:
    """Baca angka hasil dari file Excel kelompok (nilai tersimpan, bukan rumus)."""
    wb = openpyxl.load_workbook(path, data_only=True)
    r, hA, hB, pb = wb["Ringkasan"], wb["1A_Hungarian"], wb["1B_Hungarian"], wb["Perbandingan"]

    def pairs(ws, rng):
        return [_route_letter(row[1].value) for row in ws[rng]]

    def optimal_list(rng):
        return sorted(tuple(_route_letter(c.value) for c in row[1:5]) for row in pb[rng])

    return {
        "Z1A": r["C6"].value, "Z1B": r["C7"].value, "dZ1": r["C8"].value,
        "median": r["C9"].value,
        "baterai_penalti": [s.strip() for s in str(r["C10"].value).split(",")],
        "1A_awal": _matrix(hA, "B6:E9"),
        "1A_reduksi_baris": _matrix(hA, "B14:E17"),
        "1A_min_baris": _matrix(hA, "F14:F17").ravel(),
        "1A_reduksi_kolom": _matrix(hA, "B22:E25"),
        "1A_min_kolom": _matrix(hA, "B27:E27").ravel(),
        "1A_akhir": _matrix(hA, "B33:E36"),
        "1A_pasangan": pairs(hA, "A44:C47"),
        "1B_matriks_penalti": _matrix(hB, "B8:E11"),
        "1B_reduksi_baris": _matrix(hB, "B18:E21"),
        "1B_min_baris": _matrix(hB, "F18:F21").ravel(),
        "1B_reduksi_kolom": _matrix(hB, "B26:E29"),
        "1B_min_kolom": _matrix(hB, "B31:E31").ravel(),
        "1B_iterasi1": _matrix(hB, "B70:E73"),
        "1B_akhir": _matrix(hB, "B37:E40"),
        "1B_pasangan": pairs(hB, "A48:C51"),
        "1A_semua_optimal": optimal_list("A21:F24"),
        "1B_semua_optimal": optimal_list("A25:F28"),
        "1A_total_optimal": [row[5].value for row in pb["A21:F24"]],
        "1B_total_optimal": [row[5].value for row in pb["A25:F28"]],
    }


def compare_with_excel(res_1A, res_1B, steps_A, steps_B, med, mask, batteries,
                       path=config.EXCEL_HASIL_PATH, tol=1e-6) -> pd.DataFrame:
    """Cocokkan setiap angka/matriks hasil Python dengan file Excel kelompok."""
    ex = read_excel_results(path)
    get = lambda steps, prefix: next(s for s in steps if s["langkah"].startswith(prefix))
    adj_B = [s for s in steps_B if s["langkah"].startswith("4.")]
    routes = lambda res: [_route_letter(c) for _, c, _ in res["pairs"]]
    letters = lambda perms: sorted(tuple("ABCD"[j] for j in p) for p in perms)

    items = [
        ("Z1A (ribu Rp)", res_1A["Z"], ex["Z1A"]),
        ("Z1B (ribu Rp)", res_1B["Z"], ex["Z1B"]),
        ("ΔZ1 = Z1B − Z1A", res_1B["Z"] - res_1A["Z"], ex["dZ1"]),
        ("Median laju degradasi", med, ex["median"]),
        ("Baterai terkena penalti", [b for b, m in zip(batteries, mask) if m], ex["baterai_penalti"]),
        ("1A: matriks biaya awal", res_1A["cost"], ex["1A_awal"]),
        ("1A: minimum baris", get(steps_A, "1.")["pengurang"], ex["1A_min_baris"]),
        ("1A: matriks reduksi baris", get(steps_A, "1.")["matriks"], ex["1A_reduksi_baris"]),
        ("1A: minimum kolom", get(steps_A, "2.")["pengurang"], ex["1A_min_kolom"]),
        ("1A: matriks reduksi kolom", get(steps_A, "2.")["matriks"], ex["1A_reduksi_kolom"]),
        ("1A: matriks setelah penyesuaian", steps_A[-1]["matriks"], ex["1A_akhir"]),
        ("1A: pasangan terpilih (rute B1..B4)", routes(res_1A), ex["1A_pasangan"]),
        ("1A: semua solusi optimal", letters(res_1A["all_optimal"]), ex["1A_semua_optimal"]),
        ("1B: matriks biaya setelah penalti", res_1B["cost"], ex["1B_matriks_penalti"]),
        ("1B: minimum baris", get(steps_B, "1.")["pengurang"], ex["1B_min_baris"]),
        ("1B: matriks reduksi baris", get(steps_B, "1.")["matriks"], ex["1B_reduksi_baris"]),
        ("1B: minimum kolom", get(steps_B, "2.")["pengurang"], ex["1B_min_kolom"]),
        ("1B: matriks reduksi kolom", get(steps_B, "2.")["matriks"], ex["1B_reduksi_kolom"]),
        ("1B: matriks penyesuaian iterasi 1", adj_B[0]["matriks"], ex["1B_iterasi1"]),
        ("1B: matriks setelah penyesuaian", steps_B[-1]["matriks"], ex["1B_akhir"]),
        ("1B: pasangan terpilih (rute B1..B4)", routes(res_1B), ex["1B_pasangan"]),
        ("1B: semua solusi optimal", letters(res_1B["all_optimal"]), ex["1B_semua_optimal"]),
    ]
    rows = []
    for name, py, xl in items:
        if isinstance(py, np.ndarray) or isinstance(xl, np.ndarray):
            py_a, xl_a = np.asarray(py, float), np.asarray(xl, float)
            ok = py_a.shape == xl_a.shape and np.allclose(py_a, xl_a, atol=tol)
            show_py, show_xl = np.round(py_a, 4).tolist(), np.round(xl_a, 4).tolist()
        elif isinstance(py, (int, float, np.floating)):
            ok = abs(float(py) - float(xl)) < tol
            show_py, show_xl = round(float(py), 4), round(float(xl), 4)
        else:
            ok = list(py) == list(xl)
            show_py, show_xl = py, xl
        rows.append({"Item": name, "Python": show_py, "Excel": show_xl, "Cocok": bool(ok)})
    return pd.DataFrame(rows)
