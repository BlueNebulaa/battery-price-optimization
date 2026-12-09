"""Modul 1 & 2 — Tahap 1A (penugasan normal) dan Tahap 1B (Skenario 4).

1A diselesaikan dengan scipy (solver utama) dan PuLP (cek silang).
1B memakai ulang solve_assignment dengan matriks biaya yang diberi penalti.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pulp
from scipy.optimize import linear_sum_assignment

from . import config

TOL = 1e-9


MIP_GAP = 1e-9   # gap relatif; default HiGHS (1e-4) bisa berhenti ~0,8 ribu Rp dari optimum


def get_pulp_solver(msg=False, time_limit=None, name="CBC", gap_rel=MIP_GAP):
    """Solver PuLP. name="CBC" (default) atau "HiGHS".

    PuLP >= 4 memakai COIN_CMD dari paket cbcbox (pip install "pulp[cbc]");
    HiGHS butuh paket highspy (pip install highspy).
    """
    candidates = ("PULP_CBC_CMD", "COIN_CMD") if name.upper() == "CBC" else ("HiGHS", "HiGHS_CMD")
    for cls_name in candidates:
        cls = getattr(pulp, cls_name, None)
        if cls is None:
            continue
        solver = cls(msg=msg, timeLimit=time_limit, gapRel=gap_rel)
        if solver.available():
            return solver
    hint = 'pip install "pulp[cbc]"' if name.upper() == "CBC" else "pip install highspy"
    raise RuntimeError(f"Solver {name} tidak tersedia. Jalankan: {hint}")


def var_dicts(model, name, indices, **kw):
    """Buat kamus variabel PuLP; kompatibel dengan PuLP 2.x (LpVariable.dicts) dan 4.x."""
    if hasattr(model, "add_variable_dicts"):
        return model.add_variable_dicts(name, indices, **kw)
    return pulp.LpVariable.dicts(name, indices, **kw)


def status_name(code) -> str:
    """Nama status solver ('Optimal', 'Infeasible', ...) untuk PuLP 2.x maupun 4.x."""
    code = getattr(code, "status", code)      # PuLP 4.x: solve() mengembalikan LpSolveStats
    if hasattr(pulp, "LpStatus"):
        return pulp.LpStatus[code]
    return pulp.LpSolveStatus(int(code)).name


def enumerate_assignments(cost) -> pd.DataFrame:
    """Semua n! permutasi, urut leksikografis (itertools.permutations). Kolom: perm, Z."""
    cost = np.asarray(cost, dtype=float)
    n = cost.shape[0]
    rows = [(perm, float(cost[np.arange(n), perm].sum()))
            for perm in itertools.permutations(range(n))]
    return pd.DataFrame(rows, columns=["perm", "Z"])


def all_optimal_assignments(cost, tol=1e-6) -> list[tuple]:
    """Daftar permutasi optimal (solusi kembar), urut leksikografis."""
    allp = enumerate_assignments(cost)
    zmin = allp["Z"].min()
    return [tuple(p) for p in allp.loc[np.isclose(allp["Z"], zmin, atol=tol), "perm"]]


def _result(cost, cols, labels_row, labels_col, solver):
    n = cost.shape[0]
    X = np.zeros_like(cost, dtype=int)
    X[np.arange(n), cols] = 1
    pairs = [(labels_row[i], labels_col[j], float(cost[i, j])) for i, j in enumerate(cols)]
    return {"pairs": pairs, "Z": float(cost[np.arange(n), cols].sum()), "X": X,
            "cols": [int(j) for j in cols], "cost": cost.copy(), "solver": solver,
            "labels_row": list(labels_row), "labels_col": list(labels_col)}


def solve_assignment(cost, labels_row, labels_col, tie_break="lex") -> dict:
    """Selesaikan assignment dengan scipy.optimize.linear_sum_assignment.

    tie_break="lex": jika ada solusi kembar (Z sama), pasangan yang ditampilkan adalah
    permutasi optimal pertama menurut urutan leksikografis. Aturan ini deterministik,
    membuat 1A dan 1B memakai pasangan yang sebanding, dan sama dengan "Solusi 1"
    pada file Excel kelompok. tie_break=None memakai pasangan mentah dari scipy.

    Return: {'pairs': [(Baterai_i, Rute_j, c_ij), ...], 'Z', 'X' (biner nxn),
             'cols', 'cost', 'scipy_cols', 'n_optimal', 'all_optimal'}
    """
    cost = np.asarray(cost, dtype=float)
    rows, cols = linear_sum_assignment(cost)
    z_scipy = float(cost[rows, cols].sum())

    chosen = cols
    optimal = None
    if cost.shape[0] <= 8:                       # enumerasi n! masih murah
        optimal = all_optimal_assignments(cost)
        if tie_break == "lex":
            chosen = np.array(optimal[0])

    res = _result(cost, chosen, labels_row, labels_col, solver="scipy.linear_sum_assignment")
    assert abs(res["Z"] - z_scipy) < 1e-6, "Pemecah seri mengubah nilai Z"
    res["scipy_cols"] = [int(j) for j in cols]
    res["Z_scipy"] = z_scipy
    res["all_optimal"] = optimal
    res["n_optimal"] = len(optimal) if optimal is not None else None
    return res


def solve_assignment_pulp(cost, labels_row=None, labels_col=None) -> dict:
    """Model PuLP eksplisit (x_ij biner + 2n kendala) untuk cek silang.

    Model juga dikembalikan ('model') agar formulasinya bisa ditampilkan di laporan.
    """
    cost = np.asarray(cost, dtype=float)
    n = cost.shape[0]
    labels_row = labels_row or [f"Baterai_{i + 1}" for i in range(n)]
    labels_col = labels_col or [f"Rute_{chr(65 + j)}" for j in range(n)]
    I = J = range(n)

    m = pulp.LpProblem("Assignment", pulp.LpMinimize)
    x = var_dicts(m, "x", (I, J), cat="Binary")
    m += pulp.lpSum(cost[i, j] * x[i][j] for i in I for j in J), "Z1"
    for i in I:
        m += pulp.lpSum(x[i][j] for j in J) == 1, f"baterai_{i + 1}"
    for j in J:
        m += pulp.lpSum(x[i][j] for i in I) == 1, f"rute_{j + 1}"
    status = status_name(m.solve(get_pulp_solver()))
    if status != "Optimal":
        raise RuntimeError(f"PuLP assignment status: {status}")

    cols = [next(j for j in J if round(x[i][j].value()) == 1) for i in I]
    res = _result(cost, cols, labels_row, labels_col, solver="PuLP/CBC")
    res["model"] = m
    res["Z_solver"] = float(pulp.value(m.objective))
    return res


def apply_scenario4_penalty(cost, degr_rate, factor=config.PENALTY_1B):
    """Skenario 4 Tahap 1B: baterai dengan laju degradasi strictly di atas median
    armada mendapat pengali `factor` pada seluruh rute (seluruh baris).

    Return: cost_B, mask (bool per baterai), med
    """
    cost = np.asarray(cost, dtype=float)
    degr_rate = np.asarray(degr_rate, dtype=float)
    med = float(np.median(degr_rate))          # n genap: rata-rata dua nilai tengah
    mask = degr_rate > med
    cost_B = cost.copy()
    cost_B[mask, :] *= factor
    return cost_B, mask, med


def compare_assignment(res_A, res_B) -> tuple[pd.DataFrame, dict]:
    """Tabel per baterai (rute A, rute B, biaya A, biaya B, berubah?) + baris total.

    ΔZ1 dipisah menjadi dua efek:
      efek_penalti    = Z_B(x_A) - Z_A(x_A): kenaikan bila pasangan 1A dipertahankan
      efek_perpindahan = Z_B(x_B) - Z_B(x_A): penghematan karena pasangan berpindah
    """
    cost_B = res_B["cost"]
    rows = []
    for i, ((bat, rA, cA), (_, rB, cB)) in enumerate(zip(res_A["pairs"], res_B["pairs"])):
        rows.append({"Baterai": bat, "Rute 1A": rA, "Rute 1B": rB,
                     "Biaya 1A": cA, "Biaya 1B": cB, "Δ biaya": cB - cA,
                     "Pasangan berubah?": "Ya" if rA != rB else "Tidak"})
    df = pd.DataFrame(rows)
    total = {"Baterai": "Total", "Rute 1A": "", "Rute 1B": "",
             "Biaya 1A": res_A["Z"], "Biaya 1B": res_B["Z"],
             "Δ biaya": res_B["Z"] - res_A["Z"], "Pasangan berubah?": ""}
    df = pd.concat([df, pd.DataFrame([total])], ignore_index=True)

    n = cost_B.shape[0]
    zB_at_xA = float(cost_B[np.arange(n), res_A["cols"]].sum())
    effects = {
        "Z1A": res_A["Z"], "Z1B": res_B["Z"], "dZ1": res_B["Z"] - res_A["Z"],
        "Z1B_dengan_pasangan_1A": zB_at_xA,
        "efek_penalti": zB_at_xA - res_A["Z"],
        "efek_perpindahan": res_B["Z"] - zB_at_xA,
        "n_pasangan_berubah": int(sum(a != b for a, b in zip(res_A["cols"], res_B["cols"]))),
    }
    return df, effects


def all_optimal_table(res, kondisi) -> pd.DataFrame:
    """Tabel semua solusi optimal (format seperti sheet Perbandingan di Excel)."""
    rows = []
    for k, perm in enumerate(res["all_optimal"], start=1):
        row = {"Kondisi": f"{kondisi} - Solusi {k}"}
        row.update({res["labels_row"][i]: res["labels_col"][j] for i, j in enumerate(perm)})
        row["Total (ribu Rp)"] = float(res["cost"][np.arange(len(perm)), perm].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def sweep_penalty_1B(cost, degr_rate, labels_row, labels_col,
                     factors=np.arange(1.00, 1.31, 0.05)) -> pd.DataFrame:
    """Pada faktor penalti berapa pasangan baterai-rute mulai berubah?

    Kolom n_optimal dan pasangan_1A_tetap_optimal menunjukkan apakah pasangan 1A
    masih termasuk solusi optimal pada faktor tersebut.
    """
    base = solve_assignment(cost, labels_row, labels_col)
    rows = []
    for f in factors:
        cB, mask, med = apply_scenario4_penalty(cost, degr_rate, f)
        r = solve_assignment(cB, labels_row, labels_col)
        n = cB.shape[0]
        zA_pairs = float(cB[np.arange(n), base["cols"]].sum())
        rows.append({
            "faktor": round(float(f), 2),
            "Z1B": r["Z"],
            "dZ1": r["Z"] - base["Z"],
            "pasangan": ", ".join(f"{b[-1]}→{c.split('_')[1][0]}" for b, c, _ in r["pairs"]),
            "n_optimal": r["n_optimal"],
            "pasangan_1A_tetap_optimal": abs(zA_pairs - r["Z"]) < 1e-6,
        })
    return pd.DataFrame(rows)
