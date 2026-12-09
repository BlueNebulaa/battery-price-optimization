"""Jalankan seluruh alur UAS Kelompok 4 tanpa notebook (1A, 1B, 2A, 2B, sensitivitas,
verifikasi, grafik, ekspor). Isi dan urutannya sama dengan notebooks/UAS_Kelompok4.ipynb.

    python run_all.py            # lengkap, termasuk sweep sensitivitas
    python run_all.py --quick    # tanpa sweep sensitivitas
"""
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

from src import config
from src import data_loader as dl
from src import hungarian_manual as hm
from src import tahap1_assignment as t1
from src import tahap2_ilp as t2
from src import verifikasi as vf
from src import visualisasi as vz


def main(quick=False):
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.simplefilter("always")

    # --- Modul 0 ---
    A = dl.load_assignment(config.DATA_PATH)
    df = dl.load_cycle_data(config.DATA_PATH, config.SHEET_T2)
    B, R = A["batteries"], A["routes"]
    print(f"Data_1: T = {df.attrs['T']}, kuota fast = {df.attrs['fast_quota']}")

    # --- Modul 1: 1A ---
    res_1A = t1.solve_assignment(A["cost"], B, R)
    pulp_1A = t1.solve_assignment_pulp(A["cost"], B, R)
    steps_A = hm.hungarian_steps(A["cost"], B, R)
    print(f"Z1A = {res_1A['Z']:.2f}  pasangan: {res_1A['pairs']}  (solusi optimal: {res_1A['n_optimal']})")

    # --- Modul 2: 1B ---
    cost_B, mask, med = t1.apply_scenario4_penalty(A["cost"], A["health"]["laju_degradasi"], config.PENALTY_1B)
    res_1B = t1.solve_assignment(cost_B, B, R)
    pulp_1B = t1.solve_assignment_pulp(cost_B, B, R)
    steps_B = hm.hungarian_steps(cost_B, B, R)
    cmp1, eff1 = t1.compare_assignment(res_1A, res_1B)
    print(f"median = {med:.4f}, kena penalti: {[b for b, m in zip(B, mask) if m]}")
    print(f"Z1B = {res_1B['Z']:.2f}, dZ1 = {eff1['dZ1']:.2f} "
          f"(efek penalti {eff1['efek_penalti']:.2f}, efek perpindahan {eff1['efek_perpindahan']:.2f})")

    # --- Modul 3 & 4: 2A, 2B ---
    res_2A = t2.build_and_solve_ilp(df, **config.PARAM_2A)
    res_2B = t2.build_and_solve_ilp(df, **config.PARAM_2B)
    for lab, r in (("2A", res_2A), ("2B", res_2B)):
        print(f"{lab}: {r['status']} via {r['solver']}  Z2 = {r['Z']:.2f}  ganti di t = {r['rep_cycles']}  "
              f"fast = {r['n_fast']}")
    cmp2 = t2.compare_ilp(res_2A, res_2B)

    # --- Verifikasi ---
    excel_cmp = vf.compare_with_excel(res_1A, res_1B, steps_A, steps_B, med, mask, B)
    methods_A = vf.check_assignment_methods(A["cost"], res_1A, pulp_1A, steps_A)
    methods_B = vf.check_assignment_methods(cost_B, res_1B, pulp_1B, steps_B)
    assert excel_cmp["Cocok"].all(), excel_cmp[~excel_cmp["Cocok"]]
    assert methods_A["Z sama dengan brute force"].all() and methods_B["Z sama dengan brute force"].all()
    assert res_1B["Z"] >= res_1A["Z"]
    for r, p in ((res_2A, config.PARAM_2A), (res_2B, config.PARAM_2B)):
        v = vf.verify_schedule(df, r["schedule"], p["c_min"], p["max_rep"], r["fast_quota"], r["Z"])
        assert v["kapasitas_cocok"] and v["kendala_ok"] and v["biaya_cocok"], v["detail"]
        s = t2.solve_ilp_scipy(df, **p)
        assert abs(s["Z"] - r["Z"]) < 1e-4, (s["Z"], r["Z"])
    print(f"Verifikasi lulus; {excel_cmp['Cocok'].sum()}/{len(excel_cmp)} item cocok dengan Excel.")

    # --- Sensitivitas ---
    tables = {
        "1A_alokasi": cmp1.iloc[:-1][["Baterai", "Rute 1A", "Biaya 1A"]],
        "1A_1B_perbandingan": cmp1,
        "1A_semua_optimal": t1.all_optimal_table(res_1A, "1A"),
        "1B_semua_optimal": t1.all_optimal_table(res_1B, "1B"),
        "2A_jadwal": res_2A["schedule"],
        "2B_jadwal": res_2B["schedule"],
        "2A_2B_perbandingan": cmp2,
        "cocok_excel": excel_cmp.astype(str),
        "sweep_penalti_1B": t1.sweep_penalty_1B(A["cost"], A["health"]["laju_degradasi"], B, R),
    }
    vz.plot_capacity_profile(res_2A, res_2B)
    vz.plot_assignment_heatmap(res_1A["cost"], res_1B["cost"], res_1A["X"], res_1B["X"], B, R, mask,
                               res_1A["Z"], res_1B["Z"])
    vz.plot_cost_breakdown(res_2A, res_2B)
    vz.plot_fast_usage(res_2A, res_2B)
    vz.plot_penalty_sweep(tables["sweep_penalti_1B"])
    if not quick:
        sweep = t2.sweep_ilp(df)
        tables["sweep_ilp"] = sweep
        vz.plot_sensitivity(sweep, res_2A, res_2B)
    files = vz.export_tables(tables)
    print(f"{len(files)} berkas tabel ditulis ke {config.TABLE_DIR}")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
