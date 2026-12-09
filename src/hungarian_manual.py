"""Modul 1 — Metode Hungarian manual dengan log setiap langkah.

Dipakai sebagai bukti langkah reduksi baris-kolom di laporan. Garis penutup
nol dicari dengan teorema König (matching maksimum lalu penandaan baris/kolom),
sehingga jumlah garis selalu minimum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEC = 10                     # pembulatan untuk membuang sisa floating point
ZERO_TOL = 1e-9


def _is_zero(M):
    return np.abs(M) < ZERO_TOL


def _max_matching(Z):
    """Matching maksimum baris-kolom pada sel nol (algoritma Kuhn, urut indeks)."""
    n_r, n_c = Z.shape
    match_col = [-1] * n_c      # match_col[j] = baris yang dipasangkan ke kolom j

    def try_row(i, seen):
        for j in range(n_c):
            if Z[i, j] and not seen[j]:
                seen[j] = True
                if match_col[j] == -1 or try_row(match_col[j], seen):
                    match_col[j] = i
                    return True
        return False

    for i in range(n_r):
        try_row(i, [False] * n_c)
    match_row = [-1] * n_r
    for j, i in enumerate(match_col):
        if i != -1:
            match_row[i] = j
    return match_row, match_col


def min_line_cover(M):
    """Garis minimum penutup semua nol (König). Return: (baris_tertutup, kolom_tertutup)."""
    Z = _is_zero(M)
    match_row, match_col = _max_matching(Z)
    n_r, n_c = Z.shape
    marked_r = {i for i in range(n_r) if match_row[i] == -1}
    marked_c = set()
    frontier = list(marked_r)
    while frontier:
        new_rows = []
        for i in frontier:
            for j in range(n_c):
                if Z[i, j] and j not in marked_c:
                    marked_c.add(j)
                    if match_col[j] != -1 and match_col[j] not in marked_r:
                        marked_r.add(match_col[j])
                        new_rows.append(match_col[j])
        frontier = new_rows
    cov_r = sorted(set(range(n_r)) - marked_r)
    cov_c = sorted(marked_c)
    return cov_r, cov_c


def _first_zero_assignment(Z):
    """Pilih nol independen: permutasi pertama (urut leksikografis) yang seluruhnya nol."""
    n = Z.shape[0]
    chosen, used = [], set()

    def bt(i):
        if i == n:
            return True
        for j in range(n):
            if Z[i, j] and j not in used:
                chosen.append(j)
                used.add(j)
                if bt(i + 1):
                    return True
                chosen.pop()
                used.discard(j)
        return False

    if not bt(0):
        raise RuntimeError("Tidak ditemukan nol independen; Hungarian belum selesai.")
    return chosen


def hungarian_steps(cost, labels_row=None, labels_col=None, max_iter=50) -> list[dict]:
    """Jalankan Metode Hungarian dan simpan setiap langkah.

      1. reduksi baris  (kurangi minimum tiap baris)
      2. reduksi kolom  (kurangi minimum tiap kolom)
      3. tutup semua nol dengan jumlah garis minimum
      4. jika garis < n: kurangi elemen tak tertutup dengan minimumnya,
         tambahkan ke perpotongan garis, ulangi langkah 3
      5. pilih nol independen -> penugasan

    Return: list of {'langkah', 'matriks', 'catatan', ...}. Langkah terakhir
    memuat 'assignment' (kolom per baris) dan 'Z'.
    """
    C = np.asarray(cost, dtype=float)
    n = C.shape[0]
    labels_row = labels_row or [f"Baterai_{i + 1}" for i in range(n)]
    labels_col = labels_col or [f"Rute_{chr(65 + j)}" for j in range(n)]
    lr = lambda idx: ", ".join(labels_row[i] for i in idx) or "-"
    lc = lambda idx: ", ".join(labels_col[j] for j in idx) or "-"

    steps = [{"langkah": "Matriks biaya awal", "matriks": C.copy(), "catatan": ""}]

    row_min = C.min(axis=1)
    M = np.round(C - row_min[:, None], DEC)
    steps.append({"langkah": "1. Reduksi baris", "matriks": M.copy(), "pengurang": row_min,
                  "catatan": "Minimum baris: " + ", ".join(f"{labels_row[i]}={v:g}"
                                                           for i, v in enumerate(row_min))})

    col_min = M.min(axis=0)
    M = np.round(M - col_min[None, :], DEC)
    steps.append({"langkah": "2. Reduksi kolom", "matriks": M.copy(), "pengurang": col_min,
                  "catatan": "Minimum kolom: " + ", ".join(f"{labels_col[j]}={v:g}"
                                                           for j, v in enumerate(col_min))})

    it = 0
    while True:
        cov_r, cov_c = min_line_cover(M)
        n_lines = len(cov_r) + len(cov_c)
        if n_lines >= n:
            steps.append({"langkah": f"3. Penutupan nol (iterasi {it + 1})", "matriks": M.copy(),
                          "catatan": f"Terdapat {n} nol independen, sehingga semua nol baru dapat "
                                     f"ditutup dengan {n} garis = n. Solusi optimal dapat dipilih."})
            break
        it += 1
        if it > max_iter:
            raise RuntimeError("Hungarian tidak konvergen.")
        unc_r = [i for i in range(n) if i not in cov_r]
        unc_c = [j for j in range(n) if j not in cov_c]
        k = M[np.ix_(unc_r, unc_c)].min()
        M = M.copy()
        M[np.ix_(unc_r, unc_c)] -= k
        M[np.ix_(cov_r, cov_c)] += k
        M = np.round(M, DEC)
        steps.append({"langkah": f"4. Penyesuaian (iterasi {it})", "matriks": M.copy(),
                      "garis_baris": cov_r, "garis_kolom": cov_c, "k": float(k),
                      "catatan": f"{n_lines} garis < {n} (baris: {lr(cov_r)}; kolom: {lc(cov_c)}). "
                                 f"Nilai terkecil tak tertutup = {k:g}; dikurangkan dari sel tak "
                                 f"tertutup dan ditambahkan ke perpotongan garis."})

    assign = _first_zero_assignment(_is_zero(M))
    Z = float(C[np.arange(n), assign].sum())
    steps.append({"langkah": "5. Pilih nol independen", "matriks": M.copy(),
                  "assignment": assign, "Z": Z,
                  "catatan": "; ".join(f"{labels_row[i]}→{labels_col[j]} ({C[i, j]:g})"
                                       for i, j in enumerate(assign)) + f". Total Z = {Z:g}"})
    for s in steps:
        s["labels_row"], s["labels_col"] = labels_row, labels_col
    return steps


def step_frame(step) -> pd.DataFrame:
    df = pd.DataFrame(step["matriks"], index=step["labels_row"], columns=step["labels_col"])
    if "pengurang" in step and step["langkah"].startswith("1."):
        df["Min baris"] = step["pengurang"]
    return df


def steps_to_markdown(steps) -> str:
    """Format langkah menjadi tabel markdown siap tempel ke laporan.

    Sel yang tertutup garis ditandai '*', nol independen terpilih ditandai '[ ]'.
    """
    out = []
    for s in steps:
        out.append(f"**{s['langkah']}**\n")
        M = s["matriks"]
        cols = list(s["labels_col"])
        show_min_r = s["langkah"].startswith("1.")
        header = ["Baterai"] + cols + (["Min baris"] if show_min_r else [])
        out.append("| " + " | ".join(header) + " |")
        out.append("|" + "---|" * len(header))
        cov_r, cov_c = set(s.get("garis_baris", [])), set(s.get("garis_kolom", []))
        assign = s.get("assignment")
        for i, lab in enumerate(s["labels_row"]):
            cells = []
            for j in range(M.shape[1]):
                v = f"{M[i, j]:g}"
                if assign is not None and assign[i] == j:
                    v = f"[{v}]"
                elif i in cov_r or j in cov_c:
                    v = f"{v}*"
                cells.append(v)
            if show_min_r:
                cells.append(f"{s['pengurang'][i]:g}")
            out.append(f"| {lab} | " + " | ".join(cells) + " |")
        if s["langkah"].startswith("2."):
            out.append("| Min kolom | " + " | ".join(f"{v:g}" for v in s["pengurang"]) + " |")
        if s["catatan"]:
            out.append(f"\n{s['catatan']}")
        out.append("")
    return "\n".join(out)
