"""Modul 0 — Pemuatan dan validasi data Excel.

Mengubah sheet Matriks_Penugasan dan Data_1 menjadi struktur yang siap
dipakai solver. Fungsi berhenti dengan pesan jelas jika format data tidak
sesuai.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from . import config

# Pemetaan nama kolom asli di sheet Data_x ke nama baku.
CYCLE_COLUMNS = {
    "Siklus": "t",
    "Kapasitas_Awal": "C_raw",
    "Biaya_Normal_Charging": "c_norm",
    "Biaya_Fast_Charging": "c_fast",
    "Biaya_Ganti_Baterai": "c_rep",
}
DELTA_COLUMN_EXCEL = "Delta_Degradasi"   # tersedia di Excel, dipakai sebagai cek silang

# Pemetaan kolom profil kesehatan baterai.
HEALTH_COLUMNS = {
    "ID_Baterai": "baterai",
    "Sumber_Kurva": "sumber",
    "Kapasitas_Terbaca (%)": "kapasitas",
    "Laju_Degradasi_Rata2 (%/siklus)": "laju_degradasi",
}


class DataError(ValueError):
    """Format data Excel tidak sesuai dengan yang diharapkan."""


def _find_row(raw: pd.DataFrame, label: str) -> int:
    hits = raw.index[raw.iloc[:, 0].astype(str).str.strip() == label].tolist()
    if not hits:
        raise DataError(f"Judul tabel '{label}' tidak ditemukan di kolom A sheet {config.SHEET_T1}.")
    return hits[0]


def _read_block(raw: pd.DataFrame, header_label: str, n_rows: int) -> pd.DataFrame:
    """Ambil tabel kecil yang header-nya diawali `header_label` di kolom A."""
    h = _find_row(raw, header_label)
    header = [str(v).strip() for v in raw.iloc[h] if pd.notna(v)]
    block = raw.iloc[h + 1:h + 1 + n_rows, :len(header)].copy()
    block.columns = header
    return block.reset_index(drop=True)


def load_assignment(path=config.DATA_PATH, sheet=config.SHEET_T1) -> dict:
    """Baca sheet Matriks_Penugasan.

    Return: {
      'cost': np.ndarray 4x4 (baris Baterai_1..4, kolom Rute_A..D, ribu Rp),
      'health': pd.DataFrame (kapasitas %, laju degradasi per baterai),
      'batteries': [...], 'routes': [...], 'route_labels': [...]
    }
    """
    raw = pd.read_excel(path, sheet_name=sheet, header=None)

    health = _read_block(raw, "ID_Baterai", 4)
    missing = set(HEALTH_COLUMNS) - set(health.columns)
    if missing:
        raise DataError(f"Kolom profil kesehatan tidak ditemukan: {sorted(missing)}")
    health = health.rename(columns=HEALTH_COLUMNS)
    health[["kapasitas", "laju_degradasi"]] = health[["kapasitas", "laju_degradasi"]].astype(float)

    cost_df = _read_block(raw, "Unit_Baterai", 4).set_index("Unit_Baterai")
    route_labels = list(cost_df.columns)                       # 'Rute_A (Ringan)', ...
    routes = [c.split(" ")[0] for c in route_labels]           # 'Rute_A', ...
    batteries = [str(b) for b in cost_df.index]

    # --- Validasi ---
    if cost_df.shape != (4, 4):
        raise DataError(f"Matriks biaya harus 4x4, ditemukan {cost_df.shape}.")
    if cost_df.isna().any().any():
        raise DataError("Matriks biaya memiliki sel kosong.")
    cost = cost_df.to_numpy(dtype=float)
    if (cost < 0).any():
        raise DataError("Matriks biaya memiliki nilai negatif.")
    if list(health["baterai"]) != batteries:
        raise DataError("Urutan baterai di profil kesehatan berbeda dengan matriks biaya.")

    return {
        "cost": cost,
        "health": health,
        "batteries": batteries,
        "routes": routes,
        "route_labels": route_labels,
    }


def load_cycle_data(path=config.DATA_PATH, sheet=config.SHEET_T2) -> pd.DataFrame:
    """Baca sheet Data_1 dan tambahkan kolom delta.

    Kolom hasil: t, C_raw, c_norm, c_fast, c_rep, delta.
    Atribut df.attrs: T, fast_quota.
    """
    raw = pd.read_excel(path, sheet_name=sheet)
    missing = set(CYCLE_COLUMNS) - set(raw.columns)
    if missing:
        raise DataError(f"Kolom {sorted(missing)} tidak ditemukan di sheet {sheet}.")

    df = raw.rename(columns=CYCLE_COLUMNS)[list(CYCLE_COLUMNS.values())].copy()

    # --- Validasi ---
    if df.isna().any().any():
        cols = df.columns[df.isna().any()].tolist()
        raise DataError(f"Ada nilai kosong di kolom {cols} sheet {sheet}.")
    df["t"] = df["t"].astype(int)
    T = len(df)
    if not np.array_equal(df["t"].to_numpy(), np.arange(1, T + 1)):
        raise DataError("Kolom siklus t tidak berurutan 1..T tanpa lompatan.")

    # Degradasi dasar sesuai soal: delta_1 = 0, delta_t = C_raw[t-1] - C_raw[t].
    df["delta"] = -df["C_raw"].diff().fillna(0.0)
    df["delta"] = df["delta"].round(10)   # buang sisa floating point (mis. 0.5300000000000011)

    if (df["delta"] < 0).any():
        bad = df.loc[df["delta"] < 0, "t"].tolist()
        warnings.warn(f"delta negatif pada siklus {bad}: kapasitas mentah naik tanpa intervensi.")

    if DELTA_COLUMN_EXCEL in raw.columns:
        diff = np.abs(df["delta"].to_numpy() - raw[DELTA_COLUMN_EXCEL].to_numpy()).max()
        if diff > 1e-9:
            warnings.warn(f"delta hasil hitung berbeda dengan kolom {DELTA_COLUMN_EXCEL} (maks {diff:.2e}).")

    df.attrs["T"] = T
    df.attrs["fast_quota"] = math.floor(config.FAST_RATIO * T)
    df.attrs["sheet"] = sheet
    return df
