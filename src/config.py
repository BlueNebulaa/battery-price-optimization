"""Konstanta soal dan parameter skenario Kelompok 4.

Semua angka yang berasal dari soal disimpan di sini. Perpindahan dari
Bagian A ke Bagian B cukup dengan mengganti parameter, bukan menyalin kode.
"""
from pathlib import Path

# --- Lokasi berkas ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "Dataset_Optimasi_EV.xlsx"
EXCEL_HASIL_PATH = ROOT / "Bagian_1A_1B_Penugasan_Kelompok_4.xlsx"  # hasil Excel kelompok
OUTPUT_DIR = ROOT / "output"
FIG_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

# --- Sheet yang dipakai Kelompok 4 ----------------------------------------
SHEET_T1 = "Matriks_Penugasan"
SHEET_T2 = "Data_1"          # Kelompok 4

# --- Konstanta model Tahap 2 ----------------------------------------------
C0, BIG_M, GAMMA = 100, 100, 0.15
FAST_RATIO = 0.40

# --- Parameter skenario ---------------------------------------------------
PARAM_2A = dict(c_min=70, max_rep=2)
PARAM_2B = dict(c_min=75, max_rep=3)   # Skenario 4
PENALTY_1B = 1.15                      # Skenario 4, Tahap 1B

# --- Tampilan -------------------------------------------------------------
COLOR_A = "#1f77b4"   # Bagian A: biru
COLOR_B = "#ff7f0e"   # Bagian B: oranye
DPI = 300
