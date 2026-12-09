# UAS Teknik Optimasi — Kelompok 4

Kode Python untuk take-home case study Teknik Optimasi (Semester Gasal 2026/2027): penugasan armada baterai EV dan penjadwalan penggantian & mode pengisian baterai. Kode mengikuti PRD kelompok dan memakai `Dataset_Optimasi_EV.xlsx` dari dosen.

| Bagian | Data | Model | Aturan Kelompok 4 (Skenario 4) |
|---|---|---|---|
| 1A | `Matriks_Penugasan` | Assignment 4×4 | — |
| 1B | `Matriks_Penugasan` | Assignment 4×4 | Baterai dengan laju degradasi di atas median: biaya ×1,15 di semua rute |
| 2A | `Data_1` | ILP (y, z, C) | Cₜ ≥ 70, Σy ≤ 2, Σz ≤ ⌊0,4T⌋ |
| 2B | `Data_1` | ILP (y, z, C) | Cₜ ≥ 75, Σy ≤ 3 |

Semua biaya dalam **ribu Rupiah**.

## Ringkasan hasil

| Indikator | Bagian A | Bagian B | Selisih (B − A) |
|---|---|---|---|
| Z₁ penugasan | 750,00 | 794,25 | +44,25 |
| Pasangan baterai–rute | B1→C, B2→A, B3→D, B4→B | sama | tidak berubah |
| Z₂ siklus hidup | 8.204,81 | 8.270,82 | +66,01 |
| Siklus ganti (yₜ = 1) | t = 75 | t = 75 | tidak bergeser |
| Jumlah fast charging | 64 (40,0%) | 62 (38,75%) | −2 |

- **1B:** median laju degradasi 0,2305 %/siklus; Baterai_2 dan Baterai_4 kena penalti. Pasangan optimal tidak berubah, jadi seluruh ΔZ₁ berasal dari penalti (+20,25 dan +24).
- **2B:** dengan batas 75%, kapasitas yang membatasi fast charging (52 di segmen 1, 9 di segmen 2, 1 di siklus ganti), bukan kuota 40%. Kuota ganti ke-3 tidak terpakai.

## Struktur proyek

```
UAS-Optimasi/
├── data/
│   └── Dataset_Optimasi_EV.xlsx        # salinan dataset dosen (5 sheet)
├── src/
│   ├── config.py                       # konstanta soal & parameter skenario
│   ├── data_loader.py                  # Modul 0: baca + validasi Excel
│   ├── tahap1_assignment.py            # Modul 1 & 2: solver 1A dan 1B, sweep penalti
│   ├── hungarian_manual.py             # Modul 1: log langkah Metode Hungarian
│   ├── tahap2_ilp.py                   # Modul 3 & 4: ILP 2A/2B, perbandingan, sweep
│   ├── visualisasi.py                  # Modul 5: grafik & ekspor tabel
│   └── verifikasi.py                   # cek numerik + pencocokan dengan Excel kelompok
├── notebooks/
│   └── UAS_Kelompok4.ipynb             # notebook utama (dikumpulkan)
├── output/
│   ├── figures/                        # PNG 300 dpi untuk laporan
│   └── tables/                         # CSV + hasil_kel4.xlsx
├── run_all.py                          # alur lengkap tanpa notebook
├── requirements.txt
├── Bagian_1A_1B_Penugasan_Kelompok_4.xlsx   # hasil pengerjaan Excel (pembanding)
├── Dataset_Optimasi_EV.xlsx                 # dataset asli
├── UAS Optimasi 2026.pdf                    # soal
└── PRD Kode Python UAS Teknik Optimasi Kelompok 4.pdf
```

Semua konstanta soal ada di [src/config.py](src/config.py). Bagian B dijalankan dengan fungsi yang sama dan parameter berbeda (`PARAM_2A`, `PARAM_2B`, `PENALTY_1B`), bukan kode salinan.

## Instalasi

Butuh Python 3.10 atau lebih baru.

```bash
pip install -r requirements.txt
```

Catatan: PuLP versi 4 tidak lagi menyertakan solver CBC. Pasang dengan `pip install "pulp[cbc]"` (sudah ada di `requirements.txt`). Paket `highspy` menyediakan solver HiGHS untuk PuLP.

## Cara menjalankan

**Notebook (yang dikumpulkan).** Buka `notebooks/UAS_Kelompok4.ipynb`, lalu *Restart & Run All*. Waktu jalan sekitar 3 menit. Dari terminal:

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 UAS_Kelompok4.ipynb
```

**Skrip Python.** Dari folder root proyek:

```bash
python run_all.py           # lengkap, termasuk sweep sensitivitas
python run_all.py --quick   # tanpa sweep sensitivitas
```

Keduanya menulis grafik ke `output/figures/` dan tabel ke `output/tables/`.

### Urutan sel notebook

1. Import & konfigurasi
2. Muat & validasi data
3. Bagian 1A + langkah Hungarian
4. Bagian 1B + perbandingan
5. Bagian 2A
6. Bagian 2B + perbandingan
7. Analisis sensitivitas
8. Verifikasi & pencocokan dengan Excel
9. Grafik & ekspor

Setiap bagian diakhiri sel markdown berisi angka utamanya sebagai bahan Bab II.

## Model

**Tahap 1 (assignment).** min Z₁ = Σᵢ Σⱼ cᵢⱼ xᵢⱼ, dengan Σⱼ xᵢⱼ = 1 untuk tiap baterai, Σᵢ xᵢⱼ = 1 untuk tiap rute, xᵢⱼ ∈ {0, 1}. Diselesaikan dengan tiga cara yang hasilnya harus sama: `scipy.optimize.linear_sum_assignment` (utama), PuLP (cek silang), dan Hungarian manual (bukti langkah).

**Tahap 2 (ILP).** min Z₂ = Σₜ [cₜⁿᵒʳᵐ(1 − zₜ) + cₜᶠᵃˢᵗ zₜ + cₜʳᵉᵖ yₜ], dengan C₀ = 100, M = 100, γ = 0,15:

| No | Kendala | Bentuk |
|---|---|---|
| 1 | Big-M atas | Cₜ ≤ Cₜ₋₁ − δₜ − γzₜ + Myₜ |
| 2 | Big-M bawah | Cₜ ≥ Cₜ₋₁ − δₜ − γzₜ − Myₜ |
| 3 | Reset saat ganti | Cₜ ≥ 100 − M(1 − yₜ) |
| 4 | Batas atas | Cₜ ≤ 100 |
| 5 | Batas aman | Cₜ ≥ c_min |
| 6 | Kuota ganti | Σyₜ ≤ max_rep |
| 7 | Kuota fast charging | Σzₜ ≤ ⌊0,4T⌋ |

Kendala 3 tidak ada di petunjuk soal. Kendala ini ditambahkan agar Cₜ benar-benar bernilai 100 saat yₜ = 1, sesuai definisi piecewise. Tanpa kendala ini, kendala 1 dan 2 longgar saat ganti dan solver boleh memilih Cₜ berapa pun.

## Keputusan implementasi

- **Solusi kembar pada assignment.** Matriks biaya punya 4 solusi optimal dengan Z sama. Pasangan yang dilaporkan adalah permutasi optimal pertama menurut urutan `itertools.permutations`. Aturan ini deterministik, membuat 1A dan 1B sebanding, dan sama dengan "Solusi 1" di file Excel. Pasangan mentah dari scipy tetap dicetak di notebook.
- **Solver ILP.** Default PuLP/CBC dengan batas waktu 120 detik. Jika CBC berhenti tanpa bukti optimal, model PuLP yang sama diselesaikan ulang dengan HiGHS. Ini terjadi pada 2B: relaksasi Big-M dengan M = 100 lemah, dan CBC berhenti pada gap ≈1,5% dengan solusi 8.271,03. HiGHS membuktikan optimum 8.270,82 dalam sekitar 1 detik. Riwayatnya tersimpan di `res["solve_log"]`.
- **Gap optimalitas.** Gap relatif semua solver diset 10⁻⁹. Gap bawaan HiGHS (10⁻⁴) bisa berhenti sekitar 0,8 ribu Rp sebelum optimum.
- **Sweep sensitivitas** memakai HiGHS langsung (33 run selesai sekitar 1,5 menit).

## Verifikasi

[src/verifikasi.py](src/verifikasi.py) mengecek setiap hasil sebelum angkanya dipakai di laporan. Notebook memanggil `assert` pada setiap cek.

| Cek | Hasil |
|---|---|
| Brute force 24 permutasi vs scipy, PuLP, Hungarian | Z sama (750 dan 794,25) |
| Monotonisitas 1B (Z₁ᴮ ≥ Z₁ᴬ) | lulus |
| Simulasi ulang Cₜ dari y, z hasil solver | selisih < 10⁻¹² |
| Kepatuhan kendala ILP | lulus untuk 2A dan 2B |
| Hitung ulang biaya vs objektif solver | sama |
| Solver kedua `scipy.optimize.milp` | Z₂ identik untuk 2A dan 2B |
| Pencocokan dengan `Bagian_1A_1B_Penugasan_Kelompok_4.xlsx` | 22/22 item cocok |

Item yang dicocokkan dengan Excel: Z₁ᴬ, Z₁ᴮ, ΔZ₁, median, baterai yang dipenalti, matriks biaya setelah penalti, minimum dan matriks reduksi baris/kolom, matriks penyesuaian Hungarian (termasuk iterasi antara 1B), pasangan terpilih, dan daftar semua solusi optimal. File Excel tidak memuat Bagian 2A/2B, sehingga Tahap 2 diverifikasi dengan solver kedua dan simulasi ulang.

ΔZ₂ tidak dicek tandanya secara otomatis karena ruang solusi 2A dan 2B tidak saling memuat.

## Output

| Berkas | Isi |
|---|---|
| `fig1_profil_kapasitas.png` | Cₜ terhadap t untuk 2A dan 2B, penanda siklus ganti, garis 70% dan 75%, titik fast charging (wajib) |
| `fig2_heatmap_penugasan.png` | Matriks biaya 1A dan 1B, sel terpilih dibingkai |
| `fig3_rincian_biaya.png` | Batang bertumpuk biaya normal, fast, dan ganti untuk 2A vs 2B |
| `fig4_fast_per_segmen.png` | Jumlah fast charging per 20 siklus |
| `fig5_sensitivitas_cmin.png` | Z₂ terhadap c_min untuk Σy ≤ 2, 3, 4 |
| `fig6_sensitivitas_penalti_1B.png` | Z₁ᴮ terhadap faktor penalti 1,00–1,30 |
| `output/tables/*.csv`, `hasil_kel4.xlsx` | Alokasi 1A, perbandingan 1A/1B, semua solusi optimal, jadwal 2A/2B per siklus, perbandingan 2A/2B, sweep ILP, sweep penalti, tabel pencocokan Excel |

Warna konsisten di semua grafik: Bagian A biru, Bagian B oranye.
