# Eksperimen tahap akhir (Bab 4 versi sidang)

Berkas baru (tidak ada berkas lama yang diubah):

| Berkas | Isi |
|---|---|
| `src/final_eval.py` | pelaksana unit kerja yang dapat dilanjutkan, ComBat (termasuk varian grand mean untuk LOSO), metrik, CI bootstrap, McNemar + Holm, per situs, uji efek situs, analisis ambang/kalibrasi |
| `src/final_report.py` | kompilasi CSV + gambar |
| `scripts/10_run_loso.py` | LOSO-1/2/3 |
| `scripts/11_run_final.py` | T5, T6, uji efek situs, prediksi validasi S5, ABIDE II saja |
| `scripts/12_compile_final.py` | semua tabel dan gambar |
| `notebooks/01_colab_tahap_akhir.ipynb` | sel Colab siap pakai |

## Rancangan

* **T5** = S4 (LogReg C = 0,001, *balanced*) + ComBat per fold pada fitur Fisher-z; kovariat umur dan jenis kelamin, tanpa diagnosis; situs < 5 subjek latih → batch `RARE`.
* **T6** = S5 (ROI-Transformer + klinis, cross-attention, rs03, ensemble seed 0/1/2) + ComBat yang di-fit pada subjek latih tanpa subjek validasi (sama dengan `training.train_one_fold(harmonize=True)`), dihitung sekali per fold.
* **Uji efek situs sisa**: per fold luar, StandardScaler → PCA-50 → LogReg multinomial dilatih memprediksi situs; diuji pada fold uji sebelum dan sesudah ComBat (akurasi seimbang dibanding peluang 1/jumlah situs). Ditambah η² ANOVA per edge pada fitur uji *out-of-fold*. Subjek batch `RARE` tidak diklasifikasi.
* **LOSO**: unit = situs (ABIDE I+II). LOSO-3: situs uji tidak terlihat → γ = 0, δ = 1 (grand mean + efek kovariat). Validasi 15% dari situs latih.
* **ABIDE II saja**: `src == 2`, fold dibuat ulang (label + situs, seed 42); rs03 dipakai ulang (dipilih pada ABIDE I, bukan pada ABIDE II).
* **Ambang/kalibrasi (post-hoc)**: dipilih per fold dari prediksi validasi saja: (a) akurasi validasi maksimum dengan sensitivitas validasi ≥ 75%, (b) Youden, (c) Platt + 0,5, (d) isotonik + 0,5. Prediksi validasi S5 direkonstruksi dari checkpoint `ckpt/S5_f*_s*.pth` dan dicocokkan dengan `oof_S5.npz` (galat bila selisih > 0,002).
* **Statistik**: metrik *pooled* OOF + CI95 bootstrap 1.000×; selisih berpasangan dengan CI95 bootstrap berpasangan; McNemar exact pada akurasi; Holm di dalam setiap keluarga uji (kolom `Keluarga`).

## Keluaran (`$ASD_RESULT_DIR/tabel/final/`, `figure/final/`)

| Berkas | Untuk |
|---|---|
| `tabel_4_13_combat_metrik.csv`, `tabel_4_13_combat_uji.csv`, `combat_sd_antar_situs.csv`, `combat_efek_situs.csv`, `combat_per_situs.csv` | Tabel 4.13 / bagian ComBat |
| `tabel_4_14_loso_ringkasan.csv`, `tabel_4_14_loso_uji.csv`, `loso_per_situs.csv` | Tabel 4.14 / LOSO |
| `tabel_4_15_abide2_metrik.csv`, `tabel_4_15_abide2_uji.csv` | Tabel 4.15 / ABIDE II saja |
| `ambang_kalibrasi_metrik.csv`, `ambang_per_fold.csv`, `ambang_uji.csv` | analisis ambang |
| `gambar_4_4_combat_metrik.png` … `gambar_4_8_ambang.png` | gambar Bab 4 |
