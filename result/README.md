# Folder hasil

Folder ini berisi keluaran resmi yang dikutip naskah Final Sidang. Semua berkas berasal dari eksekusi Colab dengan
pengaturan default (tanpa penanda nilai hilang), lalu disalin ke sini. Berkas besar tidak disertakan, yaitu prediksi
*out-of-fold* `metrics/*.npz`, checkpoint `.pth`, dan hasil per unit `metrics/final/parts/`. Berkas tersebut tetap
berada di folder hasil Drive (`ASD_RESULT_DIR`).

Konvensi:
- Nama model di CSV memakai **ID kode**, bukan penamaan naskah. Pemetaan: kode `S2` = naskah S1; `Baseline ABIDE II`
  = naskah S2; `S5_abide2` = naskah S4; kode `S1`/`S4_abide2`/`S4` = pembanding LR-I/LR-II/LR-I+II (lihat README utama).
- Pada `tabel/final/`, persen ditulis dengan titik desimal.
- "pooled" berarti prediksi *out-of-fold* dari semua lipatan digabung.
- `CI95` adalah interval *bootstrap* 1.000×.
- `p_Holm` dikoreksi di dalam setiap nilai kolom `Keluarga`.

## `tabel/` — analisis tambahan ABIDE I C-PAC (CC200, N = 871; langkah 01–07)

| Berkas | Isi | Skrip |
|---|---|---|
| `tabel_alur_kohort.csv` | Alur seleksi subjek (1.112 → 1.035 → 871) | 01 |
| `tabel_demografi.csv` | Karakteristik ASD vs kontrol + uji beda | 01 |
| `tabel_data_hilang.csv` | Persentase nilai hilang per variabel klinis | 01 |
| `tabel_per_situs.csv` | Jumlah subjek ASD/kontrol per situs | 01 |
| `baseline_linear_ringkas.csv` | Baseline linear (mayoritas, situs, klinis SVM, konektivitas LogReg/PCA, *early/late fusion*), ringkasan antarlipatan | 02 |
| `deep_ablation_ringkas.csv` | ROI-Transformer none / concat / *cross-attention* (AUC validasi/uji, akurasi, recall) | 03 |
| `uji_ringkas_oof.csv` | Metrik pooled OOF + CI 95% AUC tiap model | 04 |
| `uji_berpasangan.csv` | ΔAUC *bootstrap* berpasangan + McNemar/Holm antarmodel | 04 |
| `situs_auc.csv` | AUC per situs per model | 06 |
| `situs_ringkasan.csv` | AUC pooled vs AUC dalam situs (berbobot N, rerata ± SD) | 06 |
| `situs_late_fusion_vs_lain.csv` | *Late fusion* vs model lain per situs (jumlah menang, Wilcoxon indikatif) | 06 |
| `ablasi_fitur_klinis.csv` | Ablasi varian A–F (penanda hilang, tanpa EYE, IQ saja, umur + jenis kelamin) | 07 |
| `run1_dengan_penanda_hilang/` | Run 1 **dengan** penanda nilai hilang (analisis sensitivitas; tidak dipakai sebagai hasil utama) | 02–04 |

### Skenario utama S1–S5 (ABIDE I dan ABIDE I + II DCAN; langkah 08–09)

| Berkas | Isi |
|---|---|
| `skenario_ringkasan.csv` | ID kode S1–S5 (= naskah LR-I, S1, S3, LR-I+II, S5): dataset, model, N, rerata ± SD antarlipatan untuk Akurasi (ambang 0,5), AUC, Sensitivitas, Presisi, F1, serta akurasi pada ambang validasi (S3, S5) — sumber Tabel 4.4 naskah |
| `skenario_ringkasan_bab4.md` | Tabel yang sama dalam format Markdown |
| `skenario_uji_akurasi.csv` | Uji akurasi berpasangan S1–S2, S1–S3, S2–S3, S4–S5 (McNemar + Holm, selisih + CI95) — baris S2–S3 (naskah S1 vs S3) menjadi Tabel 4.7; baris S1–S3, S1–S2, S4–S5 (pembanding LR) menjadi Tabel 4.19 |

## `tabel/final/` — eksperimen tahap akhir (ABIDE I + II DCAN, N = 1.883; langkah 10–12)

### ComBat (T5, T6) — Tabel 4.13

| Berkas | Isi |
|---|---|
| `tabel_4_13_combat_metrik.csv` | S4, T5, S5, T6, pooled dan per lipatan: Akurasi, Sensitivitas, F1, Presisi, Spesifisitas, AUC (+ CI95) |
| `tabel_4_13_combat_uji.csv` | T5 vs S4, T6 vs S5: hitungan diskordan (A benar/B salah), McNemar, Holm, selisih tiap metrik + CI95 |
| `combat_per_situs.csv` | Metrik per situs untuk S4/T5/S5/T6, termasuk kolom `Kecil` (N < 20 atau kelas minoritas < 5) |
| `combat_sd_antar_situs.csv` | Rerata berbobot N, rerata tak berbobot, dan SD antarsitus untuk akurasi, sensitivitas, dan AUC (33 dari 36 situs) |

### Uji efek situs sisa

| Berkas | Isi |
|---|---|
| `combat_efek_situs.csv` | Ringkasan sebelum vs sesudah ComBat: *balanced accuracy* pengklasifikasi situs (0,393 → 0,051; peluang 0,029), median/rerata η², % *edge* signifikan (Bonferroni) |
| `efek_situs_per_fold.csv` | *Balanced accuracy* dan akurasi pengklasifikasi situs per lipatan (35 kelas situs) |
| `efek_situs_eta2.csv` | η² ANOVA per *edge* pada fitur uji *out-of-fold* (N = 1.880, 35 situs) |

### *Leave-One-Site-Out* — Tabel 4.14

| Berkas | Isi |
|---|---|
| `tabel_4_14_loso_ringkasan.csv` | LOSO-1/2/3: metrik pooled + CI95, serta rerata berbobot/tak berbobot dan SD antarsitus |
| `tabel_4_14_loso_uji.csv` | LOSO-2 vs LOSO-1, LOSO-3 vs LOSO-2, dan LOSO vs CV 5-fold (S4, S5) |
| `loso_per_situs.csv` | Metrik per situs uji (36 situs) untuk ketiga konfigurasi |
| `info_LOSO2.csv`, `info_LOSO3.csv` | Per situs: AUC validasi ensemble, epoch terbaik tiap seed, durasi (menit) |

### ABIDE II saja — Tabel 4.15

| Berkas | Isi |
|---|---|
| `tabel_4_15_abide2_metrik.csv` | `S4_abide2` (= LR-II), `S5_abide2` (= naskah S4) (latih ABIDE II), serta S4/S5 (latih I+II) yang dievaluasi pada subjek ABIDE II (N = 856) |
| `tabel_4_15_abide2_uji.csv` | Tiga perbandingan berpasangan keluarga "ABIDE II" |
| `info_S5_abide2.csv` | Per lipatan: AUC validasi ensemble, epoch terbaik, durasi |

### Ambang keputusan dan kalibrasi — Tabel 4.16

| Berkas | Isi |
|---|---|
| `ambang_kalibrasi_metrik.csv` | S5 dan T6 × 5 metode (ambang 0,5, sensitivitas validasi ≥ 75%, Youden, Platt + 0,5, isotonik + 0,5): metrik, Brier, ECE (10 bin) |
| `ambang_per_fold.csv` | Ambang terpilih per lipatan dan sensitivitas validasi pada ambang tersebut |
| `ambang_uji.csv` | Setiap metode vs ambang 0,5 (keluarga "Ambang S5" dan "Ambang T6") |

### Baseline proposal pada ABIDE II = skenario naskah S2 (`scripts/13`, permintaan pembimbing)

| Berkas | Isi |
|---|---|
| `tabel_baseline_abide2.csv` | ResNet-50 beku + SVM (latih ABIDE II) dan S5_abide2: metrik pooled + IK 95% + rerata ± SD antarlipatan (N = 856) |
| `tabel_baseline_abide2_uji.csv` | McNemar exact + Holm: S5_abide2 vs baseline ABIDE II, selisih tiap metrik + IK 95% |

Keluaran resmi eksekusi Colab (lihat `log/final/log_tahap4_baseline_abide2.txt`). Sumber Tabel 4.4 (baris S2), 4.7 (S4 vs S2), 4.15, dan 4.17 naskah.

### Lain-lain

| Berkas | Isi |
|---|---|
| `info_T6.csv` | T6 per lipatan: AUC validasi ensemble, epoch terbaik tiap seed, durasi |

Rekap uji berpasangan tahap akhir (Tabel 4.17 naskah) adalah gabungan baris `*_uji.csv` di atas.

## `figure/final/` — gambar Bab 4 (dibuat oleh `scripts/12`)

| Berkas | Isi |
|---|---|
| `gambar_4_4_combat_metrik.png` | Batang metrik (akurasi, sensitivitas, F1, presisi, AUC) + CI95 untuk S4, T5, S5, T6 |
| `gambar_4_5_efek_situs.png` | *Balanced accuracy* pengklasifikasi identitas situs sebelum/sesudah ComBat (titik = lipatan; garis = peluang) |
| `gambar_4_6_loso_per_situs.png` | Akurasi per situs uji LOSO-1/2/3 (situs kecil ditandai) |
| `gambar_4_7_abide2.png` | Batang metrik + CI95 keempat model pada subjek ABIDE II |
| `gambar_4_8_ambang.png` | Metrik uji per metode ambang/kalibrasi, panel S5 dan T6 (garis titik = 75%) |

`figure/situs_auc.png` (C-PAC, `scripts/06`) tidak disertakan. Salin dari folder hasil di Drive bila diperlukan.

## `log/final/` — log eksekusi Colab tahap akhir

| Berkas | Isi |
|---|---|
| `log_tahap1.txt` | T5, uji efek situs, T6, prediksi validasi S5 (lengkap, termasuk baris per unit × seed) |
| `log_tahap2.txt` | LOSO-1/2/3 (lengkap, per situs × seed) |
| `log_tahap3.txt` | ABIDE II saja (lengkap; lihat catatan di bawah) |
| `log_tahap1_ringkas.txt`, `log_tahap2_ringkas.txt`, `log_tahap3_ringkas.txt` | Versi ringkas: hanya baris ringkasan per model (tanpa baris per unit dan tanpa run yang gagal) |
| `log_kompilasi.txt` | Keluaran `scripts/12` |
| `log_tahap4_baseline_abide2.txt` | `scripts/13`: baseline ResNet-50 beku + SVM pada ABIDE II (naskah S2) dan uji vs `S5_abide2` |

Catatan:
- **`log_tahap3.txt` memuat run yang gagal di bagian awal.** Run tersebut berhenti dengan `RuntimeError` (6 vs 7)
  sebelum commit `6a83cd8`. Bagian berikutnya adalah run ulang yang berhasil.
- **Peringatan HANDEDNESS.** Kedua versi log tahap 3 memuat peringatan bahwa `HANDEDNESS_CATEGORY` kosong untuk
  seluruh 856 subjek ABIDE II.
- **Angka ringkasan sama.** Angka di versi lengkap dan versi ringkas identik dengan CSV di `tabel/final/`.
- **Path di dalam log** merujuk ke folder Google Drive tempat eksekusi dijalankan.
