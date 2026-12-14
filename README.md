# Deteksi ASD Multimodal: ROI-Transformer + Fusi Klinis *Cross-Attention* pada ABIDE I dan II

Repositori Tugas Akhir S1 Informatika (versi **Final Sidang**). Penelitian ini mendeteksi *Autism Spectrum Disorder* (ASD)
dari dua sumber data. Sumber pertama adalah matriks konektivitas fungsional rs-fMRI dari data ABIDE I dan II yang
diproses dengan *pipeline* DCAN (atlas Markov 2012 + subkortikal, 205 ROI). Sumber kedua adalah tujuh variabel fenotipik
(klinis). Model usulan adalah **ROI-Transformer** yang memperlakukan setiap ROI sebagai token. Model ini memadukan data
klinis melalui ***cross-attention***. *Baseline* utama (dari proposal) adalah ResNet-50 beku + SVM. Regresi logistik
teraturisasi L2 hanya dipakai sebagai pembanding tambahan (*sanity check*).

> **Status.** Seluruh eksperimen pada naskah Final Sidang selesai dijalankan:
> - skenario utama progresif S1–S5 (baseline proposal → model usulan), termasuk baseline pada ABIDE II (`scripts/13`);
> - pembanding regresi logistik (*sanity check*);
> - analisis tambahan C-PAC;
> - ComBat T5/T6 dan uji efek situs sisa;
> - LOSO-1/2/3;
> - analisis ABIDE II saja;
> - analisis ambang dan kalibrasi.
>
> Data ABIDE tidak disertakan di repositori ini. Lisensi belum ditentukan.

**Metrik.** Metrik utama adalah **akurasi pada ambang 0,5**, sesuai arahan pembimbing. Sensitivitas, F1, dan presisi
menjadi pendukung klinis. ROC-AUC adalah metrik sekunder. AUC validasi tetap dipakai untuk *early stopping* dan
pemilihan hiperparameter.

---

## Ringkasan Hasil Akhir Eksperimen

Semua angka dalam persen. "Pooled OOF" berarti prediksi *out-of-fold* dari kelima lipatan digabung. Nilai dalam
kurung siku adalah CI 95% *bootstrap* (1.000×). Uji beda akurasi memakai McNemar eksak dengan koreksi Holm di dalam
setiap keluarga uji. Tabel lengkap tersedia di `result/tabel/final/` (lihat [`result/README.md`](result/README.md)).

### Penamaan skenario (naskah) dan ID di kode/CSV

Sesuai arahan pembimbing, naskah memakai lima skenario utama yang progresif. ID pada kode dan CSV tidak diubah agar
hasil tetap dapat direproduksi, sehingga beberapa nama berbeda:

| Naskah | Peran | ID di kode / CSV |
|---|---|---|
| **S1** | *Baseline* proposal, ABIDE I: ResNet-50 beku + SVM | `S2` (`oof_S2.npz`, baris S2 di `skenario_ringkasan.csv`) |
| **S2** | *Baseline* proposal, ABIDE II: ResNet-50 beku + SVM | `Baseline ABIDE II` / `S2_abide2` (`scripts/13`, `tabel_baseline_abide2*.csv`) |
| **S3** | Model usulan, ABIDE I: ROI-Transformer + klinis | `S3` |
| **S4** | Model usulan, ABIDE II: ROI-Transformer + klinis | `S5_abide2` |
| **S5** | Model usulan final, ABIDE I + II | `S5` |
| LR-I | Pembanding regresi logistik, ABIDE I | `S1` |
| LR-II | Pembanding regresi logistik, ABIDE II | `S4_abide2` |
| LR-I+II | Pembanding regresi logistik, ABIDE I + II | `S4` |
| T5 / T6 | LR-I+II + ComBat / S5 + ComBat | `T5` / `T6` |

### 1. Skenario utama S1–S5 (DCAN, 5-fold berstrata label + situs, seed 42)

| Skenario | Dataset (N, situs) | Model | **Akurasi** | Sensitivitas | F1 | Presisi | AUC |
|---|---|---|---|---|---|---|---|
| S1 | ABIDE I (1.027; 20) | ResNet-50 beku + SVM (*baseline* proposal) | **53,3 ± 5,3** | 44,6 ± 4,2 | 47,0 ± 4,0 | 50,0 ± 6,8 | 53,8 ± 4,5 |
| S2 | ABIDE II (856; 16) | ResNet-50 beku + SVM (*baseline* proposal) | **55,0 ± 3,2** | 52,8 ± 8,6 | 51,4 ± 5,2 | 50,6 ± 3,7 | 56,0 ± 2,7 |
| S3 | ABIDE I (1.027; 20) | ROI-Transformer + klinis (*cross-attention*) | **66,2 ± 3,1** | 64,2 ± 3,3 | 63,8 ± 2,6 | 63,5 ± 3,7 | 71,8 ± 1,9 |
| S4 | ABIDE II (856; 16) | ROI-Transformer + klinis (*cross-attention*) | **62,4 ± 5,2** | 45,0 ± 16,3 | 51,1 ± 8,5 | 65,1 ± 10,3 | 68,7 ± 5,1 |
| S5 | ABIDE I + II (1.883; 36) | ROI-Transformer + klinis (*cross-attention*), final | **68,2 ± 2,0** | 57,7 ± 5,9 | 62,4 ± 3,6 | 68,2 ± 2,1 | 73,6 ± 1,3 |

Nilai di atas adalah rerata ± SD antarlipatan pada ambang 0,5. Sumber: `result/tabel/skenario_ringkasan.csv`
(S1 = baris `S2`, S3, S5), `tabel_baseline_abide2.csv` (S2), dan kolom "per-fold" `tabel_4_15_abide2_metrik.csv` (S4).

Uji berpasangan pada subjek yang sama (McNemar eksak + Holm):

| A | B | Subjek uji | A benar/B salah | A salah/B benar | Selisih akurasi [IK 95%] | p Holm |
|---|---|---|---|---|---|---|
| S3 | S1 | ABIDE I (1.027) | 296 | 163 | +12,88 [8,5; 16,9] | < 0,0001 |
| S4 | S2 | ABIDE II (856) | 216 | 153 | +7,36 [3,0; 12,0] | 0,0012 |
| S5 (subjek ABIDE II) | S4 | ABIDE II (856) | 158 | 112 | +5,37 [1,8; 9,3] | 0,018 |

- **Baseline proposal mendekati peluang acak pada kedua kohort** (AUC 53,8% dan 56,0%). Fitur citra ImageNet beku
  tidak dapat membaca matriks konektivitas.
- **Model usulan unggul signifikan atas baseline** pada ABIDE I (+12,88 poin) dan ABIDE II (+7,36 poin). Pada ABIDE II
  sensitivitas S4 justru lebih rendah dari S2 (−7,95 poin [−14,4; −1,6]); keunggulannya datang dari spesifisitas dan presisi.
- **Penambahan data membantu ROI-Transformer.** Pada subjek ABIDE II, S5 (latih I + II) unggul +5,37 poin atas S4.
- **Catatan.** Urutan S3 → S4 → S5 dievaluasi pada kohort berbeda; hanya tiga baris tabel di atas yang merupakan uji
  berpasangan.

### 1b. Analisis tambahan: pembanding regresi logistik teraturisasi (*sanity check*)

Model linear teraturisasi adalah pembanding kuat pada data konektivitas (He dkk., 2020; Abraham dkk., 2017), sehingga
dilaporkan terpisah agar keunggulan model usulan tidak dilebih-lebihkan.

| A | B | Subjek uji | A benar/B salah | A salah/B benar | Selisih akurasi [IK 95%] | p Holm |
|---|---|---|---|---|---|---|
| S3 | LR-I (67,0 ± 3,5) | ABIDE I (1.027) | 98 | 106 | −0,76 [−3,4; 1,8] | 1,000 |
| S4 | LR-II (67,3 ± 1,7) | ABIDE II (856) | 115 | 157 | −4,91 [−8,6; −1,4] | 0,026 |
| S5 | LR-I+II (67,9 ± 2,0) | ABIDE I + II (1.883) | 232 | 226 | +0,30 [−1,8; 2,5] | 1,000 |

- ROI-Transformer **setara** dengan regresi logistik pada ABIDE I dan data gabungan, dan **kalah** bila dilatih pada
  ABIDE II saja. Keunggulan model usulan adalah terhadap *baseline* proposal, bukan terhadap model linear yang kuat.

### 2. Harmonisasi ComBat bebas kebocoran (T5, T6) dan uji efek situs sisa

ComBat di-*fit* per lipatan hanya pada data latih, dengan kovariat umur dan jenis kelamin dan tanpa label diagnosis.
Situs yang memiliki kurang dari 5 subjek latih digabung ke batch `RARE`.

| Model (pooled OOF, N = 1.883) | **Akurasi** | Sensitivitas | F1 | Presisi | AUC |
|---|---|---|---|---|---|
| LR-I+II regresi logistik | **67,9** [65,8; 69,9] | 64,5 | 64,8 | 65,2 | 73,6 |
| T5 = LR-I+II + ComBat | **66,5** [64,5; 68,7] | 63,6 | 63,6 | 63,6 | 71,4 |
| S5 ROI-Transformer + klinis | **68,2** [66,1; 70,3] | 57,7 | 62,5 | 68,2 | 73,4 |
| T6 = S5 + ComBat | **67,2** [65,1; 69,5] | 62,9 | 63,8 | 64,7 | 72,8 |

- **ComBat tidak menaikkan akurasi.**
  - T5 − LR-I+II = −1,33 poin [−2,8; 0,0], p Holm 0,139.
  - T6 − S5 = −1,01 poin [−2,5; 0,6], p Holm 0,240.
  - Kedua selisih tidak signifikan.
  - Pada T6, sensitivitas naik 5,2 poin [3,1; 7,6], tetapi spesifisitas turun 6,3 poin.
- **ComBat menghapus hampir seluruh informasi situs.** Pengklasifikasi identitas situs (35 situs, N = 1.880, tanpa batch
  `RARE`) mencapai *balanced accuracy* **39,3% → 5,1%**, sedangkan peluang acaknya 2,9%. Median η² per *edge* turun
  dari 0,049 ke 0,005. Proporsi *edge* yang berbeda signifikan antarsitus (Bonferroni) turun dari 58,8% ke 0,05%.
- **Kesimpulan:** efek situs bukan penghambat utama akurasi pada data ini.

### 3. Generalisasi lintas situs: *Leave-One-Site-Out* (36 situs, N = 1.883)

| Konfigurasi | **Akurasi** (pooled) | Sensitivitas | F1 | Presisi | AUC | Akurasi rerata 33 situs (berbobot N) ± SD antarsitus |
|---|---|---|---|---|---|---|
| LOSO-1 regresi logistik | **66,9** [64,7; 69,0] | 66,2 | 64,8 | 63,4 | 72,6 | 67,3 ± 7,7 |
| LOSO-2 ROI-Transformer + klinis | **67,3** [65,1; 69,4] | 59,9 | 62,7 | 65,8 | 72,5 | 67,9 ± 8,7 |
| LOSO-3 ROI-Transformer + klinis + ComBat | **67,8** [65,6; 70,0] | 62,1 | 63,9 | 65,8 | 71,7 | 68,1 ± 8,7 |

- **Cara ComBat dipakai pada LOSO-3.** Situs uji tidak pernah terlihat saat pelatihan. Karena itu situs uji diberi
  γ = 0 dan δ = 1, yaitu *grand mean* ditambah efek kovariat.
- **Tidak ada perbedaan signifikan antarkonfigurasi LOSO:**
  - LOSO-2 vs LOSO-1: +0,37 poin, p Holm 1,000.
  - LOSO-3 vs LOSO-2: +0,48 poin, p Holm 1,000.
- **LOSO tidak berbeda signifikan dari validasi silang 5-fold:**
  - LOSO-1 vs LR-I+II: −0,96 poin, p Holm 0,537.
  - LOSO-2 vs S5: −0,90 poin, p Holm 0,537.
  - Artinya, model dapat diterapkan ke situs baru tanpa penurunan akurasi yang terdeteksi.
- **Variasi antarsitus besar** (SD akurasi sekitar 8 poin).
- **Situs yang tidak masuk statistik per situs.** Tiga situs tetap dihitung dalam pooled, tetapi tidak dalam rerata
  per situs. A2_KUL_3 dan A2_NYU_2 hanya berisi ASD, sedangkan A2_UCLA_1 hanya berisi 3 subjek.

### 4. Subkohort ABIDE II saja (N = 856, 16 situs)

Baseline S2 (ResNet-50 beku + SVM, latih ABIDE II): akurasi **55,0** [51,5; 58,3], sensitivitas 52,8, F1 51,7,
presisi 50,6, AUC 55,4 (pooled OOF; `tabel_baseline_abide2.csv`).


| Model, dievaluasi pada subjek ABIDE II | **Akurasi** | Sensitivitas | F1 | Presisi | AUC |
|---|---|---|---|---|---|
| LR-II regresi logistik (latih ABIDE II saja; kode `S4_abide2`) | **67,3** [64,4; 70,7] | 60,5 | 62,8 | 65,2 | 72,5 |
| **S4** ROI-Transformer + klinis (latih ABIDE II saja; kode `S5_abide2`) | **62,4** [59,1; 65,5] | 44,9 | 52,1 | 62,1 | 66,8 |
| LR-I+II (latih ABIDE I + II), subjek ABIDE II | **67,9** [64,5; 71,0] | 62,3 | 63,9 | 65,5 | 72,1 |
| S5 (latih ABIDE I + II), subjek ABIDE II | **67,8** [64,7; 70,9] | 53,1 | 60,0 | 69,0 | 71,7 |

- **ROI-Transformer butuh data besar.** Bila dilatih pada ABIDE II saja (S4), akurasinya 4,91 poin lebih rendah daripada
  regresi logistik LR-II [−8,6; −1,4], p Holm 0,026 (signifikan).
- **Penambahan ABIDE I menolong ROI-Transformer.** Model yang dilatih pada data gabungan naik **+5,37 poin**
  [1,8; 9,3], p Holm 0,018 (signifikan).
- **Regresi logistik tidak terpengaruh jumlah data.** Selisihnya +0,58 poin, p Holm 0,774.
- **Catatan:** S4 (`S5_abide2`) memakai 6 fitur klinis efektif (lihat Catatan Reproduktivitas).

### 5. Kalibrasi probabilitas (*Platt scaling*) dan ambang keputusan (S5, pooled OOF, N = 1.883)

Analisis ini dilakukan *post-hoc*. Semua ambang dan kalibrator dipilih per lipatan dari prediksi **validasi** saja.

| Metode | **Akurasi** | Sensitivitas | F1 | Presisi | Spesifisitas | Brier | ECE (10 bin) |
|---|---|---|---|---|---|---|---|
| Ambang 0,5 (utama) | **68,2** | 57,7 | 62,5 | 68,2 | 77,1 | 0,215 | 0,084 |
| Ambang validasi (sensitivitas ≥ 75%) | **66,6** | 74,0 | 67,1 | 61,3 | 60,3 | 0,215 | 0,084 |
| Youden validasi | **66,8** | 69,4 | 65,7 | 62,4 | 64,5 | 0,215 | 0,084 |
| Platt + 0,5 | **68,2** | 56,0 | 61,8 | 69,0 | 78,7 | 0,207 | **0,025** |
| Isotonik + 0,5 | **66,2** | 64,4 | 63,6 | 62,9 | 67,7 | 0,211 | 0,044 |

- **Menurunkan ambang menaikkan sensitivitas.** Ambang "sensitivitas ≥ 75%" menaikkan sensitivitas dari 57,7% ke 74,0%
  (+16,3 poin). Akurasi turun 1,59 poin [−3,4; 0,3], p Holm 0,257 (tidak signifikan).
- **Platt scaling memperbaiki kalibrasi tanpa mengubah akurasi.** ECE turun dari 0,084 ke 0,025, sedangkan akurasi
  berubah +0,05 poin (p Holm 1,000).
- **Isotonik dan T6.** Isotonik menurunkan akurasi 2,02 poin (p Holm 0,095). Hasil T6 tersedia di
  `ambang_kalibrasi_metrik.csv`.

---

## Catatan Reproduktivitas & Keterbatasan Dataset

### `HANDEDNESS_CATEGORY` kosong pada seluruh subjek ABIDE II

Di dalam cache DCAN (`data_abide12_dcan.npz`), kolom `HANDEDNESS_CATEGORY` **kosong (NaN) untuk seluruh 856 subjek
ABIDE II**. Hal ini terkonfirmasi oleh peringatan pada `result/log/final/log_tahap3.txt`. Dampaknya berbeda per analisis:

| Analisis | Perlakuan nilai kosong | Dampak |
|---|---|---|
| S5, T6, LOSO-2, LOSO-3 (latih ABIDE I + II) | Imputasi median di-*fit* per lipatan pada data latih (`training.prep_clin_safe`). Median tersebut praktis berasal dari subjek **ABIDE I** di data latih lipatan itu. | Semua subjek ABIDE II menerima nilai yang sama. Variabel ini tidak membawa informasi lateralitas untuk ABIDE II. |
| S4 / `S5_abide2` (latih ABIDE II saja) | Kolom kosong seluruhnya, sehingga diisi konstanta 0 (`final_eval._fill_empty_clinical`, commit `6a83cd8`) agar dimensi token klinis tetap 7. | Model memakai **6 fitur klinis efektif**. Nilainya **bukan** median ABIDE I. |
| S3 (ABIDE I saja) | Imputasi median per lipatan seperti biasa | Tidak terdampak. |
| S1, S2 (ResNet), LR-I, LR-II, LR-I+II, T5, LOSO-1 | Tidak memakai fitur klinis | Tidak terdampak. |

- **Dugaan penyebab (belum diverifikasi).** `dcan._hand()` hanya mengenali kode teks (awalan r/l/a/m), sedangkan
  `participants.tsv` ABIDE II kemungkinan memakai kode angka. Periksa berkas fenotipik mentah ABIDE II sebelum
  mengutip penyebab ini.
- **Sengaja tidak diperbaiki.** Pemetaan tidak diubah di repositori agar seluruh angka naskah Final Sidang tetap dapat
  direproduksi. Bila diperbaiki, S5, T6, LOSO-2/3, dan `S5_abide2` harus dijalankan ulang.

### Catatan reproduktivitas lain

- **Pembagian data.** Lipatan dibuat dengan `make_folds`: 5-fold berstrata label + situs, seed 42, strata < 5 subjek
  digabung per label. Lipatan S4/S5 disimpan di cache dan dipakai ulang oleh T5, T6, uji efek situs, dan analisis ambang.
  Lipatan ABIDE II saja dibuat ulang dari subset `src == 2`.
- **Konfigurasi ROI-Transformer: `rs03`.**
  - Dipilih dengan *random search* pada S3 (ABIDE I) berdasarkan **AUC validasi**.
  - Dipakai ulang tanpa *tuning* ulang untuk S5, T6, LOSO-2/3, dan `S5_abide2`.
  - Ensemble 3 seed (0, 1, 2). 15% data latih tiap lipatan dipakai untuk *early stopping*.
- **Kebocoran data dicegah.** Imputasi, standardisasi, ComBat, kalibrator, dan ambang semuanya di-*fit* hanya pada data
  latih atau validasi lipatan.
- **Prediksi validasi S5 direkonstruksi** dari checkpoint `ckpt/S5_f*_s*.pth` dan dicocokkan dengan `oof_S5.npz`.
  Program berhenti dengan galat bila selisihnya > 0,002.
- **Determinisme GPU tidak dijamin.** Pelatihan ulang di GPU lain dapat menggeser angka model dalam beberapa
  persepuluh poin. CSV di `result/` adalah keluaran resmi yang dikutip naskah.
- **Analisis C-PAC tidak sebanding langsung dengan S1–S5.** *Pipeline* (C-PAC) dan atlasnya (CC200) berbeda.

### Keterbatasan lain

- **Satu kali pembagian 5-fold** tanpa validasi silang berulang. Sebagai gantinya, LOSO dilaporkan sebagai uji
  generalisasi.
- **`rs03` dipilih pada ABIDE I** dan tidak di-*tuning* ulang untuk data gabungan atau ABIDE II.
- **Ambang dan kalibrasi ditentukan post-hoc** dan belum diuji pada kohort eksternal.
- **Sinyal klinis pada data C-PAC hampir seluruhnya berasal dari IQ.** Penanda nilai hilang membocorkan diagnosis
  (lihat analisis tambahan C-PAC).
- **Atensi model belum diinterpretasi.**

---

## Kohort

| Tahap | ABIDE I | ABIDE II |
|---|---|---|
| Subjek ASD/kontrol berfenotipik | 1.112 | 1.007 |
| Tidak tersedia di DCAN | 20 | 37 |
| Tanpa deret waktu atlas Markov | 3 | 40 |
| Sisa data < 120 detik setelah *censoring* gerakan (FD ≤ 0,3 mm) | 62 | 74 |
| **Dipakai (ASD / kontrol)** | **1.027 (475 / 552)** | **856 (390 / 466)** |
| Situs | 20 | 16 |

Gabungan: N = 1.883 (865 ASD / 1.018 kontrol), 36 situs, 205 ROI. Kohort analisis tambahan C-PAC: N = 871 (ABIDE I,
CC200, 20 situs).

## Struktur repositori

```
.
├── README.md  requirements.txt  requirements-colab.txt  .gitignore
├── src/
│   ├── config.py         # path (variabel lingkungan), konstanta, hiperparameter dasar, flag penanda hilang
│   ├── data.py           # pembersihan fenotipik, koreksi umur, fold berstrata, cache C-PAC
│   ├── dcan.py           # ABIDE I+II (DCAN): unduh S3, QC gerakan, korelasi, fenotipik ABIDE II
│   ├── models.py         # ROITokenizer, ClinicalTokenizer, CrossAttentionBlock, ROIFusionNet
│   ├── training.py       # 5-fold, early stopping, ensemble seed, random search
│   ├── baselines.py      # baseline linear + prediksi out-of-fold (ComBat opsional)
│   ├── harmonize.py      # ComBat anti-kebocoran (fit pada data latih; situs tak terlihat -> grand mean)
│   ├── resnet_baseline.py# ResNet-50 beku + SVM (baseline proposal S1/S2 naskah)
│   ├── scenarios.py      # definisi & runner skenario S1-S5 + analisis tambahan
│   ├── report.py         # kompilasi ringkasan skenario + uji akurasi berpasangan
│   ├── final_eval.py     # tahap akhir: ComBat T5/T6, LOSO, efek situs, ABIDE II saja, ambang/kalibrasi
│   ├── final_report.py   # tahap akhir: kompilasi CSV + gambar Bab 4
│   ├── stats.py          # AUC + CI bootstrap, McNemar exact + Holm, selisih berpasangan
│   ├── site_eval.py      # evaluasi per situs dari prediksi out-of-fold
│   └── tables.py         # tabel kohort / demografi / data hilang / per situs
├── scripts/              # langkah 00-12 (lihat tabel di bawah) + legacy_func_mean/ (arsip)
├── notebooks/
│   ├── 00_colab_runner.ipynb        # langkah 00-09
│   └── 01_colab_tahap_akhir.ipynb   # langkah 10-12
└── result/               # tabel CSV, gambar, dan log keluaran resmi (lihat result/README.md)
```

## Data dan lingkungan

Data tidak didistribusikan karena ukurannya besar dan terikat syarat penggunaan ABIDE. Kebutuhan data:

1. **DCAN (S1–S5 dan tahap akhir).** Deret waktu ABIDE I+II DCAN diunduh dari S3 oleh `scripts/00` ke
   `ASD_DCAN_DIR`. Matriks konektivitas dan fenotipik disimpan ke `ASD_DATA_DIR/cache/data_abide12_dcan.npz`.
2. **C-PAC (analisis tambahan).** CSV fenotipik `Phenotypic_V1_0b_preprocessed1.csv` (pemisah `;`) diletakkan di
   `ASD_DATA_DIR`. Konektivitas CC200 diunduh oleh `scripts/01` lewat `nilearn.datasets.fetch_abide_pcp`
   (`cpac`, *band-pass*, tanpa GSR, `quality_checked=True`) ke `ASD_DATA_DIR/cache/data_v2.npz`.

Variabel lingkungan (lihat `src/config.py`):

| Variabel | Isi |
|---|---|
| `ASD_DATA_DIR` | Data dan cache |
| `ASD_RESULT_DIR` | Keluaran; default `result/` |
| `ASD_DCAN_DIR` | Unduhan mentah DCAN |
| `ASD_DCAN_ATLAS` | Atlas DCAN; default `Markov2012FreeSurferSubcortical` |
| `ASD_DCAN_MIN_SECONDS` | Sisa detik minimal; default 120 |
| `ASD_ABIDE_DIR` | Cache unduhan nilearn |
| `ASD_MISSING_INDICATORS` | Penanda nilai hilang; default `0` (mati) |

Instalasi:
- Lokal: `pip install -r requirements.txt`.
- Colab: `pip install -r requirements-colab.txt -c constraints.txt`. Lihat notebook.

## Cara menjalankan (langkah 00–12)

Di Colab, gunakan `notebooks/00_colab_runner.ipynb` untuk langkah 00–09 dan `notebooks/01_colab_tahap_akhir.ipynb`
untuk langkah 10–12. Setelah mengganti runtime, jalankan ulang semua sel dari atas: *mount* Drive, *clone*,
`pip install`, lalu `%env`.

| Langkah | Skrip | Keluaran utama | Perangkat |
|---|---|---|---|
| 00 | `00_build_dcan_dataset.py` | `cache/data_abide12_dcan.npz`, `dcan_inclusion_log.csv` | CPU, jaringan |
| 01 | `01_prepare_data_and_tables.py` | cache C-PAC + tabel kohort/demografi/data hilang | CPU |
| 02 | `02_baseline_linear.py` | baseline linear C-PAC | CPU |
| 03 | `03_train_deep.py` | ROI-Transformer C-PAC (none/concat/cross) | GPU |
| 04 | `04_significance_tests.py` | uji berpasangan C-PAC | CPU |
| 05 | `05_diagnostic_frozen_backbones.py` | diagnostik backbone beku (arsip) | GPU |
| 06 | `06_per_site_evaluation.py` | AUC dalam situs C-PAC | CPU |
| 07 | `07_clinical_ablation.py` | ablasi fitur klinis / penanda hilang | CPU |
| 08 | `08_run_scenarios.py` | ID kode S1–S5 = naskah LR-I, S1, S3, LR-I+II, S5 (`oof_S*.npz`, `config_S3.json`, checkpoint S5) | GPU (S2, S3, S5) |
| 09 | `09_compile_scenarios.py` | `skenario_ringkasan.csv`, `skenario_uji_akurasi.csv` | CPU |
| 10 | `10_run_loso.py` | LOSO-1/2/3 | CPU / GPU |
| 11 | `11_run_final.py` | T5, T6, efek situs, prediksi validasi S5, ABIDE II saja | CPU / GPU |
| 12 | `12_compile_final.py` | `tabel/final/*.csv`, `figure/final/*.png` | CPU |
| 13 | `13_run_baseline_abide2.py` | skenario naskah **S2**: baseline proposal (ResNet-50 beku + SVM) pada ABIDE II saja: `tabel_baseline_abide2.csv`, `tabel_baseline_abide2_uji.csv`, `oof_S2_abide2.npz` | GPU disarankan |

```bash
# --- Data DCAN (ABIDE I + II) ---
python scripts/00_build_dcan_dataset.py --inspect      # periksa kolom ABIDE II & nama berkas S3
python scripts/00_build_dcan_dataset.py                # bangun cache penuh (uji kecil: --limit 5)
python scripts/00_build_dcan_dataset.py --check        # periksa keselarasan cache

# --- Analisis tambahan ABIDE I C-PAC ---
python scripts/01_prepare_data_and_tables.py
python scripts/02_baseline_linear.py
python scripts/03_train_deep.py                        # GPU (T4), ±35-60 menit
python scripts/04_significance_tests.py
python scripts/06_per_site_evaluation.py
python scripts/07_clinical_ablation.py

# --- Skenario utama S1-S5 ---
python scripts/08_run_scenarios.py --id S1 S2 S3
python scripts/08_run_scenarios.py --id S4 S5
python scripts/09_compile_scenarios.py

# --- Tahap akhir (prasyarat: cache DCAN, oof_S4.npz, oof_S5.npz, config_S3.json, 15 checkpoint S5) ---
python scripts/11_run_final.py --t5 --site-effect      # Tahap 1, CPU
python scripts/11_run_final.py --t6                    # Tahap 1, GPU (5 fold x 3 seed)
python scripts/11_run_final.py --s5-val                # Tahap 1; bila checkpoint tidak cocok: --rerun-s5
python scripts/10_run_loso.py --config 1               # Tahap 2, CPU
python scripts/10_run_loso.py --config 2               # Tahap 2, GPU (36 situs x 3 seed)
python scripts/10_run_loso.py --config 3               # Tahap 2, GPU + ComBat
python scripts/11_run_final.py --s4-abide2 --s5-abide2 # Tahap 3
python scripts/12_compile_final.py                     # kompilasi; aman diulang, bagian yang belum ada dilewati
python scripts/13_run_baseline_abide2.py              # baseline proposal pada ABIDE II (lipatan = S5_abide2) + McNemar vs S5_abide2
```

Catatan eksekusi:
- **Hasil tersimpan per unit.** Langkah 10–11 menyimpan hasil per unit (lipatan/situs × seed) di `metrics/final/parts/`.
  Bila sesi putus, jalankan ulang perintah yang sama; unit yang sudah selesai akan dilewati.
- **Uji cepat.** `--smoke` (2 epoch) hanya untuk memastikan kode berjalan. Hasilnya **bukan** untuk laporan. Gunakan
  `ASD_RESULT_DIR` terpisah.
- **Skrip yang dipakai naskah untuk ComBat.** `08_run_scenarios.py --supp` juga mempunyai varian T5/T6, tetapi angka
  ComBat di naskah berasal dari `11_run_final.py`. Versi ini mengecualikan subjek validasi saat *fit* ComBat dan
  menghitung uji berpasangan.

## Protokol evaluasi (anti-kebocoran)

- **Lipatan.** 5-fold berstrata label + situs (seed 42); semua model memakai lipatan yang sama.
- **Validasi.** Di setiap lipatan latih, 15% data menjadi validasi untuk *early stopping* (AUC validasi).
- **Pra-proses klinis.** Imputasi median dan *scaler* hanya di-*fit* pada data latih. Penanda nilai hilang **mati**.
- **ComBat.** Di-*fit* hanya pada data latih efektif, dengan kovariat umur dan jenis kelamin dan tanpa diagnosis.
  Situs yang tidak terlihat (LOSO-3) diberi γ = 0 dan δ = 1.
- **Hiperparameter.** Dipilih lewat *random search* berdasarkan AUC validasi, bukan data uji.
- **Statistik.**
  - Metrik dihitung dari pooled OOF dengan CI 95% *bootstrap* 1.000×.
  - Selisih berpasangan memakai *bootstrap* berpasangan.
  - Akurasi diuji dengan McNemar eksak, lalu dikoreksi Holm di dalam setiap keluarga uji.
  - Situs "kecil" (N < 20 atau kelas minoritas < 5) dikeluarkan dari statistik per situs.

---

## Analisis tambahan: ABIDE I C-PAC (CC200, N = 871; langkah 01–07)

Analisis ini dijalankan lebih awal dan menjawab pertanyaan strategi fusi serta kontribusi klinis. Angkanya **tidak
sebanding langsung** dengan S1–S5 karena *pipeline* dan atlasnya berbeda.

**Peringatan validitas: penanda nilai hilang membocorkan diagnosis.** `EYE_STATUS_AT_SCAN` hilang pada 86 subjek CSV,
dan 85 di antaranya ASD. Karena itu, penanda "nilai hilang" memberi sinyal diagnosis lewat artefak pengumpulan data.
Pengaturan default sekarang **tanpa penanda hilang**. Hasil run 1 (dengan penanda) disimpan di
`result/tabel/run1_dengan_penanda_hilang/`.

| Varian klinis | AUC klinis saja | AUC *late fusion* |
|---|---|---|
| (konektivitas saja, pembanding) | — | 0,759 |
| A. 7 fitur + penanda hilang (run 1; tidak dipakai) | 0,737 | 0,810 |
| **B. 7 fitur tanpa penanda hilang (hasil utama)** | **0,659** | **0,779** |
| C. 6 fitur tanpa EYE + penanda hilang | 0,681 | 0,787 |
| D. 6 fitur tanpa EYE, tanpa penanda hilang | 0,660 | 0,779 |
| E. IQ saja | 0,641 | 0,776 |
| F. umur + jenis kelamin saja | 0,467 | 0,754 |

| Model (pooled OOF, N = 871) | Akurasi | Sensitivitas | Presisi | AUC [CI 95%] |
|---|---|---|---|---|
| Klinis saja (SVM) | 0,622 | 0,506 | 0,611 | 0,659 [0,622; 0,696] |
| Konektivitas saja (LogReg) | 0,697 | 0,658 | 0,678 | 0,759 [0,725; 0,791] |
| *Late fusion* (LogReg + SVM) | 0,729 | 0,653 | 0,733 | 0,779 [0,748; 0,810] |
| ROI-Transformer (konektivitas saja) | 0,618 | 0,551 | 0,594 | 0,672 [0,636; 0,707] |
| ROI-Transformer + klinis (concat) | 0,646 | 0,558 | 0,634 | 0,699 [0,666; 0,733] |
| ROI-Transformer + klinis (*cross-attention*) | 0,629 | 0,677 | 0,586 | 0,685 [0,650; 0,722] |

Temuan utama C-PAC:
- **Late fusion unggul tipis atas konektivitas saja.** ΔAUC +0,020 [0,007; 0,033], p Holm 0,018. Keunggulan ini
  konsisten pada 8 dari 10 situs yang memenuhi syarat.
- **Sinyal klinis yang sah hampir seluruhnya berasal dari IQ.**
- **Fusi klinis pada model dalam belum terbukti membantu.**
  - concat − konektivitas saja: +0,027 [−0,009; 0,062].
  - concat − *cross-attention*: +0,014 [−0,021; 0,050].
- **Backbone ImageNet beku tidak membaca matriks konektivitas** (AUC 0,52–0,58).

Tabel lengkap: `result/tabel/`.

**Catatan data C-PAC.**
- `AGE_AT_SCAN` USM dan STANFORD tersimpan ×10 di CSV. `fix_age()` membagi nilai > 64 dengan 10.
- BMI dibuang karena hilang ±91%.
- *Handedness* dibuat biner (kanan / non-kanan).

## Pemecahan masalah

- **`Cache dataset TIDAK sejajar` / `IndexError: boolean index did not match`.** Cache dibuat oleh *builder* versi lama.
  **Jangan memotong array secara manual** karena label akan bergeser. Hapus `data_abide12_dcan*.npz` dan
  `feats_resnet_*.npy` di `cache/`, lalu jalankan ulang `scripts/00_build_dcan_dataset.py` dan
  `scripts/00_build_dcan_dataset.py --check`.
- **`RuntimeError: The size of tensor a (6) must match ... (7)` pada `--s5-abide2`.** Kode yang dipakai masih versi
  sebelum commit `6a83cd8`. Tarik versi terbaru.
- **`participants.tsv` 404 untuk beberapa situs ABIDE II.** Subjek dari situs tersebut dikeluarkan dan dicatat di
  `dcan_inclusion_log.csv`.
- **`checkpoint tidak ada/tidak cocok` pada `--s5-val`.** Ganti dengan `--rerun-s5`.

## Rujukan (periksa ulang detail sebelum dikutip)

- Di Martino dkk., 2014; 2017 — ABIDE I dan ABIDE II.
- Feczko dkk. — ABCD-HCP / DCAN *pipeline*; Craddock dkk., 2012; 2013 — CC200 dan Preprocessed Connectomes Project.
- Johnson dkk., 2007 — ComBat; Fortin dkk., 2017/2018 — ComBat untuk data neuroimaging; Yu dkk., 2018 — ComBat
  untuk konektivitas fungsional multisitus.
- Abraham dkk., 2017 (NeuroImage) dan Heinsfeld dkk., 2018 — validasi lintas situs (LOSO) pada ABIDE; He dkk., 2020
  (NeuroImage) — model linear teraturisasi sebagai pembanding kuat untuk deep learning pada data konektom.
- Kan dkk., 2022 — Brain Network Transformer (NeurIPS).
- Platt, 1999; Guo dkk., 2017 — kalibrasi probabilitas.
