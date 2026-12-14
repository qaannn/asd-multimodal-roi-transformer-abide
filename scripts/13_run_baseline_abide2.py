"""Langkah 13 (tahap akhir, permintaan pembimbing): baseline proposal ResNet-50 beku + SVM pada ABIDE II saja.

Metode sama dengan S2 (src/resnet_baseline.py: matriks konektivitas -> citra 224x224 -> ResNet-50 ImageNet beku ->
StandardScaler per fold -> SVM RBF C = 1, class_weight balanced). Data dan lipatan sama persis dengan S5_abide2
(final_eval.load_final_dataset("abide2_dcan"): src == 2, N = 856, 16 situs, 5-fold berstrata label + situs, seed 42);
kesamaan sub_id dan lipatan dengan oof_S5_abide2.npz diperiksa sebelum uji berpasangan.

Keluaran:
  <ASD_RESULT_DIR>/metrics/final/oof_S2_abide2.npz   pred/score (format tahap akhir) + oof_preds, oof_probs, oof_scores, y_true
  <ASD_RESULT_DIR>/tabel/final/tabel_baseline_abide2.csv       metrik pooled + IK 95% bootstrap + rerata ± SD antarlipatan
  <ASD_RESULT_DIR>/tabel/final/tabel_baseline_abide2_uji.csv   McNemar exact + Holm: S5_abide2 vs baseline ABIDE II

Prediksi kelas (metrik utama, ambang 0,5) = SVC.predict, yaitu tanda decision_function, sama seperti S2.
oof_probs = probabilitas terkalibrasi Platt (CalibratedClassifierCV sigmoid, 5-fold di dalam data latih tiap lipatan);
hanya disimpan sebagai pelengkap dan TIDAK dipakai untuk metrik maupun uji. AUC dihitung dari decision_function.

  python scripts/13_run_baseline_abide2.py            # fitur ResNet: GPU disarankan (CPU tetap jalan, lebih lambat)
Unit per lipatan disimpan di metrics/final/parts/ -> bila sesi putus, jalankan ulang; lipatan yang selesai dilewati."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.calibration import CalibratedClassifierCV

from src.config import prepare_environment, TABEL_DIR
from src import final_eval as FE
from src import baselines as B
from src.resnet_baseline import get_features, resnet_block

TAG, NAME_BASE, NAME_S5 = "S2_abide2", "Baseline ABIDE II: ResNet-50 beku + SVM (latih II)", "S5_abide2 ROI-Transformer (latih II)"
TAB = TABEL_DIR + "final" + os.sep


def run_units(D, F):
    """SVM per lipatan + probabilitas Platt pelengkap; satu berkas per lipatan (dapat dilanjutkan)."""
    y, folds = D["y"], np.asarray(D["fold"]).astype(str)
    block = resnet_block(F); units = FE.unit_names(D, folds)
    for i, u in enumerate(units):
        p = FE._part(TAG, u)
        if os.path.exists(p):
            continue
        t0 = time.time(); te = folds == u; tr = ~te
        Xtr, Xte = block(tr, te)
        clf = B.SVM().fit(Xtr, y[tr])
        cal = CalibratedClassifierCV(B.SVM(), method="sigmoid", cv=5).fit(Xtr, y[tr])
        FE._savez_atomic(p, te=np.where(te)[0], pred=clf.predict(Xte).astype(int), score=clf.decision_function(Xte),
                         prob=cal.predict_proba(Xte)[:, 1])
        print(f"  [{TAG}] lipatan {u} ({i + 1}/{len(units)}) N uji={int(te.sum())} selesai | {time.time() - t0:.0f} dtk", flush=True)
    N = len(y); pred = np.full(N, -1); score = np.full(N, np.nan); prob = np.full(N, np.nan)
    for u in units:
        z = np.load(FE._part(TAG, u)); pred[z["te"]] = z["pred"]; score[z["te"]] = z["score"]; prob[z["te"]] = z["prob"]
    assert (pred >= 0).all() and np.isfinite(score).all(), f"{TAG}: ada subjek tanpa prediksi"
    return FE.save_oof(D, TAG, folds, pred, score, oof_preds=pred, oof_probs=prob, oof_scores=score, y_true=D["y"])


def main():
    prepare_environment(); FE.ensure_dirs(); os.makedirs(TAB, exist_ok=True)
    D2 = FE.load_final_dataset("abide2_dcan")
    print(f"\n===== {TAG}: ResNet-50 beku + SVM (baseline proposal), ABIDE II saja =====")
    F = get_features(D2, "abide2_dcan")
    print(f"  fitur ResNet-50: {F.shape}")
    zb = run_units(D2, F)

    models = {NAME_BASE: zb}
    try:
        z5 = FE.load_oof("S5_abide2")
    except FileNotFoundError:
        z5 = None
        print("[PERINGATAN] oof_S5_abide2.npz belum ada (jalankan: python scripts/11_run_final.py --s5-abide2). "
              "Uji berpasangan dilewati.")
    if z5 is not None:
        assert (z5["sub_id"] == zb["sub_id"]).all(), "sub_id S5_abide2 dan baseline tidak sejajar"
        assert (np.asarray(z5["fold"]).astype(str) == np.asarray(zb["fold"]).astype(str)).all(), \
            "pembagian lipatan berbeda dengan S5_abide2"
        print("  [cek] subjek dan lipatan identik dengan S5_abide2")
        models[NAME_S5] = z5

    tab = FE.model_table(models)
    tab.to_csv(TAB + "tabel_baseline_abide2.csv", index=False)
    cols = ["Model", "N"] + [c for k in ("Akurasi", "Sensitivitas", "F1", "Presisi", "AUC")
                             for c in (f"{k} (%)", f"{k} CI95", f"{k} per-fold (%)")]
    print("\n=== Metrik ABIDE II (pooled OOF, ambang 0,5; IK 95% bootstrap 1.000x; rerata ± SD antarlipatan) ===\n"
          + tab[cols].to_string(index=False))
    print(f"-> {TAB}tabel_baseline_abide2.csv")

    if z5 is not None:
        uji = FE.paired_table([(NAME_S5, z5, NAME_BASE, zb)], "Baseline ABIDE II")
        uji.to_csv(TAB + "tabel_baseline_abide2_uji.csv", index=False)
        print("\n=== Uji berpasangan (McNemar exact + Holm; satu perbandingan -> p Holm = p McNemar) ===\n"
              + uji[["A", "B", "A benar/B salah", "A salah/B benar", "p_McNemar", "p_Holm", "Signifikan (Holm<0,05)",
                     "dAkurasi (poin %)", "dAkurasi CI95", "dAUC (poin %)", "dAUC CI95"]].to_string(index=False))
        print(f"-> {TAB}tabel_baseline_abide2_uji.csv")


if __name__ == "__main__":
    main()
