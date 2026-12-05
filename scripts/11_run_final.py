"""Langkah 11 (tahap akhir): ComBat T5/T6, uji efek situs sisa, ABIDE II saja, dan prediksi validasi S5 untuk analisis ambang.
Setiap fold x seed tersimpan di <ASD_RESULT_DIR>/metrics/final/parts/ -> bila sesi Colab putus, jalankan ulang perintah yang
sama; unit yang sudah selesai dilewati.
  python scripts/11_run_final.py --t5 --site-effect          # CPU, beberapa menit
  python scripts/11_run_final.py --t6                        # GPU, 5 fold x 3 seed
  python scripts/11_run_final.py --s5-val                    # GPU/CPU, memuat checkpoint S5 (tanpa pelatihan)
  python scripts/11_run_final.py --s4-abide2 --s5-abide2     # ABIDE II saja (S5_abide2 butuh GPU)"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import prepare_environment, SEEDS_FINAL
from src import final_eval as FE
from src import baselines as B


def main():
    ap = argparse.ArgumentParser()
    for f in ("t5", "t6", "site-effect", "s5-val", "rerun-s5", "s4-abide2", "s5-abide2"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_FINAL))
    ap.add_argument("--smoke", action="store_true", help="uji cepat: 2 epoch (hasil TIDAK untuk laporan)")
    a = ap.parse_args()
    prepare_environment(); FE.ensure_dirs()
    over = dict(epochs=2, min_epochs=1, patience=1) if a.smoke else None
    seeds = tuple(a.seeds)

    if a.t5 or a.t6 or a.site_effect or a.s5_val or a.rerun_s5:
        D = FE.load_final_dataset("abide12_dcan")
        if a.t5:
            print("\n===== T5: S4 + ComBat per fold (LogReg) =====")
            FE.run_linear_units(D, "T5", D["fold"], FE.conn_block_ex(D, harmonize=True), B.LR_STRONG)
        if a.site_effect:
            print("\n===== Uji efek situs sisa (pengklasifikasi identitas situs) =====")
            per_fold, eta = FE.site_effect_analysis(D)
            per_fold.to_csv(FE.FINAL_DIR + "efek_situs_per_fold.csv", index=False); eta.to_csv(FE.FINAL_DIR + "efek_situs_eta2.csv", index=False)
            print(per_fold.groupby("Kondisi")[["Akurasi_seimbang", "Peluang"]].agg(["mean", "std"]).round(3).to_string())
            print(eta.round(4).to_string(index=False))
        if a.t6:
            print("\n===== T6: S5 + ComBat per fold (ROI-Transformer rs03, ensemble seed) =====")
            FE.run_deep_units(D, "T6", D["fold"], seeds, harmonize=True, cfg_over=over)
        if a.s5_val:
            print("\n===== S5: prediksi validasi dari checkpoint (untuk analisis ambang) =====")
            FE.recover_s5_val(D, seeds)
        if a.rerun_s5:
            print("\n===== S5 dilatih ulang (cadangan bila checkpoint tidak ada) -> oof_S5val.npz =====")
            FE.run_deep_units(D, "S5val", D["fold"], seeds, harmonize=False, cfg_over=over)
        del D
    if a.s4_abide2 or a.s5_abide2:
        D2 = FE.load_final_dataset("abide2_dcan")
        if a.s4_abide2:
            print("\n===== S4_abide2: LogReg, ABIDE II saja =====")
            FE.run_linear_units(D2, "S4_abide2", D2["fold"], FE.conn_block_ex(D2), B.LR_STRONG)
        if a.s5_abide2:
            print("\n===== S5_abide2: ROI-Transformer + klinis (rs03), ABIDE II saja =====")
            FE.run_deep_units(D2, "S5_abide2", D2["fold"], seeds, harmonize=False, cfg_over=over)


if __name__ == "__main__":
    main()
