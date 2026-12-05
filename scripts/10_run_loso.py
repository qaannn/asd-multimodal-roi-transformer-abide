"""Langkah 10: leave-one-site-out (LOSO) pada ABIDE I + II (DCAN). Satu situs menjadi data uji, situs lain data latih
(15% di antaranya validasi untuk early stopping). Tiap situs x seed tersimpan terpisah (dapat dilanjutkan).
  LOSO1: konektivitas + LogReg, tanpa ComBat                             (CPU)
  LOSO2: ROI-Transformer + klinis (cross-attention, rs03), tanpa ComBat   (GPU)
  LOSO3: LOSO2 + ComBat; situs uji tak terlihat -> grand mean (gamma=0, delta=1)  (GPU)
  python scripts/10_run_loso.py --config 1
  python scripts/10_run_loso.py --config 2 3 --seeds 0 1 2"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src.config import prepare_environment, SEEDS_FINAL
from src import final_eval as FE
from src import baselines as B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", nargs="+", type=int, choices=[1, 2, 3], default=[1])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_FINAL))
    ap.add_argument("--smoke", action="store_true", help="uji cepat: 2 epoch (hasil TIDAK untuk laporan)")
    a = ap.parse_args()
    prepare_environment(); FE.ensure_dirs()
    D = FE.load_final_dataset("abide12_dcan")
    site = np.asarray(D["site"]).astype(str)
    print(f"LOSO: {len(np.unique(site))} situs sebagai unit uji")
    over = dict(epochs=2, min_epochs=1, patience=1) if a.smoke else None
    for c in a.config:
        print(f"\n===== LOSO{c} =====")
        if c == 1:
            FE.run_linear_units(D, "LOSO1", site, FE.conn_block_ex(D), B.LR_STRONG)
        else:
            FE.run_deep_units(D, f"LOSO{c}", site, tuple(a.seeds), harmonize=(c == 3), unseen_grand_mean=(c == 3), cfg_over=over)


if __name__ == "__main__":
    main()
