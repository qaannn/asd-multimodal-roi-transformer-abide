"""Eksperimen tahap akhir (Bab 4 versi sidang):
  B.1  T5 = S4 + ComBat per fold, T6 = S5 + ComBat per fold (rs03, ensemble 3 seed), uji efek situs sisa.
  B.2  Leave-one-site-out (LOSO) ABIDE I+II: LOSO1 LogReg, LOSO2 ROI-Transformer+klinis, LOSO3 = LOSO2 + ComBat
       (situs uji tidak terlihat -> dinormalkan ke grand mean, tanpa koreksi situs).
  B.3  ABIDE II saja (S4_abide2, S5_abide2) dan analisis ambang/kalibrasi post-hoc (S5, T6).

Metrik UTAMA = akurasi pada ambang 0,5. AUC validasi tetap dipakai untuk early stopping dan pemilihan konfigurasi.
Setiap unit kerja (fold/situs x seed) disimpan ke Drive sebagai berkas kecil di METRICS_DIR/final/parts/, sehingga
eksekusi yang terputus dapat dilanjutkan; unit yang sudah selesai dilewati."""
import os, json, time, re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from .config import METRICS_DIR, CKPT_DIR, CFG, MODEL_KW, SEARCH_SEED, SEEDS_FINAL
from .data import load_dcan_dataset, make_folds
from .harmonize import ComBat, fisher_z, matrices_to_features, features_to_matrices, site_labels_for_combat
from . import baselines as B

FINAL_DIR = METRICS_DIR + "final" + os.sep
PART_DIR = FINAL_DIR + "parts" + os.sep
MODEL_DIR = FINAL_DIR + "model" + os.sep
SPLIT_SEED = 42          # sama dengan training.train_one_fold (pembagian latih/validasi 85/15)
N_BOOT = 1000
MIN_SITE_N, MIN_SITE_MINOR = 20, 5      # situs ditandai "kecil" bila N < 20 atau kelas minoritas < 5


def ensure_dirs():
    for d in (FINAL_DIR, PART_DIR, MODEL_DIR):
        os.makedirs(d, exist_ok=True)


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(s))


def _savez_atomic(path, **arrays):
    """Tulis ke berkas sementara lalu ganti nama: berkas setengah jadi tidak pernah terbaca sebagai 'selesai'."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------------
def _subset(D, m):
    return {k: (v[m] if getattr(v, "ndim", 0) >= 1 and len(v) == len(m) else v) for k, v in D.items()}


def _fill_empty_clinical(D):
    """Kolom klinis yang KOSONG SELURUHNYA pada subset (mis. HANDEDNESS_CATEGORY di ABIDE II) dibuang diam-diam oleh
    SimpleImputer -> token klinis tinggal 6, padahal model mengharapkan 7 (RuntimeError 6 vs 7). Kolom tersebut diisi
    konstanta 0 agar dimensi tetap 7; setelah standardisasi nilainya 0 untuk semua subjek (tidak membawa informasi)."""
    from .config import CLIN7, FEATURES
    D["clin"] = D["clin"].copy()
    for c in CLIN7:
        if np.isnan(D["clin"][:, c]).all():
            D["clin"][:, c] = 0.0
            print(f"  [PERINGATAN] fitur klinis {FEATURES[c]} kosong untuk SEMUA {len(D['y'])} subjek -> diisi konstanta "
                  "(tidak informatif). Model memakai 6 fitur klinis efektif.")
    return D


def load_final_dataset(name):
    """abide12_dcan (fold dari cache, sama dengan S4/S5) | abide2_dcan (src == 2, fold dibuat ulang: label + situs, seed 42)."""
    if name == "abide12_dcan":
        return load_dcan_dataset("abide12_dcan")
    if name == "abide2_dcan":
        D = load_dcan_dataset("abide12_dcan")
        D = _subset(D, D["src"] == 2)
        D["fold"] = make_folds(D["y"], D["site"])
        _fill_empty_clinical(D)
        print(f"Dataset abide2_dcan: N={len(D['y'])} | ASD={int(D['y'].sum())} TD={int((1 - D['y']).sum())} | "
              f"situs={len(set(D['site']))} (fold dibuat ulang)")
        return D
    raise ValueError(name)


def deep_config():
    """Konfigurasi rs03 (dipilih pada S3 lewat AUC validasi). Sumber utama: config_S3.json; cadangan: sample_grid
    deterministik (SEARCH_SEED), karena rs03 selalu konfigurasi acak ke-3 apa pun jumlah trial-nya."""
    p = METRICS_DIR + "config_S3.json"
    if os.path.exists(p):
        j = json.load(open(p))
        if j.get("name") != "rs03":
            print(f"  [PERINGATAN] config_S3.json berisi '{j.get('name')}', bukan rs03. Konfigurasi itu yang dipakai.")
        return j["cfg"], j["model"], j.get("name", "?")
    from .training import sample_grid
    c, m = sample_grid(4, SEARCH_SEED)["rs03"]
    print("  [info] config_S3.json tidak ditemukan; rs03 dibangkitkan ulang dari sample_grid(SEARCH_SEED).")
    return c, m, "rs03"


# ----------------------------------------------------------------------------------------------------------------------
# ComBat (varian dengan situs uji tak terlihat -> grand mean)
# ----------------------------------------------------------------------------------------------------------------------
def combat_labels(site, fit_idx, unseen_grand_mean=False):
    """Seperti harmonize.site_labels_for_combat (situs < 5 subjek latih -> 'RARE'). Bila unseen_grand_mean=True, situs
    yang SAMA SEKALI tidak ada di data latih diberi label tersendiri yang tidak dikenal ComBat, sehingga transform()
    memakai gamma = 0 dan delta = 1 (hanya dinormalkan ke grand mean + efek kovariat) - aturan untuk LOSO-3."""
    lab = site_labels_for_combat(site, fit_idx)
    if unseen_grand_mean:
        site = np.asarray(site).astype(str)
        unseen = ~np.isin(site, np.unique(site[fit_idx]))
        lab = np.where(unseen, "__UNSEEN__", lab)
    return lab


def _cov(D, fit_idx):
    c = np.asarray(D["clin"][:, [0, 1]], np.float64)               # umur, jenis kelamin (BUKAN diagnosis)
    return np.where(np.isnan(c), np.nanmedian(c[fit_idx], axis=0), c)


def harmonize_matrices_ex(D, fit_idx, unseen_grand_mean=False, F=None):
    """Matriks seluruh subjek setelah ComBat yang dipelajari HANYA dari fit_idx (lihat harmonize.harmonize_matrices)."""
    R = D["M"].shape[-1]; iu = np.triu_indices(R, k=1)
    F = matrices_to_features(D["M"], iu) if F is None else F
    cov = _cov(D, fit_idx); batch = combat_labels(D["site"], fit_idx, unseen_grand_mean)
    cb = ComBat().fit(F[fit_idx], batch[fit_idx], cov[fit_idx])
    return features_to_matrices(cb.transform(F, batch, cov), R, iu)


def conn_block_ex(D, harmonize=False, unseen_grand_mean=False):
    """Blok fitur LogReg (segitiga atas). harmonize=True: ComBat pada ruang Fisher-z dari data latih fold ini (= T5)."""
    X = B._conn_features(D)
    Z = fisher_z(X).astype(np.float32) if harmonize else None
    from sklearn.preprocessing import StandardScaler

    def f(tr, te):
        if harmonize:
            cov = _cov(D, tr); batch = combat_labels(D["site"], tr, unseen_grand_mean)
            cb = ComBat().fit(Z[tr], batch[tr], cov[tr])
            A, Bt = cb.transform(Z[tr], batch[tr], cov[tr]), cb.transform(Z[te], batch[te], cov[te])
        else:
            A, Bt = X[tr], X[te]
        sc = StandardScaler(); return sc.fit_transform(A), sc.transform(Bt)
    return f


# ----------------------------------------------------------------------------------------------------------------------
# Pelaksana unit kerja (dapat dilanjutkan)
# ----------------------------------------------------------------------------------------------------------------------
def unit_names(D, fold_arr):
    """Nama unit: 'f0'..'f4' untuk CV, atau nama situs untuk LOSO (fold_arr berisi string situs)."""
    return [str(u) for u in sorted(np.unique(fold_arr).astype(str))]


def _part(tag, u, s=None):
    return PART_DIR + f"{tag}_{_safe(u)}" + ("" if s is None else f"_s{s}") + ".npz"


def run_linear_units(D, tag, fold_arr, block, clf_factory):
    """LogReg per unit; satu berkas per unit (pred ambang 0,5 = decision_function > 0, skor = decision_function)."""
    ensure_dirs(); y = D["y"]; fold_arr = np.asarray(fold_arr).astype(str)
    units = unit_names(D, fold_arr)
    for i, u in enumerate(units):
        p = _part(tag, u)
        if os.path.exists(p):
            continue
        t0 = time.time(); te = fold_arr == u; tr = ~te
        Xtr, Xte = block(tr, te)
        clf = clf_factory().fit(Xtr, y[tr])
        _savez_atomic(p, te=np.where(te)[0], pred=clf.predict(Xte).astype(int), score=clf.decision_function(Xte))
        print(f"  [{tag}] unit {u} ({i + 1}/{len(units)}) N uji={int(te.sum())} selesai | {time.time() - t0:.0f} dtk", flush=True)
    return assemble_linear(D, tag, fold_arr)


def assemble_linear(D, tag, fold_arr):
    N = len(D["y"]); pred = np.full(N, -1); score = np.full(N, np.nan)
    for u in unit_names(D, fold_arr):
        z = np.load(_part(tag, u)); pred[z["te"]] = z["pred"]; score[z["te"]] = z["score"]
    assert (pred >= 0).all(), f"{tag}: ada subjek tanpa prediksi"
    return save_oof(D, tag, fold_arr, pred, score)


def run_deep_units(D, tag, fold_arr, seeds=SEEDS_FINAL, harmonize=False, unseen_grand_mean=False, fusion="cross",
                   cfg_over=None, keep_models=True):
    """ROI-Transformer per unit x seed. ComBat (bila dipakai) dipelajari dari subjek LATIH (tanpa validasi) unit ini,
    sama persis dengan training.train_one_fold(harmonize=True), tetapi dihitung sekali per unit untuk semua seed."""
    from .training import train_one_fold
    ensure_dirs(); y = D["y"]; fold_arr = np.asarray(fold_arr).astype(str)
    c, m, cname = deep_config()
    cfg = {**CFG, **c, **(cfg_over or {})}; mkw = {**MODEL_KW, **m}
    units = unit_names(D, fold_arr)
    code = {u: i for i, u in enumerate(units)}; fold_int = np.array([code[u] for u in fold_arr])
    print(f"[{tag}] konfigurasi {cname} | fusi={fusion} | ComBat={harmonize} (grand mean situs baru={unseen_grand_mean}) | "
          f"{len(units)} unit x {len(seeds)} seed | lr={cfg['lr']:.2e} d_model={mkw['d_model']}", flush=True)
    F = None
    for i, u in enumerate(units):
        todo = [s for s in seeds if not os.path.exists(_part(tag, u, s))]
        if not todo:
            continue
        k = code[u]
        tr_all = np.where(fold_int != k)[0]
        tr, va = train_test_split(tr_all, test_size=0.15, stratify=y[tr_all], random_state=SPLIT_SEED)
        Dk = dict(D); Dk["fold"] = fold_int
        if harmonize:
            if F is None:
                F = matrices_to_features(D["M"], np.triu_indices(D["M"].shape[-1], k=1))
            Dk["M"] = harmonize_matrices_ex(D, tr, unseen_grand_mean, F)
        for s in todo:
            t0 = time.time()
            ck = (MODEL_DIR + f"{tag}_{_safe(u)}_s{s}.pth") if keep_models else None
            o = train_one_fold(Dk, k, fusion, cfg=cfg, model_kw=mkw, seed=s, split_seed=SPLIT_SEED, verbose=False,
                               harmonize=False, ckpt_path=ck)
            assert np.array_equal(np.sort(o["va"]), np.sort(va)), "pembagian validasi tidak konsisten"
            _savez_atomic(_part(tag, u, s), te=o["te"], va=o["va"], p_te=o["p_te"], p_va=o["p_va"],
                          val_auc=o["val_auc"], best_epoch=o["best_epoch"], seconds=time.time() - t0)
            print(f"  [{tag}] unit {u} ({i + 1}/{len(units)}) seed {s}: val AUC {o['val_auc']:.3f} @ep {o['best_epoch']} | "
                  f"{time.time() - t0:.0f} dtk", flush=True)
        del Dk
    return assemble_deep(D, tag, fold_arr, seeds)


def assemble_deep(D, tag, fold_arr, seeds=SEEDS_FINAL):
    """Ensemble seed = rata-rata probabilitas. Menyimpan juga prediksi validasi (untuk analisis ambang post-hoc)."""
    y = D["y"]; N = len(y); fold_arr = np.asarray(fold_arr).astype(str)
    p = np.full(N, np.nan); va_idx, va_unit, va_p, info = [], [], [], []
    for u in unit_names(D, fold_arr):
        parts = [np.load(_part(tag, u, s)) for s in seeds]
        te, va = parts[0]["te"], parts[0]["va"]
        p[te] = np.mean([z["p_te"] for z in parts], 0)
        pv = np.mean([z["p_va"] for z in parts], 0)
        va_idx.append(va); va_unit += [u] * len(va); va_p.append(pv)
        info.append(dict(unit=u, val_auc_ensemble=roc_auc_score(y[va], pv) if len(np.unique(y[va])) == 2 else np.nan,
                         best_epochs=[int(z["best_epoch"]) for z in parts], menit=sum(float(z["seconds"]) for z in parts) / 60))
    assert not np.isnan(p).any(), f"{tag}: ada subjek tanpa prediksi"
    pd.DataFrame(info).to_csv(FINAL_DIR + f"info_{tag}.csv", index=False)
    return save_oof(D, tag, fold_arr, (p >= 0.5).astype(int), p, val_idx=np.concatenate(va_idx),
                    val_unit=np.array(va_unit), val_p=np.concatenate(va_p))


def save_oof(D, tag, fold_arr, pred, score, **extra):
    path = FINAL_DIR + f"oof_{tag}.npz"
    _savez_atomic(path, pred=np.asarray(pred).astype(int), score=np.asarray(score, float), y=D["y"],
                  fold=np.asarray(fold_arr).astype(str), sub_id=D["sub_id"], site=np.asarray(D["site"]).astype(str),
                  src=D.get("src", np.zeros(len(D["y"]), int)), **extra)
    z = np.load(path)
    m = metrics(z["y"], z["pred"], z["score"])
    print(f"[{tag}] SELESAI -> {path}\n        Akurasi {m['acc'] * 100:.1f}% | Sens {m['sens'] * 100:.1f}% | "
          f"F1 {m['f1'] * 100:.1f}% | Presisi {m['prec'] * 100:.1f}% | AUC {m['auc'] * 100:.1f}%", flush=True)
    return z


def load_oof(tag, legacy=False):
    """legacy=True: oof_{S4,S5}.npz hasil scripts/08 di METRICS_DIR (pred, score, y, fold, sub_id)."""
    path = (METRICS_DIR if legacy else FINAL_DIR) + f"oof_{tag}.npz"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} belum ada.")
    return dict(np.load(path))


# ----------------------------------------------------------------------------------------------------------------------
# Prediksi validasi S5 dari checkpoint (tanpa melatih ulang) untuk analisis ambang
# ----------------------------------------------------------------------------------------------------------------------
def recover_s5_val(D, seeds=SEEDS_FINAL, tag="S5", tol=2e-3):
    """S5 (scripts/08) hanya menyimpan prediksi uji. Checkpoint ckpt/S5_f{k}_s{s}.pth dimuat ulang, pembagian validasi
    direkonstruksi (random_state 42), lalu prediksi uji DICOCOKKAN dengan oof_S5.npz sebagai bukti bahwa model yang
    dimuat memang model S5. Bila checkpoint tidak ada / tidak cocok -> galat (jalankan --rerun-s5)."""
    import torch
    from .models import ROIFusionNet
    from .training import prep_clin_safe, predict_proba, DEV
    ref = load_oof("S5", legacy=True)
    assert (ref["sub_id"] == D["sub_id"]).all(), "urutan subjek oof_S5 berbeda dengan cache"
    y = D["y"]; N = len(y); p = np.full(N, np.nan); va_idx, va_unit, va_p = [], [], []
    M_t = torch.from_numpy(D["M"]).float().to(DEV)
    for k in sorted(np.unique(D["fold"])):
        tr_all = np.where(D["fold"] != k)[0]; te = np.where(D["fold"] == k)[0]
        tr, va = train_test_split(tr_all, test_size=0.15, stratify=y[tr_all], random_state=SPLIT_SEED)
        Xs, miss = prep_clin_safe(D, tr)
        X_t, Ms_t = torch.from_numpy(Xs).to(DEV), torch.from_numpy(miss).to(DEV)
        pt, pv = [], []
        for s in seeds:
            path = CKPT_DIR + f"{tag}_f{k}_s{s}.pth"
            if not os.path.exists(path):
                raise FileNotFoundError(f"{path} tidak ada -> jalankan: python scripts/11_run_final.py --rerun-s5")
            ck = torch.load(path, map_location="cpu", weights_only=False)
            net = ROIFusionNet(fusion=ck["fusion"], n_roi=ck["n_roi"], n_clin=ck["n_clin"], **ck["model_kw"]).to(DEV)
            net.load_state_dict(ck["state_dict"]); net.eval()
            pt.append(predict_proba(net, te, M_t, X_t, Ms_t)); pv.append(predict_proba(net, va, M_t, X_t, Ms_t))
        p[te] = np.mean(pt, 0)
        va_idx.append(va); va_unit += [f"{k}"] * len(va); va_p.append(np.mean(pv, 0))
    diff = float(np.max(np.abs(p - ref["score"])))
    print(f"  [S5] selisih maks. prediksi uji checkpoint vs oof_S5.npz = {diff:.2e}")
    if diff > tol:
        raise RuntimeError(f"Checkpoint S5 tidak mereproduksi oof_S5.npz (selisih {diff:.3g}). Jalankan --rerun-s5.")
    return save_oof(D, "S5val", np.asarray(D["fold"]).astype(str), (p >= 0.5).astype(int), p,
                    val_idx=np.concatenate(va_idx), val_unit=np.array(va_unit), val_p=np.concatenate(va_p))


# ----------------------------------------------------------------------------------------------------------------------
# Metrik, CI bootstrap, uji berpasangan
# ----------------------------------------------------------------------------------------------------------------------
METRIC_ORDER = [("acc", "Akurasi"), ("sens", "Sensitivitas"), ("f1", "F1"), ("prec", "Presisi"),
                ("spec", "Spesifisitas"), ("auc", "AUC")]


def _auc(y, s):
    """AUC Mann-Whitney (setara roc_auc_score, termasuk penanganan nilai seri) - jauh lebih cepat untuk bootstrap."""
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def metrics(y, pred, score):
    y = np.asarray(y).astype(int); pred = np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1); prec = tp / max(tp + fp, 1)
    return dict(acc=(tp + tn) / len(y), sens=sens, spec=tn / max(tn + fp, 1), prec=prec,
                f1=0.0 if sens + prec == 0 else 2 * sens * prec / (sens + prec),
                auc=_auc(y, np.asarray(score, float)))


def boot_metrics(y, pred, score, rng, n=N_BOOT, idx_list=None):
    """Matriks (n, 6) metrik bootstrap (urutan METRIC_ORDER). idx_list dapat diberikan agar dua model berpasangan."""
    idx_list = idx_list if idx_list is not None else [rng.integers(0, len(y), len(y)) for _ in range(n)]
    out = np.array([[metrics(y[i], pred[i], score[i])[k] for k, _ in METRIC_ORDER] for i in idx_list])
    return out, idx_list


def model_table(models, seed=42):
    """models: {nama: oof dict}. Pooled OOF + CI95 bootstrap + rata-rata ± SD antar-fold/unit."""
    rows = []
    for name, z in models.items():
        rng = np.random.default_rng(seed); y, pr, sc = z["y"], z["pred"], z["score"]
        m = metrics(y, pr, sc); bm, _ = boot_metrics(y, pr, sc, rng)
        r = {"Model": name, "N": len(y)}
        folds = np.asarray(z["fold"]).astype(str)
        per = pd.DataFrame([metrics(y[folds == f], pr[folds == f], sc[folds == f]) for f in np.unique(folds)])
        for j, (k, lab) in enumerate(METRIC_ORDER):
            lo, hi = np.nanpercentile(bm[:, j], [2.5, 97.5])
            r[f"{lab} (%)"] = round(m[k] * 100, 1)
            r[f"{lab} CI95"] = f"[{lo * 100:.1f}; {hi * 100:.1f}]"
            r[f"{lab} per-fold (%)"] = f"{per[k].mean() * 100:.1f} ± {per[k].std(ddof=1) * 100:.1f}"
        rows.append(r)
    return pd.DataFrame(rows)


def mcnemar_exact(ca, cb):
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    return b, c, (1.0 if b + c == 0 else stats.binomtest(min(b, c), b + c, 0.5).pvalue)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def paired_table(pairs, family, seed=42):
    """pairs: list (nama A, oof A, nama B, oof B) pada subjek SAMA. McNemar exact (akurasi pada ambang masing-masing)
    + Holm dalam satu keluarga uji; selisih semua metrik (A - B) dengan CI95 bootstrap berpasangan."""
    rows = []
    for na, za, nb, zb in pairs:
        assert len(za["y"]) == len(zb["y"]) and (za["y"] == zb["y"]).all(), f"{na} vs {nb}: subjek tidak sama"
        if "sub_id" in za and "sub_id" in zb:
            assert (za["sub_id"] == zb["sub_id"]).all(), f"{na} vs {nb}: urutan sub_id berbeda"
        y = za["y"]; ca, cb = za["pred"] == y, zb["pred"] == y
        n10, n01, p = mcnemar_exact(ca, cb)
        rng = np.random.default_rng(seed)
        bA, idx = boot_metrics(y, za["pred"], za["score"], rng)
        bB, _ = boot_metrics(y, zb["pred"], zb["score"], rng, idx_list=idx)
        mA, mB = metrics(y, za["pred"], za["score"]), metrics(y, zb["pred"], zb["score"])
        r = {"Keluarga": family, "A": na, "B": nb, "N": len(y), "A benar/B salah": n10, "A salah/B benar": n01, "p_McNemar": p}
        for j, (k, lab) in enumerate(METRIC_ORDER):
            d = bA[:, j] - bB[:, j]; lo, hi = np.nanpercentile(d, [2.5, 97.5])
            r[f"d{lab} (poin %)"] = round((mA[k] - mB[k]) * 100, 2); r[f"d{lab} CI95"] = f"[{lo * 100:.1f}; {hi * 100:.1f}]"
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df.insert(7, "p_Holm", holm(df["p_McNemar"].to_numpy()))
        df.insert(8, "Signifikan (Holm<0,05)", np.where(df["p_Holm"] < 0.05, "Ya", "Tidak"))
        df[["p_McNemar", "p_Holm"]] = df[["p_McNemar", "p_Holm"]].round(4)
    return df


# ----------------------------------------------------------------------------------------------------------------------
# Per situs, SD antar-situs, ringkasan LOSO
# ----------------------------------------------------------------------------------------------------------------------
def per_site_table(z, name=""):
    y, pr, sc, site = z["y"], z["pred"], z["score"], np.asarray(z["site"]).astype(str)
    rows = []
    for s in sorted(np.unique(site)):
        m = site == s; n = int(m.sum()); n1 = int(y[m].sum()); n0 = n - n1
        kecil = n < MIN_SITE_N or min(n0, n1) < MIN_SITE_MINOR
        mm = metrics(y[m], pr[m], sc[m])
        rows.append(dict(Model=name, Situs=s, N=n, ASD=n1, TD=n0, Kecil="Ya" if kecil else "Tidak",
                         **{lab: (mm[k] if not (k == "auc" and min(n0, n1) == 0) else np.nan) for k, lab in METRIC_ORDER}))
    return pd.DataFrame(rows)


def site_spread(z, name=""):
    """Ringkasan antar-situs: rata-rata berbobot N, rata-rata tak berbobot, dan SD antar-situs (situs tidak kecil)."""
    t = per_site_table(z, name); ok = t[t["Kecil"] == "Tidak"]; w = ok["N"].to_numpy(float)
    r = {"Model": name, "Jumlah situs": len(t), "Situs dihitung (tidak kecil)": len(ok)}
    for lab in ("Akurasi", "Sensitivitas", "AUC"):
        v = ok[lab].to_numpy(float); good = ~np.isnan(v)
        r[f"{lab} rerata berbobot N (%)"] = round(np.average(v[good], weights=w[good]) * 100, 1)
        r[f"{lab} rerata tak berbobot (%)"] = round(np.nanmean(v) * 100, 1)
        r[f"SD antar-situs {lab} (poin %)"] = round(np.nanstd(v, ddof=1) * 100, 1)
    return r, t


# ----------------------------------------------------------------------------------------------------------------------
# Uji efek situs sisa: pengklasifikasi identitas situs sebelum vs sesudah ComBat
# ----------------------------------------------------------------------------------------------------------------------
def site_effect_analysis(D, n_pca=50, seed=42):
    """Per fold luar: ComBat di-fit pada subjek latih (aturan T5), pengklasifikasi situs (standardisasi -> PCA 50 ->
    LogReg multinomial) dilatih pada fitur latih dan diuji pada fitur uji. Subjek dari batch 'RARE' tidak ikut
    diklasifikasi (identitas situsnya memang digabung). Juga dihitung eta^2 ANOVA per edge pada fitur uji out-of-fold."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Z = fisher_z(B._conn_features(D)).astype(np.float32)
    site = np.asarray(D["site"]).astype(str); fold = D["fold"]
    Zh = np.zeros_like(Z); keep_all = np.zeros(len(site), bool); rows = []
    for k in sorted(np.unique(fold)):
        tr, te = fold != k, fold == k
        cov = _cov(D, tr); batch = combat_labels(site, tr)
        cb = ComBat().fit(Z[tr], batch[tr], cov[tr])
        A_tr, A_te = cb.transform(Z[tr], batch[tr], cov[tr]), cb.transform(Z[te], batch[te], cov[te])
        Zh[te] = A_te
        ktr, kte = batch[tr] != "RARE", batch[te] != "RARE"; keep_all[np.where(te)[0][kte]] = True
        n_cls = len(np.unique(site[tr][ktr]))
        for lab, Xtr, Xte in (("Sebelum ComBat", Z[tr], Z[te]), ("Sesudah ComBat", A_tr, A_te)):
            clf = make_pipeline(StandardScaler(), PCA(n_pca, random_state=seed, svd_solver="randomized"),
                                LogisticRegression(C=1.0, max_iter=3000))
            clf.fit(Xtr[ktr], site[tr][ktr])
            pr = clf.predict(Xte[kte])
            rows.append(dict(fold=int(k), Kondisi=lab, Kelas_situs=n_cls, N_uji=int(kte.sum()),
                             Akurasi_seimbang=balanced_accuracy_score(site[te][kte], pr),
                             Akurasi=(pr == site[te][kte]).mean(), Peluang=1.0 / n_cls))
        print(f"  [efek situs] fold {k}: " + " | ".join(f"{r['Kondisi']}: BA {r['Akurasi_seimbang']:.3f}" for r in rows[-2:]), flush=True)
    per_fold = pd.DataFrame(rows)

    def eta2(X, g):
        g_u, gi = np.unique(g, return_inverse=True); X = X.astype(np.float64)
        mu = X.mean(0); sst = ((X - mu) ** 2).sum(0)
        ssb = sum((gi == j).sum() * (X[gi == j].mean(0) - mu) ** 2 for j in range(len(g_u)))
        k, n = len(g_u), len(g)
        Fv = (ssb / (k - 1)) / ((sst - ssb) / (n - k)); pv = stats.f.sf(Fv, k - 1, n - k)
        return ssb / sst, pv
    s = site[keep_all]; e_b, p_b = eta2(Z[keep_all], s); e_a, p_a = eta2(Zh[keep_all], s)
    m_edges = Z.shape[1]
    eta = pd.DataFrame([dict(Kondisi=lab, N=int(keep_all.sum()), Situs=len(np.unique(s)), Median_eta2=np.median(e),
                             Rerata_eta2=e.mean(), Persen_edge_signifikan_Bonferroni=(p < 0.05 / m_edges).mean() * 100)
                        for lab, e, p in (("Sebelum ComBat", e_b, p_b), ("Sesudah ComBat", e_a, p_a))])
    return per_fold, eta


# ----------------------------------------------------------------------------------------------------------------------
# Analisis ambang & kalibrasi post-hoc (dari prediksi validasi; data uji tidak dipakai untuk memilih)
# ----------------------------------------------------------------------------------------------------------------------
def thr_max_acc_min_sens(y_va, p_va, min_sens=0.75):
    cands = np.unique(np.r_[0.5, p_va]); best, best_acc = 0.5, -1
    for t in cands:
        pr = (p_va >= t).astype(int)
        if ((pr == 1) & (y_va == 1)).sum() / max((y_va == 1).sum(), 1) < min_sens:
            continue
        a = (pr == y_va).mean()
        if a > best_acc + 1e-12 or (np.isclose(a, best_acc) and abs(t - 0.5) < abs(best - 0.5)):
            best, best_acc = t, a
    return float(best)


def _ece(y, p, bins=10):
    e = 0.0; edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= 1))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def threshold_analysis(z, name, min_sens=0.75):
    """Metode: (1) ambang 0,5 [utama]; (2) ambang validasi = akurasi validasi maks. dgn sensitivitas validasi >= 75%;
    (3) Youden validasi; (4) Platt (LogReg pada logit p validasi) + 0,5; (5) isotonik (validasi) + 0,5."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_curve
    y = z["y"]; p = z["score"]; fold = np.asarray(z["fold"]).astype(str)
    vi, vu, vp = z["val_idx"], np.asarray(z["val_unit"]).astype(str), z["val_p"]
    methods = ["Ambang 0,5 (utama)", f"Ambang validasi (sens. >= {int(min_sens * 100)}%)", "Youden validasi",
               "Platt + 0,5", "Isotonik + 0,5"]
    pred = {m: np.full(len(y), -1) for m in methods}; prob = {m: np.full(len(y), np.nan) for m in methods}
    thr_rows = []
    lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
    for u in np.unique(fold):
        te = fold == u; m = vu == u; yv, pv = y[vi[m]], vp[m]
        t_s = thr_max_acc_min_sens(yv, pv, min_sens)
        fpr, tpr, th = roc_curve(yv, pv); t_y = float(np.clip(th[int(np.argmax(tpr - fpr))], 0, 1))
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(lg(pv)[:, None], yv)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, yv)
        p_pl = platt.predict_proba(lg(p[te])[:, None])[:, 1]; p_is = iso.predict(p[te])
        for mth, pp, t in zip(methods, [p[te], p[te], p[te], p_pl, p_is], [0.5, t_s, t_y, 0.5, 0.5]):
            pred[mth][te] = (pp >= t).astype(int); prob[mth][te] = pp
        thr_rows.append(dict(Model=name, fold=u, N_validasi=int(m.sum()), Ambang_sens75=round(t_s, 3), Ambang_Youden=round(t_y, 3),
                             Sens_validasi_pada_ambang=round(((pv >= t_s) & (yv == 1)).sum() / max(yv.sum(), 1), 3)))
    rows, oofs = [], {}
    for mth in methods:
        mm = metrics(y, pred[mth], p)                                     # AUC dari skor mentah (monoton)
        rows.append({"Model": name, "Metode": mth, **{f"{lab} (%)": round(mm[k] * 100, 1) for k, lab in METRIC_ORDER},
                     "Brier": round(float(np.mean((prob[mth] - y) ** 2)), 4), "ECE (10 bin)": round(_ece(y, prob[mth]), 4)})
        oofs[mth] = dict(y=y, pred=pred[mth], score=p, sub_id=z["sub_id"], fold=fold)
    base = methods[0]
    tests = paired_table([(f"{name}: {m}", oofs[m], f"{name}: {base}", oofs[base]) for m in methods[1:]],
                         f"Ambang {name}")
    return pd.DataFrame(rows), pd.DataFrame(thr_rows), tests
