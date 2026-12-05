"""Kompilasi tahap akhir -> CSV (result/tabel/final/) dan PNG (result/figure/final/) bergaya Gambar 4.1-4.3.
Bagian yang hasilnya belum ada dilewati dengan pesan, sehingga skrip ini aman dijalankan kapan saja."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import CACHE_DIR, TABEL_DIR, FIGURE_DIR
from . import final_eval as FE

TAB = TABEL_DIR + "final" + os.sep
FIG = FIGURE_DIR + "final" + os.sep
B, O, A = "#257de0", "#f47230", "#00b894"; B2, O2 = "#9cc4f2", "#f9b48f"
T1, T2, GR = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": T2, "axes.labelcolor": T1,
                     "xtick.color": T2, "ytick.color": T2, "axes.spines.top": False, "axes.spines.right": False})
MET = ["Akurasi", "Sensitivitas", "F1", "Presisi", "AUC"]


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GR, lw=0.8); ax.set_axisbelow(True)


def _id(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def _ci(s):
    lo, hi = s.strip("[]").split(";"); return float(lo), float(hi)


def _try(fn, label):
    try:
        return fn()
    except FileNotFoundError as e:
        print(f"[lewati] {label}: {e}")
    return None


def _cache_cols():
    z = np.load(CACHE_DIR + "data_abide12_dcan.npz")
    return z["sub_id"], np.asarray(z["site"]).astype(str), z["src"]


def legacy(tag, mask=None):
    """oof_S4/oof_S5 dari scripts/08 dilengkapi kolom situs & src dari cache (urutan sama)."""
    z = FE.load_oof(tag, legacy=True); sub, site, src = _cache_cols()
    assert (z["sub_id"] == sub).all(), f"oof_{tag}: urutan subjek berbeda dengan cache"
    z = {**z, "site": site, "src": src, "fold": np.asarray(z["fold"]).astype(str)}
    if mask is not None:
        z = {k: (v[mask] if getattr(v, "ndim", 0) >= 1 and len(v) == len(mask) else v) for k, v in z.items()}
    return z


def bar_metrics(models, colors, path, title=None, ylim=(0, 114)):
    """Batang berkelompok per metrik (urutan prioritas: Akurasi -> Sensitivitas -> F1 -> Presisi -> AUC) + CI95."""
    x = np.arange(len(MET)); n = len(models); w = 0.8 / n
    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=200)
    for j, ((name, row), c) in enumerate(zip(models.items(), colors)):
        v = np.array([row[f"{m} (%)"] for m in MET]); ci = np.array([_ci(row[f"{m} CI95"]) for m in MET])
        off = x - 0.4 + w * (j + 0.5)
        ax.bar(off, v, w * 0.95, color=c, label=name, edgecolor="white", lw=1)
        ax.errorbar(off, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt="none", ecolor=T2, elinewidth=0.9, capsize=2)
        for xi, vi, hi in zip(off, v, ci[:, 1]):
            ax.text(xi, hi + 0.8, _id(vi), ha="center", va="bottom", fontsize=6.5, color=T1, rotation=90)
    ax.axhline(50, color=T2, lw=1, ls="--")
    ax.set_xticks(x, ["Akurasi\n(utama)"] + MET[1:]); ax.set_ylim(*ylim); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Nilai (%)"); _grid(ax)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8,
              ncol=2 if max(len(k) for k in models) > 22 else min(n, 4))
    if title:
        ax.set_title(title, fontsize=9, color=T2, pad=28)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
def combat():
    S4, S5, T5, T6 = legacy("S4"), legacy("S5"), FE.load_oof("T5"), FE.load_oof("T6")
    models = {"S4 LogReg": S4, "T5 LogReg + ComBat": T5, "S5 ROI-Transformer": S5, "T6 ROI-Transformer + ComBat": T6}
    tab = FE.model_table(models); tab.to_csv(TAB + "tabel_4_13_combat_metrik.csv", index=False)
    uji = FE.paired_table([("T5 LogReg + ComBat", T5, "S4 LogReg", S4), ("T6 ROI-Transformer + ComBat", T6, "S5 ROI-Transformer", S5)],
                          "ComBat"); uji.to_csv(TAB + "tabel_4_13_combat_uji.csv", index=False)
    spread, sites = zip(*[FE.site_spread(z, n) for n, z in models.items()])
    sp = pd.DataFrame(spread)
    for a_, b_ in (("T5 LogReg + ComBat", "S4 LogReg"), ("T6 ROI-Transformer + ComBat", "S5 ROI-Transformer")):
        ra, rb = sp.set_index("Model").loc[a_], sp.set_index("Model").loc[b_]
        sp = pd.concat([sp, pd.DataFrame([{"Model": f"Perubahan {a_.split()[0]} - {b_.split()[0]}",
                                           **{c: round(ra[c] - rb[c], 1) for c in sp.columns if c.startswith("SD antar")}}])])
    sp.to_csv(TAB + "combat_sd_antar_situs.csv", index=False)
    pd.concat(sites).to_csv(TAB + "combat_per_situs.csv", index=False)
    bar_metrics({k: tab.set_index("Model").loc[k] for k in models}, [B2, B, O2, O], FIG + "gambar_4_4_combat_metrik.png")
    print("=== ComBat: metrik pooled OOF ===\n" + tab[["Model"] + [f"{m} (%)" for m in MET] + ["Akurasi CI95"]].to_string(index=False))
    print("\n=== ComBat: uji berpasangan (McNemar + Holm) ===\n" +
          uji[["A", "B", "A benar/B salah", "A salah/B benar", "p_McNemar", "p_Holm", "dAkurasi (poin %)", "dAkurasi CI95", "dAUC (poin %)"]].to_string(index=False))
    print("\n=== SD antar-situs ===\n" + sp.to_string(index=False))


def site_effect():
    p = FE.FINAL_DIR + "efek_situs_per_fold.csv"
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    pf = pd.read_csv(p); eta = pd.read_csv(FE.FINAL_DIR + "efek_situs_eta2.csv")
    s = pf.groupby("Kondisi", sort=False).agg(BA_rerata=("Akurasi_seimbang", "mean"), BA_SD=("Akurasi_seimbang", "std"),
                                              Akurasi_rerata=("Akurasi", "mean"), Peluang=("Peluang", "mean"), Kelas_situs=("Kelas_situs", "mean"))
    s = s.reset_index().merge(eta, on="Kondisi"); s.to_csv(TAB + "combat_efek_situs.csv", index=False)
    print("\n=== Efek situs sisa ===\n" + s.round(4).to_string(index=False))
    fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=200)
    conds = list(s["Kondisi"]); cols = [O, A]
    for i, c in enumerate(conds):
        v = pf[pf.Kondisi == c]["Akurasi_seimbang"].to_numpy() * 100
        ax.bar(i, v.mean(), 0.55, color=cols[i], edgecolor="white")
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=14, color=T1, zorder=3)
        ax.text(i, max(v.max(), v.mean()) + 3, _id(v.mean()) + "%", ha="center", fontsize=9, color=T1)
    ch = s["Peluang"].mean() * 100
    ax.axhline(ch, color=T2, lw=1, ls="--"); ax.text(-0.42, ch + 1.5, f"peluang ({_id(ch)}%)", fontsize=8, color=T2, ha="left")
    ax.set_xticks(range(len(conds)), conds); ax.set_ylabel("Akurasi seimbang identitas situs (%)"); ax.set_ylim(0, 100); _grid(ax)
    fig.tight_layout(); fig.savefig(FIG + "gambar_4_5_efek_situs.png"); plt.close(fig)


def loso():
    L = {n: FE.load_oof(t) for n, t in (("LOSO-1 LogReg", "LOSO1"), ("LOSO-2 ROI-Transformer", "LOSO2"),
                                         ("LOSO-3 ROI-Transformer + ComBat", "LOSO3")) if os.path.exists(FE.FINAL_DIR + f"oof_{t}.npz")}
    if not L:
        raise FileNotFoundError("oof_LOSO*.npz belum ada")
    pooled = FE.model_table(L); pooled = pooled.drop(columns=[c for c in pooled.columns if "per-fold" in c])
    spread, sites = zip(*[FE.site_spread(z, n) for n, z in L.items()])
    summ = pooled.merge(pd.DataFrame(spread), on="Model"); summ.to_csv(TAB + "tabel_4_14_loso_ringkasan.csv", index=False)
    per = pd.concat(sites); per.to_csv(TAB + "loso_per_situs.csv", index=False)
    pairs = []; names = list(L)
    if "LOSO-2 ROI-Transformer" in L and "LOSO-1 LogReg" in L:
        pairs.append(("LOSO-2 ROI-Transformer", L["LOSO-2 ROI-Transformer"], "LOSO-1 LogReg", L["LOSO-1 LogReg"]))
    if "LOSO-3 ROI-Transformer + ComBat" in L and "LOSO-2 ROI-Transformer" in L:
        pairs.append(("LOSO-3 ROI-Transformer + ComBat", L["LOSO-3 ROI-Transformer + ComBat"], "LOSO-2 ROI-Transformer", L["LOSO-2 ROI-Transformer"]))
    uji = FE.paired_table(pairs, "LOSO") if pairs else pd.DataFrame()
    cv = []
    for ln, leg in (("LOSO-1 LogReg", "S4"), ("LOSO-2 ROI-Transformer", "S5")):
        if ln in L:
            z = _try(lambda: legacy(leg), leg)
            if z is not None:
                cv.append((ln, L[ln], f"{leg} (CV 5-fold)", z))
    if cv:
        uji = pd.concat([uji, FE.paired_table(cv, "LOSO vs CV 5-fold")])
    if len(uji):
        uji.to_csv(TAB + "tabel_4_14_loso_uji.csv", index=False)
    print("\n=== LOSO ringkasan ===\n" + summ[["Model", "Akurasi (%)", "Akurasi CI95", "Sensitivitas (%)", "F1 (%)", "Presisi (%)", "AUC (%)",
                                             "Akurasi rerata berbobot N (%)", "Akurasi rerata tak berbobot (%)", "SD antar-situs Akurasi (poin %)",
                                             "AUC rerata tak berbobot (%)", "Situs dihitung (tidak kecil)"]].to_string(index=False))
    if len(uji):
        print("\n=== LOSO uji berpasangan ===\n" + uji[["Keluarga", "A", "B", "p_McNemar", "p_Holm", "dAkurasi (poin %)", "dAkurasi CI95"]].to_string(index=False))
    # Gambar 4.6: akurasi per situs
    first = per[per.Model == names[0]].sort_values("N", ascending=True)
    order = list(first["Situs"]); yy = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(8, max(5, 0.24 * len(order) + 1.2)), dpi=200)
    for (n, c, mk) in zip(names, [B, O, A], ["o", "s", "D"]):
        t = per[per.Model == n].set_index("Situs").loc[order]
        small = (t["Kecil"] == "Ya").to_numpy(); v = t["Akurasi"].to_numpy() * 100
        ax.scatter(v[~small], yy[~small], s=26, color=c, marker=mk, label=n, zorder=3, edgecolor="white", lw=0.6)
        ax.scatter(v[small], yy[small], s=26, facecolor="white", edgecolor=c, marker=mk, zorder=3, lw=1.1)
    lab = [f"{s} (N={int(first.set_index('Situs').loc[s, 'N'])})" + (" *" if first.set_index('Situs').loc[s, 'Kecil'] == "Ya" else "") for s in order]
    ax.set_yticks(yy, lab, fontsize=7); ax.axvline(50, color=T2, lw=1, ls="--"); ax.set_xlim(0, 100)
    ax.set_xlabel("Akurasi pada situs uji (%) - ambang 0,5"); _grid(ax, "x")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.text(0.01, 0.01, "* situs kecil (N < 20 atau kelas minoritas < 5), ditandai penanda kosong", fontsize=7, color=T2)
    fig.savefig(FIG + "gambar_4_6_loso_per_situs.png"); plt.close(fig)


def abide2():
    S4a, S5a = FE.load_oof("S4_abide2"), _try(lambda: FE.load_oof("S5_abide2"), "S5_abide2")
    _, _, src = _cache_cols(); m2 = src == 2
    S4x, S5x = legacy("S4", m2), legacy("S5", m2)
    assert (S4x["sub_id"] == S4a["sub_id"]).all(), "subjek ABIDE II tidak sejajar"
    models = {"S4_abide2 LogReg (latih II)": S4a}
    if S5a is not None:
        models["S5_abide2 ROI-Transformer (latih II)"] = S5a
    models.update({"S4 LogReg (latih I+II), subjek II": S4x, "S5 ROI-Transformer (latih I+II), subjek II": S5x})
    tab = FE.model_table(models); tab.to_csv(TAB + "tabel_4_15_abide2_metrik.csv", index=False)
    pairs = [("S4 LogReg (latih I+II), subjek II", S4x, "S4_abide2 LogReg (latih II)", S4a)]
    if S5a is not None:
        pairs = [("S5_abide2 ROI-Transformer (latih II)", S5a, "S4_abide2 LogReg (latih II)", S4a)] + pairs + \
                [("S5 ROI-Transformer (latih I+II), subjek II", S5x, "S5_abide2 ROI-Transformer (latih II)", S5a)]
    uji = FE.paired_table(pairs, "ABIDE II"); uji.to_csv(TAB + "tabel_4_15_abide2_uji.csv", index=False)
    print("\n=== ABIDE II saja ===\n" + tab[["Model", "N"] + [f"{m} (%)" for m in MET] + ["Akurasi CI95"]].to_string(index=False))
    print("\n=== ABIDE II uji berpasangan ===\n" + uji[["A", "B", "p_McNemar", "p_Holm", "dAkurasi (poin %)", "dAkurasi CI95"]].to_string(index=False))
    bar_metrics({k: tab.set_index("Model").loc[k] for k in models}, [B, O, B2, O2][:len(models)] if S5a is not None else [B, B2, O2],
                FIG + "gambar_4_7_abide2.png")
    # catatan: [B, O, B2, O2] = latih II (pekat) vs latih I+II (muda)


def thresholds():
    res = []
    for name, tag in (("S5", "S5val"), ("T6", "T6")):
        z = _try(lambda: FE.load_oof(tag), tag)
        if z is None or "val_p" not in z:
            continue
        res.append(FE.threshold_analysis(z, name))
    if not res:
        raise FileNotFoundError("oof_S5val.npz / oof_T6.npz belum ada")
    tab = pd.concat([r[0] for r in res]); thr = pd.concat([r[1] for r in res]); uji = pd.concat([r[2] for r in res])
    tab.to_csv(TAB + "ambang_kalibrasi_metrik.csv", index=False); thr.to_csv(TAB + "ambang_per_fold.csv", index=False)
    uji.to_csv(TAB + "ambang_uji.csv", index=False)
    print("\n=== Analisis ambang & kalibrasi (post-hoc) ===\n" + tab.to_string(index=False))
    print("\n" + thr.to_string(index=False))
    print("\n" + uji[["A", "p_McNemar", "p_Holm", "dAkurasi (poin %)", "dSensitivitas (poin %)", "dPresisi (poin %)"]].to_string(index=False))
    models = list(tab["Model"].unique()); meths = list(tab["Metode"].unique())
    fig, axs = plt.subplots(1, len(models), figsize=(4.6 * len(models), 4.0), dpi=200, sharey=True, squeeze=False)
    for ax, mdl in zip(axs[0], models):
        t = tab[tab.Model == mdl].set_index("Metode").loc[meths]; x = np.arange(len(meths)); w = 0.38
        for off, col, c in ((-w / 2, "Akurasi (%)", B), (w / 2, "Sensitivitas (%)", O)):
            ax.bar(x + off, t[col], w, color=c, label=col.replace(" (%)", ""), edgecolor="white")
            for xi, vi in zip(x + off, t[col]):
                ax.text(xi, vi + 0.8, _id(vi), ha="center", fontsize=6.5, color=T1)
        short = {"Ambang 0,5 (utama)": "0,5\n(utama)", "Youden validasi": "Youden\nvalidasi", "Platt + 0,5": "Platt\n+ 0,5",
                 "Isotonik + 0,5": "Isotonik\n+ 0,5"}
        ax.set_xticks(x, [short.get(m, "Validasi\nsens. ≥ 75%") for m in meths], fontsize=7.5)
        ax.set_title(mdl, fontsize=10, color=T1); ax.axhline(75, color=T2, lw=0.8, ls=":"); _grid(ax); ax.set_ylim(0, 100)
    axs[0][0].set_ylabel("Nilai pada data uji (%)")
    axs[0][0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5 * len(models), 1.06), ncol=2, fontsize=8)
    fig.tight_layout(); fig.savefig(FIG + "gambar_4_8_ambang.png"); plt.close(fig)


def compile_all():
    os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    for fn, lab in ((combat, "ComBat T5/T6"), (site_effect, "efek situs"), (loso, "LOSO"), (abide2, "ABIDE II saja"),
                    (thresholds, "ambang")):
        _try(fn, lab)
    print(f"\nTabel: {TAB}\nGambar: {FIG}")
