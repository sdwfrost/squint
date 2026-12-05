#!/usr/bin/env python3
"""Generate vector Fig. S7: Empirical runtime complexity & pre-alignment prediction across 19,923 mammalian codon runs."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.0,
    "axes.titlesize": 10.4,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
})

INK = "#1E293B"
SUBINK = "#475569"
MUTED = "#94A3B8"
HAIR = "#D8DFE8"
SURFACE = "#F8F9FB"
INDIGO = "#2B4C7E"
SAGE = "#2E7D73"
OCHRE = "#C2882A"
OCHRE_DK = "#8A5E18"
TERRA = "#B5493A"
PLUM = "#6C5B7B"
CRIMSON = "#9E2A2B"

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "benchmarks" / "toga2_magilla" / "runtime_complexity_summary.json"
OUT_DIR = ROOT / "paper" / "figures"

d = json.loads(DATA_PATH.read_text())
samp = d["unbiased_sample_records"]
t3 = d["tier3_ok_records"]
fails = d["non_ok_records"]
cv = d["cv_on_unbiased_1000_ge300nt"]

Lm = np.array([x["l_mean"] for x in samp], float)
W = np.array([x["wall_s"] for x in samp], float)
Ki = np.array([x["kmer_infl"] for x in samp], float)
y_obs = np.log10(W)
oof_m1 = np.array(cv["M1_N_Lmax"]["oof_pred_ln"], float) / np.log(10.0)
oof_m4 = np.array(cv["M4_full_prealign"]["oof_pred_ln"], float) / np.log(10.0)

t3_Lm = np.array([x["l_mean"] for x in t3], float)
t3_W16eq = np.array([x["wall_s"] * (x["threads"] / 16.0) for x in t3], float)

f_Lm = np.array([x["l_mean"] for x in fails], float)
f_W = np.array([x.get("wall_s") or 1800.0 for x in fails], float)
f_is_oom = np.array([x.get("rc") in (-9, -15) for x in fails], bool)

fig = plt.figure(figsize=(13.6, 4.4), dpi=220, facecolor="white")
gs = GridSpec(1, 3, width_ratios=[1.15, 1.05, 0.95], wspace=0.32, left=0.06, right=0.98, top=0.84, bottom=0.14)

# --- Panel A: Empirical Scaling Curve with L_mean colored by k-mer divergence ---
axA = fig.add_subplot(gs[0, 0])
low_d = Ki < 3.0
mid_d = (Ki >= 3.0) & (Ki < 5.5)
hi_d = Ki >= 5.5
axA.scatter(Lm[low_d], W[low_d], s=14, color=INDIGO, alpha=0.55, edgecolors="none", label=r"Conserved ($k_{\mathrm{infl}} < 3$)")
axA.scatter(Lm[mid_d], W[mid_d], s=16, color=SAGE, alpha=0.62, edgecolors="none", label=r"Moderate ($3 \leq k_{\mathrm{infl}} < 5.5$)")
axA.scatter(Lm[hi_d], W[hi_d], s=20, color=OCHRE, alpha=0.78, edgecolors="none", label=r"Diverged ($k_{\mathrm{infl}} \geq 5.5$)")
axA.scatter(t3_Lm, t3_W16eq, s=22, color=TERRA, alpha=0.80, marker="^", edgecolors="white", linewidths=0.3, label="Tier 3 giants (thread-scaled)")
axA.scatter(f_Lm[f_is_oom], f_W[f_is_oom], s=28, color=CRIMSON, marker="X", zorder=5, label="OOM / signal fail")
axA.scatter(f_Lm[~f_is_oom], f_W[~f_is_oom], s=24, color=PLUM, marker="D", zorder=5, label="Timeouts (28G/120G)")

c4 = cv["M4_full_prealign"]["coefs"]
grid_L = np.geomspace(300, 26000, 120)
for ki_val, jd_val, fN_val, col, ls in [
    (2.1, 0.40, 0.05, INDIGO, "-"),
    (3.5, 0.65, 0.25, SAGE, "--"),
    (8.0, 0.88, 0.80, OCHRE_DK, "-."),
]:
    lnw = (c4["intercept"] + c4["ln_N"] * np.log(850) + c4["ln_Lmean"] * np.log(grid_L)
           + c4["ln_Lrat"] * np.log(1.08) + c4["len_CV"] * 0.08 + c4["ln_kmer_infl"] * np.log(ki_val)
           + c4["jdist_9mer"] * jd_val + c4["frac_seqs_N"] * fN_val + c4["repeat_frac"] * 0.01 + c4["gc_frac"] * 0.50)
    axA.plot(grid_L, np.exp(lnw), color=col, ls=ls, lw=1.6, zorder=4)

axA.set_xscale("log")
axA.set_yscale("log")
axA.set_xlim(250, 145000)
axA.set_ylim(0.5, 45000)
axA.grid(True, which="major", color=HAIR, lw=0.5, alpha=0.6)
axA.set_xlabel(r"Mean unaligned sequence length $L_{\mathrm{mean}}$ (nt)")
axA.set_ylabel("Wall time at 16 threads (s)")
axA.set_title("A   Sub-quadratic length scaling splits by k-mer divergence", loc="left", fontweight="bold", color=INK, pad=8)
axA.legend(frameon=True, facecolor=SURFACE, edgecolor=HAIR, fontsize=6.8, loc="upper left", ncol=1, borderpad=0.35, labelspacing=0.25)

axA.annotate(r"$\it{NLRP1}$ ($L=3.75\,$kb, $k_{\mathrm{infl}}=13.0$)",
             xy=(3751, 1801), xytext=(9500, 95),
             arrowprops=dict(arrowstyle="->", color=INK, lw=0.85, connectionstyle="arc3,rad=0.18"),
             fontsize=7.0, color=INK, bbox=dict(facecolor="white", edgecolor=HAIR, pad=1.8, alpha=0.92))
axA.annotate(r"$\it{TTN}$ (240G OOM at 304 s)",
             xy=(101851, 304.2), xytext=(15000, 26),
             arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.85, connectionstyle="arc3,rad=-0.18"),
             fontsize=7.0, color=CRIMSON, bbox=dict(facecolor="white", edgecolor=HAIR, pad=1.8, alpha=0.92))

# --- Panel B: 5-Fold Cross-Validated Predicted vs Observed ---
axB = fig.add_subplot(gs[0, 1])
lims = [-0.2, 3.8]
axB.plot(lims, lims, color=INK, ls="--", lw=1.1, zorder=1)
axB.fill_between(lims, [v - np.log10(2) for v in lims], [v + np.log10(2) for v in lims], color=SURFACE, alpha=0.9, zorder=0, label=r"$\pm 2\times$ error band")
axB.scatter(oof_m1, y_obs, s=11, color=MUTED, alpha=0.42, edgecolors="none",
            label=f"Size only ($N, L_{{\\max}}$): $R^2_{{\\mathrm{{CV}}}}={cv['M1_N_Lmax']['cv_r2']:.3f}$, p90={cv['M1_N_Lmax']['cv_p90_fold_err']:.2f}$\\times$")
axB.scatter(oof_m4, y_obs, s=13, color=INDIGO, alpha=0.65, edgecolors="none",
            label=f"+ Pre-align feats: $R^2_{{\\mathrm{{CV}}}}={cv['M4_full_prealign']['cv_r2']:.3f}$, med={cv['M4_full_prealign']['cv_med_fold_err']:.2f}$\\times$")
axB.set_xlim(lims)
axB.set_ylim(lims)
ticks = [0, 1, 2, 3]
tlabels = ["1 s", "10 s", "100 s", "1,000 s"]
axB.set_xticks(ticks); axB.set_xticklabels(tlabels)
axB.set_yticks(ticks); axB.set_yticklabels(tlabels)
axB.grid(True, color=HAIR, lw=0.5, alpha=0.6)
axB.set_xlabel("5-fold CV predicted wall time")
axB.set_ylabel("Observed wall time (16 threads)")
axB.set_title("B   Pre-alignment predictors raise CV $R^2$ to 0.899", loc="left", fontweight="bold", color=INK, pad=8)
axB.legend(frameon=True, facecolor=SURFACE, edgecolor=HAIR, fontsize=6.9, loc="upper left", borderpad=0.35)

# --- Panel C: Standardized Pre-Alignment Effect Sizes ---
axC = fig.add_subplot(gs[0, 2])
std_eff = cv["M4_full_prealign"]["std_effects_ln_per_sd"]
labels_map = [
    ("ln_Lmean", r"Mean length $\ln L_{\mathrm{mean}}$", INDIGO),
    ("ln_N", r"Sequence count $\ln N$", INDIGO),
    ("ln_kmer_infl", r"9-mer union inflation $\ln k_{\mathrm{infl}}$", SAGE),
    ("frac_seqs_N", r"Ambiguous N-seq fraction $f_N$", OCHRE),
    ("len_CV", r"Length heterogeneity $\mathrm{CV}(L)$", SAGE),
    ("jdist_9mer", r"Mean 9-mer Jaccard dist $d_J$", SAGE),
    ("gc_frac", r"Coding GC fraction", SUBINK),
    ("repeat_frac", r"Internal repeat fraction", SUBINK),
]
vals = [std_eff[k] for k, _, _ in labels_map][::-1]
lbls = [l for _, l, _ in labels_map][::-1]
cols = [c for _, _, c in labels_map][::-1]
y_pos = np.arange(len(vals))
axC.axvline(0, color=SUBINK, lw=0.8)
axC.barh(y_pos, vals, height=0.62, color=cols, alpha=0.88, edgecolor=INK, linewidth=0.45)
for yp, v in zip(y_pos, vals):
    mult = np.exp(v)
    txt = f"{v:+.2f} ({mult:.2f}$\\times$/SD)"
    if v >= 0:
        axC.text(v + 0.03, yp, txt, va="center", ha="left", fontsize=7.1, color=INK)
    else:
        axC.text(0.03, yp, txt, va="center", ha="left", fontsize=7.1, color=SUBINK)
axC.set_yticks(y_pos)
axC.set_yticklabels(lbls, fontsize=7.6)
axC.set_xlim(-0.12, 1.72)
axC.set_xlabel(r"Standardized log-time effect ($\Delta \ln W$ per $+1\,$SD)")
axC.set_title("C   Pre-alignment drivers (unbiased $n=1{,}000$)", loc="left", fontweight="bold", color=INK, pad=8)
axC.grid(True, axis="x", color=HAIR, lw=0.5, alpha=0.6)

plt.savefig(OUT_DIR / "figS7_runtime_complexity.pdf")
plt.savefig(OUT_DIR / "figS7_runtime_complexity.png", dpi=220)
print("Exported figS7_runtime_complexity.pdf and .png")
