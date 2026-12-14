"""Final publication-polish figure regeneration (V2 pass).

Rebuilds ALL six manuscript figures at A4 single-column width (~15.5 cm,
~6.1 in) with SciencePlots 'science'+'no-latex', Times New Roman everywhere,
~10 pt in-figure text, DPI >= 300, colorblind-safe palette, minimal chart
junk, and consistent (a)/(b) panel labels.

Reads ONLY existing result JSON/CSVs under outputs/. Does not retrain,
overwrite locked_results_v1, or invent numbers.

Figures (filenames kept so builders pick them up):
  fig1_study_framework.png   -> Fig. 1 (study framework schematic)
  fig_i1_domain_shift.png    -> Fig. 2 (LOCO accuracy vs majority + covariate)
  fig_i2_tidal_modulation.png-> Fig. 3 (BHI by tide tercile + Currituck rip fraction)
  fig_i4_geometry_audit.png  -> Fig. 4 (foam-gap IoU/precision/recall vs threshold)
  fig_i3_iribarren.png       -> Fig. 5 (beta sweep kappa + pooled confusion)
  fig_i5_physics_fusion.png  -> Fig. 6 (matched 5-epoch video-only vs fusion)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "figures"
FIG_DPI = 300

# Colorblind-safe palette (consistent across figures).
C_BLUE = "#0072B2"     # video / primary
C_ORANGE = "#E69F00"   # fusion / secondary
C_GREEN = "#009E73"
C_GREY = "#8C8C8C"     # majority baseline / neutral
C_PURPLE = "#6a3d9a"
C_LIGHT = "#B0BEC5"
C_RED = "#D55E00"


def use_style() -> None:
    import scienceplots  # noqa: F401  (registers styles)

    plt.style.use(["science", "no-latex"])
    available = {f.name for f in fm.fontManager.ttflist}
    assert "Times New Roman" in available, "Times New Roman not found in matplotlib fonts"
    plt.rcParams.update(
        {
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 11,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.4,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "savefig.dpi": FIG_DPI,
            "savefig.bbox": "tight",
        }
    )


def panel_label(ax, label: str) -> None:
    """Place (a),(b)... at upper-left OUTSIDE the axes, no overlap."""
    ax.text(
        -0.02,
        1.04,
        label,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    fig.savefig(p, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {p.name}  ({p.stat().st_size//1024} KB)")
    return p


def read_json(rel: str):
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def read_csv(rel: str):
    with open(ROOT / rel, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- Fig. 1
def fig1() -> None:
    """Study framework schematic: three validity tests + shared inputs."""
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#F5F7FA", ec="#33454E"):
        b = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            linewidth=1.1, edgecolor=ec, facecolor=fc, mutation_aspect=1.0,
        )
        ax.add_patch(b)
        ax.text(x + w / 2, y + h - 0.42, title, ha="center", va="top",
                fontsize=9.5, fontweight="bold", color="#1a1a1a")
        ax.text(x + w / 2, y + h - 1.0, sub, ha="center", va="top",
                fontsize=8.3, color="#33454E", linespacing=1.35)
        return (x, y, w, h)

    # Inputs row (top)
    inp1 = box(0.2, 4.4, 3.0, 1.35, "VWBT breaker clips",
               "9,000 clips\n15 cameras, 6 sites\nSpilling / Plunging / Surging", fc="#EAF2F8")
    inp2 = box(3.5, 4.4, 3.0, 1.35, "Physical covariates",
               "ERA5 Hs, Tp\nNOAA CO-OPS water level\noffshore Iribarren number", fc="#EAF2F8")
    inp3 = box(6.8, 4.4, 3.0, 1.35, "Independent rip labels",
               "WebCOOS catalog\nRipVIS masks", fc="#EAF2F8")

    # Three test boxes (bottom)
    t1 = box(0.2, 0.5, 3.0, 2.2, "Domain validity",
             "Leave-one-camera-out\nCRNN skill vs chance and\nmajority baselines", fc="#FDF3E7")
    t2 = box(3.5, 0.5, 3.0, 2.2, "Construct validity",
             "Visual classes vs\nIribarren regimes\n(camera-inverted slopes)", fc="#FDF3E7")
    t3 = box(6.8, 0.5, 3.0, 2.2, "Scale validity",
             "Optical index vs tide\n(condition scale) and vs\nevent-scale rip labels", fc="#FDF3E7")

    def arrow(src, dst):
        x0 = src[0] + src[2] / 2
        x1 = dst[0] + dst[2] / 2
        a = FancyArrowPatch(
            (x0, src[1]), (x1, dst[1] + dst[3]),
            arrowstyle="-|>", mutation_scale=13, linewidth=1.2, color="#546E7A",
        )
        ax.add_patch(a)

    arrow(inp1, t1)
    arrow(inp2, t2)
    arrow(inp3, t3)
    save(fig, "fig1_study_framework.png")


# ---------------------------------------------------------------- Fig. 2
def fig2() -> None:
    rows = read_csv("outputs/innovation/i1_camera_panel.csv")
    cams = [r["group"] for r in rows]
    acc = np.array([float(r["loco_acc_pct"]) for r in rows])
    maj = np.array([float(r["majority_baseline"]) * 100 for r in rows])
    sky = np.array([float(r["sky_frac_mean"]) for r in rows])
    chance = 100.0 / 3.0
    order = np.argsort(-acc)
    cams = [cams[i] for i in order]
    acc, maj, sky = acc[order], maj[order], sky[order]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1.55, 1.0]})

    x = np.arange(len(cams))
    w = 0.38
    a1.bar(x - w / 2, acc, w, color=C_BLUE, label="LOCO accuracy")
    a1.bar(x + w / 2, maj, w, color=C_GREY, label="Majority baseline")
    a1.axhline(chance, color="k", ls="--", lw=0.9, label="Chance (33.3%)")
    a1.set_xticks(x)
    a1.set_xticklabels(cams, rotation=30, ha="right")
    a1.set_ylabel("Held-out accuracy (%)")
    a1.set_ylim(0, 105)
    a1.yaxis.grid(True, lw=0.4, alpha=0.5)
    a1.set_axisbelow(True)
    a1.legend(loc="upper right", fontsize=8)
    panel_label(a1, "(a)")

    a2.scatter(sky, acc, s=42, color=C_BLUE, zorder=3)
    # Stagger annotation offsets to avoid collisions in the crowded low-sky cluster.
    # huangcuo (55.0) and xishawan (54.7) nearly coincide; label huangcuo above,
    # xishawan below. tmmc is the high outlier; label it above-left.
    offsets = {
        "currituck": (6, 5), "jennette": (6, -11), "oakisland": (6, 4),
        "horace": (6, -11), "xishawan": (6, -12), "tmmc": (-10, 8), "huangcuo": (6, 6),
    }
    for xi, yi, ci in zip(sky, acc, cams):
        dx, dy = offsets.get(ci, (6, 4))
        a2.annotate(ci, (xi, yi), textcoords="offset points", xytext=(dx, dy), fontsize=7.3)
    a2.set_xlabel("Camera-mean sky fraction")
    a2.set_ylabel("LOCO accuracy (%)")
    a2.set_ylim(0, 108)
    a2.set_xlim(left=-0.005)
    a2.yaxis.grid(True, lw=0.4, alpha=0.5)
    a2.set_axisbelow(True)
    rho, p = -0.6786, 0.094
    a2.text(0.03, 0.06, f"Spearman $\\rho$ = {rho:.2f} (n = 7)", transform=a2.transAxes, fontsize=8)
    panel_label(a2, "(b)")

    fig.tight_layout(w_pad=2.2)
    save(fig, "fig_i1_domain_shift.png")


# ---------------------------------------------------------------- Fig. 3
def fig3() -> None:
    s = read_json("outputs/innovation/i2_tidal_summary.json")
    cl = read_json("outputs/innovation/i2_cluster_significance.json")
    terc = ["low", "mid", "high"]
    labels = ["Low", "Mid", "High"]
    bhi = np.array([s["bhi_mean_by_eta_tercile"][t] for t in terc])
    prev = np.array([s["currituck_same_date_prevalence_by_tercile"][t]["prev"] * 100 for t in terc])
    ci = cl["cluster_bootstrap_camera_day"]["boot_ci95"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.7))

    x = np.arange(3)
    a1.bar(x, bhi, 0.55, color=[C_BLUE, C_LIGHT, C_GREY], edgecolor="#33454E", linewidth=0.6)
    for xi, yi in zip(x, bhi):
        a1.text(xi, yi + 0.03, f"{yi:.3f}", ha="center", va="bottom", fontsize=8.5)
    a1.set_xticks(x)
    a1.set_xticklabels(labels)
    a1.set_xlabel("Water-level tercile")
    a1.set_ylabel("Mean BHI")
    a1.set_ylim(0, 1.62)
    a1.yaxis.grid(True, lw=0.4, alpha=0.5)
    a1.set_axisbelow(True)
    a1.text(0.97, 0.965,
            f"Low $-$ high = +0.240\n95% CI [{ci[0]:.3f}, {ci[1]:.3f}]",
            transform=a1.transAxes, va="top", ha="right", fontsize=8)
    panel_label(a1, "(a)")

    a2.plot(x, prev, "-o", color=C_ORANGE, ms=6, lw=1.6)
    for xi, yi in zip(x, prev):
        a2.text(xi, yi + 0.9, f"{yi:.1f}%", ha="center", va="bottom", fontsize=8.5)
    a2.set_xticks(x)
    a2.set_xticklabels(labels)
    a2.set_xlabel("Water-level tercile")
    a2.set_ylabel("Rip-positive clip fraction (%)")
    a2.set_ylim(0, 34)
    a2.yaxis.grid(True, lw=0.4, alpha=0.5)
    a2.set_axisbelow(True)
    a2.text(0.97, 0.965, "Currituck same-date catalog\n(n = 1,289)", transform=a2.transAxes,
            va="top", ha="right", fontsize=8)
    panel_label(a2, "(b)")

    fig.tight_layout(w_pad=2.4)
    save(fig, "fig_i2_tidal_modulation.png")


# ---------------------------------------------------------------- Fig. 4
def fig4() -> None:
    rows = read_csv("outputs/innovation/i4_threshold_sweep.csv")
    th = np.array([float(r["gap_col_thresh"]) for r in rows])
    iou = np.array([float(r["iou_mean"]) for r in rows])
    prec = np.array([float(r["prec_mean"]) for r in rows])
    rec = np.array([float(r["rec_mean"]) for r in rows])

    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    ax.plot(th, iou, "-s", color=C_GREEN, ms=5.5, lw=1.6, label="IoU")
    ax.plot(th, prec, "-o", color=C_BLUE, ms=5.5, lw=1.6, label="Precision at gap")
    ax.plot(th, rec, "-^", color=C_ORANGE, ms=5.5, lw=1.6, label="Recall at gap")
    ax.set_xlabel("Foam-gap column threshold")
    ax.set_ylabel("Mean overlap with RipVIS masks")
    ax.set_xticks(th)
    ax.set_ylim(0, 1.0)
    ax.yaxis.grid(True, lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.text(0.03, 0.95, "Has-rip videos, n = 89", transform=ax.transAxes, va="top", fontsize=8.5)
    fig.tight_layout()
    save(fig, "fig_i4_geometry_audit.png")


# ---------------------------------------------------------------- Fig. 5
def fig5() -> None:
    sweep = read_csv("outputs/innovation/i3_beta_sweep_global.csv")
    tb = np.array([float(r["tan_beta"]) for r in sweep])
    kap = np.array([float(r["kappa_battjes"]) for r in sweep])
    summary = read_json("outputs/innovation/i3_iribarren_summary.json")
    conf = np.array(summary["pooled_camera_specific"]["confusion"], dtype=float)
    kappa_pooled = summary["pooled_camera_specific"]["kappa"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    a1.plot(tb, kap, "-o", color=C_PURPLE, ms=4, lw=1.5)
    a1.set_xlabel(r"Foreshore slope $\tan\beta$")
    a1.set_ylabel(r"Three-class Cohen's $\kappa$")
    a1.set_xlim(0, 0.2)
    a1.set_ylim(bottom=-0.02)
    a1.yaxis.grid(True, lw=0.4, alpha=0.5)
    a1.set_axisbelow(True)
    a1.annotate("global best\n$\\tan\\beta$ = 0.07",
                xy=(0.07, 0.198), xytext=(0.105, 0.13),
                arrowprops=dict(arrowstyle="->", lw=0.8, color="#33454E"), fontsize=8)
    panel_label(a1, "(a)")

    classes = ["Spilling", "Plunging", "Surging"]
    im = a2.imshow(conf, cmap="Blues", aspect="auto", vmin=0)
    a2.set_xticks(range(3))
    a2.set_yticks(range(3))
    a2.set_xticklabels(classes, fontsize=8.3)
    a2.set_yticklabels(classes, fontsize=8.3)
    a2.set_xlabel("Iribarren regime")
    a2.set_ylabel("VWBT visual class")
    thresh = conf.max() / 2
    for i in range(3):
        for j in range(3):
            a2.text(j, i, f"{int(conf[i, j]):,}", ha="center", va="center",
                    fontsize=8.3, color="white" if conf[i, j] > thresh else "#1a1a1a")
    a2.text(0.02, -0.32, f"Pooled $\\kappa$ = {kappa_pooled:.3f}; no clip assigned Iribarren Surging",
            transform=a2.transAxes, fontsize=7.8)
    panel_label(a2, "(b)")

    fig.tight_layout(w_pad=2.4)
    save(fig, "fig_i3_iribarren.png")


# ---------------------------------------------------------------- Fig. 6
def fig6() -> None:
    d = read_json("outputs/innovation/physics_loco_compare_metrics.json")
    res = d["results"]
    cams = [r["held_out_camera"] for r in res]
    video = np.array([r["video_only_acc"] * 100 for r in res])
    fusion = np.array([r["fusion_acc"] * 100 for r in res])
    maj = np.array([r["majority_acc"] * 100 for r in res])
    chance = 100.0 / 3.0
    mv = d["mean_video_only_acc"] * 100
    mf = d["mean_fusion_acc"] * 100

    fig, ax = plt.subplots(figsize=(6.1, 3.1))
    x = np.arange(len(cams))
    w = 0.27
    ax.bar(x - w, video, w, color=C_PURPLE, label="Video-only (5 epochs)")
    ax.bar(x, fusion, w, color=C_BLUE, label="Video-physics fusion (5 epochs)")
    ax.bar(x + w, maj, w, color=C_GREY, label="Held-out majority baseline")
    ax.axhline(chance, color="k", ls="--", lw=0.9, label="Chance (33.3%)")
    ax.set_xticks(x)
    ax.set_xticklabels(cams, rotation=25, ha="right")
    ax.set_ylabel("Held-out accuracy (%)")
    ax.set_ylim(0, 105)
    ax.yaxis.grid(True, lw=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", ncols=2, fontsize=8)
    ax.text(0.005, 0.955, f"Mean video {mv:.1f}% vs fusion {mf:.1f}% (+{mf - mv:.1f} pp)",
            transform=ax.transAxes, va="top", fontsize=8.3)
    fig.tight_layout()
    save(fig, "fig_i5_physics_fusion.png")


def main() -> None:
    use_style()
    print("Regenerating six manuscript figures (A4 width, SciencePlots, Times New Roman)...")
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6):
        fn()
    print("Done.")


if __name__ == "__main__":
    main()
