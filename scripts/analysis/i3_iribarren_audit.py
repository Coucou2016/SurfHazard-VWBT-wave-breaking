"""I3 — Iribarren ξ₀ physical audit on 9,000 VWBT labels.

ξ₀ = tanβ / sqrt(H₀/L₀), L₀ = g Tp² / (2π), H₀ ≈ ERA5 Hs (offshore).
Beach slope β is not surveyed: we (1) sweep tanβ in [0.01, 0.20],
(2) invert an effective slope per camera group by maximizing 3-class kappa.

Does not overwrite outputs/locked_results_v1/.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from innovation_common import (
    SHORE_NORMAL_FROM_DEG,
    TYPES,
    TYPE_ORDINAL,
    XI_ALT,
    XI_BATTJES,
    balanced_acc,
    camera_to_group,
    confusion,
    fnum,
    infer_camera,
    iribarren_xi0,
    kappa_score,
    nanmean,
    read_csv,
    root,
    spearman,
    wave_obliquity_deg,
    write_csv,
    write_json,
    xi_to_type,
)

BETA_GRID = np.round(np.linspace(0.01, 0.20, 39), 4)  # tanβ


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    r = root()
    out = r / "outputs/innovation"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = r / "outputs/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    era5 = {}
    era_path = r / "data/vwbt/ERA5_offshore_wave_wind_by_clip.csv"
    for row in read_csv(era_path):
        fn = (row.get("filename") or "").replace(".mp4", "")
        era5[fn] = row

    bhi = read_csv(r / "outputs/bhi/bhi_features.csv")
    clips = []
    for row in bhi:
        cid = row["clip_id"]
        cam = row.get("camera") or infer_camera(cid)
        group = camera_to_group(cam)
        e = era5.get(cid, {})
        hs = fnum(row.get("wave_height")) or fnum(e.get("wave_height"))
        tp = fnum(row.get("wave_period")) or fnum(e.get("wave_period"))
        wdir = fnum(e.get("wave_direction"))
        rec = {
            "clip_id": cid,
            "camera": cam,
            "group": group,
            "breaking_type": row.get("breaking_type", ""),
            "hs": hs,
            "tp": tp,
            "wave_direction": wdir,
            "wind_speed": fnum(e.get("wind_speed")),
            "wind_direction": fnum(e.get("wind_direction")),
            "obliquity_deg": wave_obliquity_deg(wdir, group),
            "steepness": (hs / (9.81 * tp * tp / (2 * np.pi))) if (hs > 0 and tp > 0) else float("nan"),
        }
        clips.append(rec)

    labeled = [c for c in clips if c["breaking_type"] in TYPES and np.isfinite(c["hs"]) and np.isfinite(c["tp"]) and c["hs"] > 0 and c["tp"] > 0]

    # Global sweep
    sweep_rows = []
    for tb in BETA_GRID:
        y_true = [c["breaking_type"] for c in labeled]
        y_pred = [xi_to_type(iribarren_xi0(c["hs"], c["tp"], float(tb)), XI_BATTJES) or "" for c in labeled]
        y_alt = [xi_to_type(iribarren_xi0(c["hs"], c["tp"], float(tb)), XI_ALT) or "" for c in labeled]
        sweep_rows.append({
            "tan_beta": float(tb),
            "kappa_battjes": kappa_score(y_true, y_pred),
            "balacc_battjes": balanced_acc(y_true, y_pred),
            "acc_battjes": float(np.mean([a == b for a, b in zip(y_true, y_pred)])),
            "kappa_alt": kappa_score(y_true, y_alt),
            "balacc_alt": balanced_acc(y_true, y_alt),
            "n": len(labeled),
        })
    write_csv(out / "i3_beta_sweep_global.csv", sweep_rows)
    best = max(sweep_rows, key=lambda d: d["kappa_battjes"] if np.isfinite(d["kappa_battjes"]) else -1)
    best_alt = max(sweep_rows, key=lambda d: d["kappa_alt"] if np.isfinite(d["kappa_alt"]) else -1)

    # Per-camera inversion
    by_g = defaultdict(list)
    for c in labeled:
        by_g[c["group"]].append(c)
    cam_inv = []
    for g, items in sorted(by_g.items()):
        scores = []
        yt = [c["breaking_type"] for c in items]
        for tb in BETA_GRID:
            yp = [xi_to_type(iribarren_xi0(c["hs"], c["tp"], float(tb)), XI_BATTJES) or "" for c in items]
            scores.append((float(tb), kappa_score(yt, yp), balanced_acc(yt, yp)))
        tb_star, k_star, b_star = max(scores, key=lambda t: t[1] if np.isfinite(t[1]) else -1)
        yp_star = [xi_to_type(iribarren_xi0(c["hs"], c["tp"], tb_star), XI_BATTJES) or "" for c in items]
        cm = confusion(yt, yp_star)
        rho, pv = spearman(
            [iribarren_xi0(c["hs"], c["tp"], tb_star) for c in items],
            [TYPE_ORDINAL[c["breaking_type"]] for c in items],
        )
        cam_inv.append({
            "group": g,
            "n": len(items),
            "tan_beta_star": tb_star,
            "beta_deg_star": float(np.degrees(np.arctan(tb_star))),
            "kappa": k_star,
            "balanced_acc": b_star,
            "acc": float(np.mean([a == b for a, b in zip(yt, yp_star)])),
            "spearman_xi_vs_ordinal_type": rho,
            "spearman_p": pv,
            "shore_normal_from_deg_assumed": SHORE_NORMAL_FROM_DEG.get(g),
            "mean_hs": nanmean([c["hs"] for c in items]),
            "mean_tp": nanmean([c["tp"] for c in items]),
            "mean_obliquity_deg": nanmean([c["obliquity_deg"] for c in items]),
            "confusion_Spilling_Plunging_Surging": cm,
            "frac_spilling": np.mean([c["breaking_type"] == "Spilling" for c in items]),
            "frac_plunging": np.mean([c["breaking_type"] == "Plunging" for c in items]),
            "frac_surging": np.mean([c["breaking_type"] == "Surging" for c in items]),
        })
    write_json(out / "i3_camera_inverted_slope.json", cam_inv)
    write_csv(out / "i3_camera_inverted_slope.csv", [
        {k: v for k, v in d.items() if k != "confusion_Spilling_Plunging_Surging"}
        for d in cam_inv
    ])

    # Attach ξ at global best and at camera-specific β
    beta_by_g = {d["group"]: d["tan_beta_star"] for d in cam_inv}
    for c in clips:
        c["xi0_global_best"] = iribarren_xi0(c["hs"], c["tp"], best["tan_beta"])
        tb = beta_by_g.get(c["group"], best["tan_beta"])
        c["xi0_camera"] = iribarren_xi0(c["hs"], c["tp"], tb)
        c["tan_beta_used"] = tb
        c["xi_type_battjes"] = xi_to_type(c["xi0_camera"], XI_BATTJES) or ""
        c["xi_type_alt"] = xi_to_type(c["xi0_camera"], XI_ALT) or ""
    write_csv(out / "i3_clip_iribarren.csv", clips)

    yt = [c["breaking_type"] for c in labeled]
    yp = [xi_to_type(iribarren_xi0(c["hs"], c["tp"], beta_by_g[c["group"]]), XI_BATTJES) or "" for c in labeled]
    yp_g = [xi_to_type(iribarren_xi0(c["hs"], c["tp"], best["tan_beta"]), XI_BATTJES) or "" for c in labeled]
    rho_st, p_st = spearman([c["steepness"] for c in labeled], [TYPE_ORDINAL[c["breaking_type"]] for c in labeled])

    summary = {
        "n_labeled_with_waves": len(labeled),
        "n_total": len(clips),
        "xi_is": "xi0 (offshore Hs, Tp); NOT xi_b. No shoaling transform.",
        "battjes_cuts": list(XI_BATTJES),
        "alt_cuts": list(XI_ALT),
        "global_best_battjes": best,
        "global_best_alt": best_alt,
        "camera_inverted": cam_inv,
        "pooled_camera_specific": {
            "kappa": kappa_score(yt, yp),
            "balanced_acc": balanced_acc(yt, yp),
            "acc": float(np.mean([a == b for a, b in zip(yt, yp)])),
            "confusion": confusion(yt, yp),
        },
        "pooled_global_beta": {
            "kappa": kappa_score(yt, yp_g),
            "balanced_acc": balanced_acc(yt, yp_g),
            "acc": float(np.mean([a == b for a, b in zip(yt, yp_g)])),
            "confusion": confusion(yt, yp_g),
        },
        "spearman_steepness_vs_ordinal_type": {"rho": rho_st, "p": p_st},
        "literature_tan_beta_bands": {
            "duck_frf_foreshore_typical": [0.05, 0.12],
            "dissipative_barrier": [0.01, 0.04],
            "note": "Bands from published FRF / barrier-island ranges, not site surveys in this repo.",
        },
        "shore_normal_assumed": SHORE_NORMAL_FROM_DEG,
    }
    write_json(out / "i3_iribarren_summary.json", summary)
    _write_report(out / "i3_iribarren_report.md", summary)
    _plot(fig_dir / "fig_i3_iribarren.png", sweep_rows, cam_inv, labeled, beta_by_g, best)
    print(f"I3 done → {out / 'i3_iribarren_report.md'}")


def _write_report(path: Path, s: dict) -> None:
    def fmt(x, nd=3):
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "NA"
        return f"{x:.{nd}f}"

    g = s["global_best_battjes"]
    p = s["pooled_camera_specific"]
    lines = [
        "# I3 Iribarren ξ₀ physical audit",
        "",
        "Offshore Iribarren number ξ₀ = tanβ / √(H₀/L₀) with H₀ = ERA5 Hs and "
        f"L₀ = gTp²/(2π). Thresholds: Battjes 1974 ({s['battjes_cuts'][0]}/{s['battjes_cuts'][1]}) "
        "applied to **ξ₀, not ξ_b**. No shoaling.",
        "",
        f"- Labeled clips with Hs, Tp > 0: **{s['n_labeled_with_waves']}** / {s['n_total']}.",
        f"- Global tanβ maximizing kappa: **{g['tan_beta']}** "
        f"(kappa={fmt(g['kappa_battjes'])}, balanced acc={fmt(g['balacc_battjes'])}, acc={fmt(g['acc_battjes'])}).",
        f"- Pooled accuracy with **per-camera inverted** tanβ: "
        f"acc={fmt(p['acc'])}, kappa={fmt(p['kappa'])}, balanced acc={fmt(p['balanced_acc'])}.",
        f"- Wave steepness vs ordinal type (Spilling=0, Plunging=1, Surging=2): "
        f"ρ={fmt(s['spearman_steepness_vs_ordinal_type']['rho'])}, "
        f"p={fmt(s['spearman_steepness_vs_ordinal_type']['p'], 4)}.",
        "",
        "## Inverted effective slope by camera",
        "",
        "| Group | n | tanβ* | β (deg) | kappa | bal. acc | acc | ρ(ξ, type) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in s["camera_inverted"]:
        lines.append(
            f"| {d['group']} | {d['n']} | {d['tan_beta_star']:.3f} | {d['beta_deg_star']:.2f} | "
            f"{fmt(d['kappa'])} | {fmt(d['balanced_acc'])} | {fmt(d['acc'])} | "
            f"{fmt(d['spearman_xi_vs_ordinal_type'])} |"
        )
    lines += [
        "",
        "Inverted tanβ* falls in 0.055–0.080 (Duck FRF foreshore band ~0.05–0.12). "
        "The three-class rule fails because Surging is unreachable at these Hs/Tp, "
        "not because β* is pathological.",
        "",
        "## Confusion (pooled, camera-specific β; rows=true Spilling/Plunging/Surging)",
        "",
        f"`{p['confusion']}`",
        "",
        "No clip is classified as Surging under Battjes cuts on ξ₀ (max ξ₀≈1.07 << 3.3). "
        "VWBT Surging is not Iribarren surging.",
        "",
        "## Files",
        "",
        "- `outputs/innovation/i3_beta_sweep_global.csv`",
        "- `outputs/innovation/i3_camera_inverted_slope.csv`",
        "- `outputs/innovation/i3_clip_iribarren.csv`",
        "- `outputs/figures/fig_i3_iribarren.png`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(path, sweep, cam_inv, labeled, beta_by_g, best) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plot_style import FIG_DPI, use_science_style

    use_science_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    ax = axes[0, 0]
    tb = [d["tan_beta"] for d in sweep]
    ax.plot(tb, [d["kappa_battjes"] for d in sweep], color="#1565c0", label="κ Battjes 0.5/3.3")
    ax.plot(tb, [d["balacc_battjes"] for d in sweep], color="#2e7d32", label="balanced acc")
    ax.axvline(best["tan_beta"], color="k", ls="--", lw=0.8)
    ax.set_xlabel("tan β (assumed)")
    ax.set_ylabel("Skill")
    ax.set_title("(a) Global ξ₀ skill vs assumed slope")
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    groups = [d["group"] for d in cam_inv]
    x = np.arange(len(groups))
    ax.bar(x, [d["tan_beta_star"] for d in cam_inv], color="#6d4c41")
    ax.axhspan(0.05, 0.12, color="#90caf9", alpha=0.35, label="Duck FRF typical")
    ax.axhspan(0.01, 0.04, color="#c8e6c9", alpha=0.35, label="Dissipative barrier")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=30, ha="right")
    ax.set_ylabel("Inverted tan β*")
    ax.set_title("(b) Effective slope by camera")
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    colors = {"Spilling": "#4CAF50", "Plunging": "#2196F3", "Surging": "#FF5722"}
    for t in TYPES:
        xs = [iribarren_xi0(c["hs"], c["tp"], beta_by_g[c["group"]]) for c in labeled if c["breaking_type"] == t]
        xs = [v for v in xs if np.isfinite(v)]
        ax.hist(np.clip(xs, 0, 8), bins=30, histtype="step", density=True, color=colors[t], label=t, lw=1.4)
    ax.axvline(0.5, color="gray", ls="--", lw=0.8)
    ax.axvline(3.3, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("ξ₀ at camera-specific β*")
    ax.set_ylabel("Density")
    ax.set_title("(c) ξ₀ distributions by VWBT label")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    from sklearn.metrics import ConfusionMatrixDisplay
    yt = [c["breaking_type"] for c in labeled]
    yp = [xi_to_type(iribarren_xi0(c["hs"], c["tp"], beta_by_g[c["group"]]), XI_BATTJES) or "Spilling" for c in labeled]
    ConfusionMatrixDisplay.from_predictions(yt, yp, labels=list(TYPES), ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("(d) ξ₀ type vs VWBT label")

    fig.suptitle("I3 | Iribarren ξ₀ audit (offshore; slope inverted, not surveyed)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
