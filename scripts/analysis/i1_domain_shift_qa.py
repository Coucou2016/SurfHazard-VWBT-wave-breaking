"""I1 — Cross-camera domain-shift audit: LOCO accuracy vs QA and geometry proxies.

Does not overwrite outputs/locked_results_v1/. n_cameras=7, so camera-level
regressions are mechanistic, not confirmatory.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from innovation_common import (
    TYPES,
    auroc_safe,
    camera_to_group,
    fnum,
    infer_camera,
    nanmean,
    nanstd,
    read_csv,
    root,
    spearman,
    write_csv,
    write_json,
)

QA_KEYS = [
    "brightness_mean",
    "contrast",
    "blur_laplacian",
    "entropy",
    "glare_frac",
    "dark_frac",
    "foam_frac",
    "sky_frac",
    "saturation_mean",
    "v_mean",
]


def load_loco(path: Path) -> dict[str, dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for r in rows:
        g = r["held_out_camera"]
        out[g] = {
            "accuracy": float(r["valid_acc"]),
            "n_valid": int(r["n_valid"]),
            "n_train": int(r["n_train"]),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()
    r = root()
    out = args.out_dir or (r / "outputs/innovation")
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = r / "outputs/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    loco = load_loco(r / "outputs/leave_one_site_out/losoo_metrics.json")
    bhi = read_csv(r / "outputs/bhi/bhi_features.csv")
    qa = {row["clip_id"]: row for row in read_csv(r / "outputs/audit/qa_metrics_9000.csv")}
    meta = {row["clip_id"]: row for row in read_csv(r / "data/vwbt/vwbt_master_metadata.csv")}

    clip_rows = []
    by_group: dict[str, list] = defaultdict(list)
    for row in bhi:
        cid = row["clip_id"]
        cam = row.get("camera") or infer_camera(cid)
        group = camera_to_group(cam)
        q = qa.get(cid, {})
        m = meta.get(cid, {})
        rec = {
            "clip_id": cid,
            "camera": cam,
            "group": group,
            "breaking_type": row.get("breaking_type") or m.get("breaking_type") or "",
            "bhi": fnum(row.get("bhi")),
            "cv_y": fnum(row.get("cv_y")),
            "g_gap": fnum(row.get("g_gap")),
            "o_offshore": fnum(row.get("o_offshore")),
            "wave_height": fnum(row.get("wave_height")),
            "wave_period": fnum(row.get("wave_period")),
            "quality_flag": q.get("quality_flag", ""),
            "usable": fnum(q.get("usable"), 0),
        }
        for k in QA_KEYS:
            rec[k] = fnum(q.get(k))
        clip_rows.append(rec)
        by_group[group].append(rec)

    cam_rows = []
    for g, items in sorted(by_group.items()):
        n = len(items)
        types = Counter(x["breaking_type"] for x in items if x["breaking_type"] in TYPES)
        n_ok = sum(1 for x in items if str(x.get("quality_flag", "")).upper() == "OK")
        maj_type, maj_n = types.most_common(1)[0] if types else ("", 0)
        maj_acc = maj_n / n if n else float("nan")
        chance3 = 1.0 / 3.0
        acc = loco.get(g, {}).get("accuracy", float("nan"))
        rec = {
            "group": g,
            "n_clips": n,
            "loco_acc": acc,
            "loco_acc_pct": acc * 100 if np.isfinite(acc) else float("nan"),
            "majority_type": maj_type,
            "majority_baseline": maj_acc,
            "acc_minus_majority": (acc - maj_acc) if np.isfinite(acc) else float("nan"),
            "acc_minus_chance": (acc - chance3) if np.isfinite(acc) else float("nan"),
            "pct_ok": 100.0 * n_ok / n if n else float("nan"),
            "n_plunging": types.get("Plunging", 0),
            "n_spilling": types.get("Spilling", 0),
            "n_surging": types.get("Surging", 0),
            "frac_plunging": types.get("Plunging", 0) / n,
            "frac_spilling": types.get("Spilling", 0) / n,
            "frac_surging": types.get("Surging", 0) / n,
            "bhi_mean": nanmean([x["bhi"] for x in items]),
            "hs_mean": nanmean([x["wave_height"] for x in items]),
            "tp_mean": nanmean([x["wave_period"] for x in items]),
        }
        for k in QA_KEYS:
            rec[f"{k}_mean"] = nanmean([x[k] for x in items])
            rec[f"{k}_std"] = nanstd([x[k] for x in items])
        if g in loco:
            rec["n_valid"] = loco[g]["n_valid"]
            rec["n_train"] = loco[g]["n_train"]
        cam_rows.append(rec)

    write_csv(out / "i1_camera_panel.csv", cam_rows)

    # Camera-level Spearman: QA/geometry vs LOCO accuracy (n=7)
    spearmans = []
    groups_with_acc = [c for c in cam_rows if np.isfinite(c.get("loco_acc", float("nan")))]
    accs = [c["loco_acc"] for c in groups_with_acc]
    covariates = (
        [f"{k}_mean" for k in QA_KEYS]
        + ["pct_ok", "majority_baseline", "frac_plunging", "frac_spilling", "frac_surging",
           "bhi_mean", "hs_mean", "tp_mean", "n_clips"]
    )
    for cov in covariates:
        rho, pv = spearman([c[cov] for c in groups_with_acc], accs)
        spearmans.append({
            "covariate": cov,
            "spearman_rho": rho,
            "p_value": pv,
            "n": len(groups_with_acc),
            "note": "n=7 camera groups; p-values are descriptive only",
        })
    write_csv(out / "i1_spearman_loco_vs_covariates.csv", spearmans)

    # OLS: accuracy ~ sky + foam + blur + pct_ok (geometry vs quality)
    ols = _fit_ols(groups_with_acc)
    write_json(out / "i1_ols_loco.json", ols)

    # Clip-level: can QA separate Horace from other US cameras? (diagnostic, not LOCO)
    y_horace = [1 if x["group"] == "horace" else 0 for x in clip_rows]
    horace_auroc = {}
    for k in QA_KEYS:
        horace_auroc[k] = auroc_safe(y_horace, [x[k] for x in clip_rows])

    locked_qa = json.loads((r / "outputs/locked_results_v1/qa_results_locked.json").read_text(encoding="utf-8"))
    horace = next(c for c in cam_rows if c["group"] == "horace")
    tmmc = next(c for c in cam_rows if c["group"] == "tmmc")

    summary = {
        "n_clips": len(clip_rows),
        "n_camera_groups": len(cam_rows),
        "loco_mean": nanmean([c["loco_acc"] for c in groups_with_acc]),
        "locked_mean_pct": 54.21,
        "horace": {
            "loco_acc_pct": round(horace["loco_acc"] * 100, 2),
            "majority_type": horace["majority_type"],
            "majority_baseline_pct": round(horace["majority_baseline"] * 100, 2),
            "acc_minus_majority_pp": round(horace["acc_minus_majority"] * 100, 2),
            "pct_ok": round(horace["pct_ok"], 1),
            "locked_pct_ok": locked_qa.get("horace_ok_pct"),
            "sky_frac_mean": horace["sky_frac_mean"],
            "foam_frac_mean": horace["foam_frac_mean"],
            "blur_mean": horace["blur_laplacian_mean"],
        },
        "tmmc": {
            "loco_acc_pct": round(tmmc["loco_acc"] * 100, 2),
            "majority_baseline_pct": round(tmmc["majority_baseline"] * 100, 2),
            "pct_ok": round(tmmc["pct_ok"], 1),
            "sky_frac_mean": tmmc["sky_frac_mean"],
            "foam_frac_mean": tmmc["foam_frac_mean"],
        },
        "ols": ols,
        "top_spearman": sorted(spearmans, key=lambda d: abs(d["spearman_rho"]) if np.isfinite(d["spearman_rho"]) else -1, reverse=True)[:8],
        "horace_vs_rest_qa_auroc": horace_auroc,
        "interpretation_keys": _interpret(cam_rows, spearmans, horace, locked_qa),
    }
    write_json(out / "i1_domain_shift_summary.json", summary)
    _write_report(out / "i1_domain_shift_report.md", cam_rows, spearmans, summary)
    _plot(fig_dir / "fig_i1_domain_shift.png", cam_rows, clip_rows)
    print(f"I1 done → {out / 'i1_domain_shift_report.md'}")


def _fit_ols(cam_rows: list[dict]) -> dict:
    from sklearn.linear_model import LinearRegression
    from sklearn.preprocessing import StandardScaler
    feats = ["sky_frac_mean", "foam_frac_mean", "blur_laplacian_mean", "pct_ok"]
    X = np.array([[c[f] for f in feats] for c in cam_rows], dtype=float)
    y = np.array([c["loco_acc"] for c in cam_rows], dtype=float)
    m = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y, names = X[m], y[m], [c["group"] for c, keep in zip(cam_rows, m) if keep]
    if X.shape[0] < 5:
        return {"ok": False}
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = LinearRegression().fit(Xs, y)
    pred = model.predict(Xs)
    resid = y - pred
    r2 = float(model.score(Xs, y))
    return {
        "ok": True,
        "features": feats,
        "coef_standardized": {f: float(c) for f, c in zip(feats, model.coef_)},
        "intercept": float(model.intercept_),
        "r2": r2,
        "n": int(X.shape[0]),
        "note": "n=7; standardized coefficients. Geometry (sky/foam) vs quality (blur, pct_ok).",
        "residuals": {g: float(r) for g, r in zip(names, resid)},
        "predicted": {g: float(p) for g, p in zip(names, pred)},
        "observed": {g: float(o) for g, o in zip(names, y)},
    }


def _interpret(cam_rows, spearmans, horace, locked_qa) -> list[str]:
    keys = []
    if horace["pct_ok"] >= 95 and horace["loco_acc"] < 0.40:
        keys.append(
            "Horace LOCO is near/below chance while QA pass rate is high: "
            "failure is not explained by blur/glare/dark frames."
        )
    if horace["acc_minus_majority"] < -0.05:
        keys.append(
            f"Horace accuracy is {horace['acc_minus_majority']*100:.1f} pp below the "
            "held-out majority-class baseline, so class imbalance on the test camera "
            "does not rescue the 28% figure."
        )
    sky_s = next((s for s in spearmans if s["covariate"] == "sky_frac_mean"), None)
    ok_s = next((s for s in spearmans if s["covariate"] == "pct_ok"), None)
    if sky_s and abs(sky_s["spearman_rho"]) > abs(ok_s["spearman_rho"] if ok_s else 0):
        keys.append(
            "Camera-mean sky_frac (horizon/geometry proxy) tracks LOCO accuracy more "
            "closely than pct_ok (imaging quality)."
        )
    keys.append(
        f"Locked QA: overall {locked_qa.get('pct_ok')}% OK, Horace {locked_qa.get('horace_ok_pct')}% OK."
    )
    return keys


def _write_report(path: Path, cam_rows: list[dict], spearmans: list[dict], summary: dict) -> None:
    lines = [
        "# I1 Cross-camera domain-shift audit",
        "",
        "Leave-one-camera-out CRNN accuracy vs per-camera QA and geometry proxies.",
        "Does **not** overwrite `outputs/locked_results_v1/` (mean **54.21%**, Horace **28.04%**).",
        "",
        f"- Clips: **{summary['n_clips']}**. Camera groups: **{summary['n_camera_groups']}**.",
        "- Camera-level Spearman uses n=7; p-values are descriptive.",
        "",
        "## Camera panel",
        "",
        "| Group | n | LOCO % | Majority type | Majority baseline % | Δ vs majority (pp) | % OK | sky_frac | foam_frac |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for c in cam_rows:
        lines.append(
            f"| {c['group']} | {c['n_clips']} | {c['loco_acc']*100:.2f} | {c['majority_type']} | "
            f"{c['majority_baseline']*100:.1f} | {c['acc_minus_majority']*100:.1f} | "
            f"{c['pct_ok']:.1f} | {c['sky_frac_mean']:.4f} | {c['foam_frac_mean']:.4f} |"
        )
    lines += ["", "## Horace vs imaging quality", ""]
    h = summary["horace"]
    lines.append(
        f"Horace LOCO **{h['loco_acc_pct']}%** with QA pass **{h['pct_ok']}%** "
        f"(locked {h['locked_pct_ok']}%). Majority class on Horace is "
        f"**{h['majority_type']}** ({h['majority_baseline_pct']}%); "
        f"accuracy − majority = **{h['acc_minus_majority_pp']} pp**."
    )
    lines += ["", "## Standardized OLS (n=7)", ""]
    ols = summary.get("ols") or {}
    if ols.get("ok"):
        lines.append(f"R² = {ols['r2']:.3f}. Coefficients (z-scored):")
        for f, v in ols["coef_standardized"].items():
            lines.append(f"- `{f}`: {v:+.3f}")
        lines.append("Residuals (observed − predicted LOCO fraction):")
        for g, v in ols["residuals"].items():
            lines.append(f"- {g}: {v:+.3f}")
    lines += ["", "## Spearman |ρ| vs LOCO (top)", ""]
    for s in summary["top_spearman"]:
        lines.append(f"- `{s['covariate']}`: ρ={s['spearman_rho']:.3f}, p={s['p_value']:.3f}")
    lines += ["", "## Interpretation", ""]
    for k in summary["interpretation_keys"]:
        lines.append(f"- {k}")
    lines += [
        "",
        "## Files",
        "",
        "- `outputs/innovation/i1_camera_panel.csv`",
        "- `outputs/innovation/i1_spearman_loco_vs_covariates.csv`",
        "- `outputs/innovation/i1_ols_loco.json`",
        "- `outputs/figures/fig_i1_domain_shift.png`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(path: Path, cam_rows: list[dict], clip_rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plot_style import FIG_DPI, use_science_style

    use_science_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    groups = [c["group"] for c in cam_rows]
    x = np.arange(len(groups))
    acc = np.array([c["loco_acc"] * 100 for c in cam_rows])
    maj = np.array([c["majority_baseline"] * 100 for c in cam_rows])
    ax = axes[0, 0]
    ax.bar(x - 0.18, acc, 0.36, color="#1565c0", label="LOCO accuracy")
    ax.bar(x + 0.18, maj, 0.36, color="#90a4ae", label="Held-out majority-class baseline")
    ax.axhline(100 / 3, color="k", ls="--", lw=0.8, label="3-class chance (33%)")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=30, ha="right")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) LOCO vs majority baseline by camera")
    ax.legend(fontsize=7)
    ax.set_ylim(0, 100)

    ax = axes[0, 1]
    sky = [c["sky_frac_mean"] for c in cam_rows]
    foam = [c["foam_frac_mean"] for c in cam_rows]
    ax.scatter(sky, acc, s=55, c="#1565c0", label="sky_frac", zorder=3)
    ax2 = ax.twiny()
    ax2.scatter(foam, acc, s=55, marker="s", c="#ef6c00", label="foam_frac", zorder=3)
    for c in cam_rows:
        ax.annotate(c["group"], (c["sky_frac_mean"], c["loco_acc"] * 100), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Mean sky_frac (horizon proxy)")
    ax2.set_xlabel("Mean foam_frac")
    ax.set_ylabel("LOCO accuracy (%)")
    ax.set_title("(b) Geometry proxies vs LOCO")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7)

    ax = axes[1, 0]
    bottom = np.zeros(len(cam_rows))
    colors = {"Spilling": "#4CAF50", "Plunging": "#2196F3", "Surging": "#FF5722"}
    for t in ("Spilling", "Plunging", "Surging"):
        h = np.array([c[f"frac_{t.lower()}"] * 100 for c in cam_rows])
        ax.bar(x, h, bottom=bottom, color=colors[t], label=t)
        bottom = bottom + h
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=30, ha="right")
    ax.set_ylabel("Clip share (%)")
    ax.set_title("(c) Breaking-type mix (held-out composition)")
    ax.legend(fontsize=7)

    ax = axes[1, 1]
    labels = ["pct_ok", "sky_frac_mean", "foam_frac_mean", "blur_laplacian_mean", "glare_frac_mean"]
    # z-score across cameras for heatmap readability
    mat = []
    for lab in labels:
        v = np.array([c[lab] for c in cam_rows], dtype=float)
        sd = np.nanstd(v)
        z = (v - np.nanmean(v)) / sd if sd > 1e-12 else v * 0
        mat.append(z)
    im = ax.imshow(np.array(mat), aspect="auto", cmap="coolwarm", vmin=-2, vmax=2)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, rotation=30, ha="right")
    ax.set_title("(d) Camera z-scores of QA / geometry")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="z across cameras")

    fig.suptitle("I1 | Cross-camera domain shift: quality vs geometry", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
