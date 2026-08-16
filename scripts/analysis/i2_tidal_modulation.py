"""I2 — Tidal modulation and scale mismatch.

Align VWBT clips (UTC in clip_id) to NOAA CO-OPS hourly predictions (GMT).
Compare (a) BHI vs tidal stage on US cameras with (b) independent Currituck
rip labels vs tidal stage. Clip-level AUROC is reported within tide bins.

China cameras have no CO-OPS station and are excluded from tidal analyses.
Does not overwrite outputs/locked_results_v1/.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from innovation_common import (
    CAMERA_TO_STATION,
    GROUP_TO_STATION,
    US_GROUPS,
    auroc_safe,
    auprc_safe,
    camera_to_group,
    fnum,
    infer_camera,
    interp_eta,
    load_tide_series,
    mannwhitney,
    nanmean,
    parse_clip_dt,
    parse_rip_ts,
    permutation_mean_diff,
    phase_bin,
    read_csv,
    root,
    spearman,
    tercile_labels,
    tidal_phase,
    write_csv,
    write_json,
)


def _daylight_nc(dt: datetime) -> bool:
    """Rough UTC daylight window for NC (UTC−5/−4). Conservative 12–23 UTC."""
    return 12 <= dt.hour <= 23


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-perm", type=int, default=2000)
    args = p.parse_args()
    r = root()
    out = r / "outputs/innovation"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = r / "outputs/figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    tides = load_tide_series(r)
    bhi = read_csv(r / "outputs/bhi/bhi_features.csv")
    rip_times = []
    rip_csv = r / "data/webcoos/currituck_rip_detection_full.csv"
    for row in read_csv(rip_csv):
        dt = parse_rip_ts(row.get("timestamp_utc") or "")
        if dt:
            rip_times.append(dt)

    clip_rows = []
    skipped_china = 0
    skipped_notide = 0
    for row in bhi:
        cid = row["clip_id"]
        dt = parse_clip_dt(cid)
        cam = row.get("camera") or infer_camera(cid)
        group = camera_to_group(cam)
        rec = {
            "clip_id": cid,
            "camera": cam,
            "group": group,
            "breaking_type": row.get("breaking_type", ""),
            "dt": dt.isoformat() if dt else "",
            "hour_utc": dt.hour if dt else "",
            "bhi": fnum(row.get("bhi")),
            "cv_y": fnum(row.get("cv_y")),
            "g_gap": fnum(row.get("g_gap")),
            "o_offshore": fnum(row.get("o_offshore")),
            "hs": fnum(row.get("wave_height")),
            "tp": fnum(row.get("wave_period")),
            "us_tide": 0,
        }
        if group not in US_GROUPS:
            skipped_china += 1
            clip_rows.append(rec)
            continue
        if dt is None:
            skipped_notide += 1
            clip_rows.append(rec)
            continue
        st_key = CAMERA_TO_STATION.get(cam) or GROUP_TO_STATION.get(group)
        series = tides.get(st_key)
        if not series:
            skipped_notide += 1
            clip_rows.append(rec)
            continue
        ph = tidal_phase(series, dt)
        rec.update({
            "us_tide": 1 if np.isfinite(ph["eta"]) else 0,
            "station": st_key,
            "eta_m": ph["eta"],
            "tide_phase": ph["phase"],
            "hours_from_high": ph.get("hours_from_high", float("nan")),
            "phase_bin": phase_bin(ph["phase"]),
        })
        clip_rows.append(rec)

    us = [c for c in clip_rows if c.get("us_tide") == 1]
    eta_arr = np.array([c["eta_m"] for c in us], dtype=float)
    # Station-specific terciles so Duck and Point Reyes are not pooled in metres
    by_st: dict[str, list] = defaultdict(list)
    for c in us:
        by_st[c["station"]].append(c)
    for st, items in by_st.items():
        labs, cuts = tercile_labels(np.array([x["eta_m"] for x in items], dtype=float))
        for x, lab in zip(items, labs):
            x["eta_tercile"] = lab
            x["eta_q1"] = cuts[0]
            x["eta_q2"] = cuts[1]
    for c in clip_rows:
        c.setdefault("eta_tercile", "na")

    write_csv(out / "i2_clips_with_tide.csv", clip_rows)

    # Currituck same-date / ±30 min labels (locked construction)
    cur = [c for c in us if c["group"] == "currituck" and c.get("dt")]
    rip_dates = {t.date() for t in rip_times}
    rip_sec = np.array([t.timestamp() for t in rip_times], dtype=float)
    rip_sec.sort()
    for c in cur:
        dt = datetime.fromisoformat(c["dt"])
        c["y_same_date"] = 1 if dt.date() in rip_dates else 0
        if rip_sec.size:
            k = int(np.searchsorted(rip_sec, dt.timestamp()))
            cand = []
            if k < rip_sec.size:
                cand.append(abs(rip_sec[k] - dt.timestamp()))
            if k > 0:
                cand.append(abs(rip_sec[k - 1] - dt.timestamp()))
            dt_min = min(cand) / 60.0 if cand else 1e9
        else:
            dt_min = 1e9
        c["y_pm30"] = 1 if dt_min <= 30 else 0
        c["min_to_rip"] = dt_min

    write_csv(out / "i2_currituck_clips_labeled.csv", cur)

    # Rip detections vs background tide at Duck
    duck = tides["duck_frf_currituck"]
    det_rows = []
    for t in rip_times:
        ph = tidal_phase(duck, t)
        det_rows.append({
            "dt": t.isoformat(),
            "hour_utc": t.hour,
            "daylight": int(_daylight_nc(t)),
            "eta_m": ph["eta"],
            "tide_phase": ph["phase"],
            "phase_bin": phase_bin(ph["phase"]),
        })
    det_ok = [d for d in det_rows if np.isfinite(d["eta_m"])]
    # Background: hourly Duck samples over the detection date span
    if det_ok:
        t0 = min(datetime.fromisoformat(d["dt"]).timestamp() for d in det_ok)
        t1 = max(datetime.fromisoformat(d["dt"]).timestamp() for d in det_ok)
        mask = (duck["t_sec"] >= t0) & (duck["t_sec"] <= t1)
        bg_eta = duck["eta"][mask]
        bg_phase = []
        for ts in duck["t_sec"][mask]:
            dt = datetime.fromtimestamp(float(ts), tz=timezone.utc)
            bg_phase.append(tidal_phase(duck, dt)["phase"])
        bg_phase = np.asarray(bg_phase, dtype=float)
    else:
        bg_eta = np.array([])
        bg_phase = np.array([])

    det_eta = np.array([d["eta_m"] for d in det_ok], dtype=float)
    det_phase = np.array([d["tide_phase"] for d in det_ok], dtype=float)
    labs_det, cuts_duck = tercile_labels(bg_eta) if bg_eta.size else (np.array([]), (float("nan"), float("nan")))
    # assign detection terciles using background Duck cuts
    q1, q2 = cuts_duck
    for d in det_ok:
        v = d["eta_m"]
        if not np.isfinite(v) or not np.isfinite(q1):
            d["eta_tercile"] = "na"
        elif v <= q1:
            d["eta_tercile"] = "low"
        elif v <= q2:
            d["eta_tercile"] = "mid"
        else:
            d["eta_tercile"] = "high"
    write_csv(out / "i2_rip_detections_with_tide.csv", det_ok)

    def _counts(items, key="eta_tercile"):
        outc = {"low": 0, "mid": 0, "high": 0, "na": 0}
        for it in items:
            outc[it.get(key, "na")] = outc.get(it.get(key, "na"), 0) + 1
        return outc

    def _phase_counts(items):
        outc = {"high_water": 0, "ebb": 0, "low_water": 0, "flood": 0, "na": 0}
        for it in items:
            outc[it.get("phase_bin", "na")] = outc.get(it.get("phase_bin", "na"), 0) + 1
        return outc

    def _mean_by(items, bin_key, val_key):
        buckets = defaultdict(list)
        for it in items:
            buckets[it.get(bin_key, "na")].append(it[val_key])
        return {k: nanmean(v) for k, v in buckets.items()}

    bhi_by_terc = _mean_by(us, "eta_tercile", "bhi")
    bhi_by_phase = _mean_by(us, "phase_bin", "bhi")
    low_bhi = [c["bhi"] for c in us if c.get("eta_tercile") == "low"]
    high_bhi = [c["bhi"] for c in us if c.get("eta_tercile") == "high"]
    mw = mannwhitney(low_bhi, high_bhi)
    perm = permutation_mean_diff(low_bhi, high_bhi, n_perm=args.n_perm)

    # Currituck P(rip) by tercile
    def _prev(items, ykey):
        outp = {}
        for lab in ("low", "mid", "high"):
            sub = [c for c in items if c.get("eta_tercile") == lab]
            if not sub:
                outp[lab] = {"n": 0, "pos": 0, "prev": float("nan")}
                continue
            pos = sum(int(c[ykey]) for c in sub)
            outp[lab] = {"n": len(sub), "pos": pos, "prev": pos / len(sub)}
        return outp

    prev_date = _prev(cur, "y_same_date")
    prev_30 = _prev(cur, "y_pm30")

    # AUROC overall and by tercile (same-date labels)
    auroc_all = auroc_safe([c["y_same_date"] for c in cur], [c["bhi"] for c in cur])
    auroc_30 = auroc_safe([c["y_pm30"] for c in cur], [c["bhi"] for c in cur])
    auroc_terc = {}
    for lab in ("low", "mid", "high"):
        sub = [c for c in cur if c.get("eta_tercile") == lab]
        auroc_terc[lab] = {
            "n": len(sub),
            "same_date": auroc_safe([c["y_same_date"] for c in sub], [c["bhi"] for c in sub]),
            "pm30": auroc_safe([c["y_pm30"] for c in sub], [c["bhi"] for c in sub]),
        }

    rho_eta, p_eta = spearman([c["eta_m"] for c in us], [c["bhi"] for c in us])
    rho_ph, p_ph = spearman(
        [c["tide_phase"] for c in us if np.isfinite(c.get("tide_phase", float("nan")))],
        [c["bhi"] for c in us if np.isfinite(c.get("tide_phase", float("nan")))],
    )

    # Detection vs background: fraction in low-water phase
    def _frac(counter, k):
        tot = sum(v for kk, v in counter.items() if kk != "na")
        return counter.get(k, 0) / tot if tot else float("nan")

    det_phase_c = _phase_counts(det_ok)
    bg_phase_items = [{"phase_bin": phase_bin(float(p))} for p in bg_phase]
    bg_phase_c = _phase_counts(bg_phase_items)
    det_day = [d for d in det_ok if d["daylight"]]
    det_day_phase = _phase_counts(det_day)

    # Hour-of-day vs tide confound
    hour_det = np.bincount([d["hour_utc"] for d in det_ok], minlength=24).tolist()
    hour_clip = np.bincount([int(c["hour_utc"]) for c in us if c.get("hour_utc") != ""], minlength=24).tolist()

    # Decision
    bhi_low_gt_high = np.isfinite(perm["diff"]) and perm["diff"] > 0 and perm["p"] < 0.05
    rip_low_gt_high = (
        np.isfinite(prev_date["low"]["prev"])
        and np.isfinite(prev_date["high"]["prev"])
        and prev_date["low"]["prev"] > prev_date["high"]["prev"]
    )
    auroc_weak = auroc_all is None or auroc_all < 0.60
    if bhi_low_gt_high and rip_low_gt_high and auroc_weak:
        decision = "CORE"
        decision_text = (
            "BHI and independent same-date rip prevalence both rise at low water, "
            "while clip-level BHI AUROC stays near chance: treat I2 as the paper core "
            "(conditional probability / scale mismatch), not as a detector result."
        )
    elif (bhi_low_gt_high or rip_low_gt_high) and auroc_weak:
        decision = "MIXED"
        decision_text = (
            "Tidal structure appears in one of BHI or rip labels but not both, "
            "and clip-level AUROC remains weak. Keep I2 in Results but not as the sole headline."
        )
    else:
        decision = "SUPPLEMENT"
        decision_text = (
            "No coherent low-water elevation in both BHI and rip labels, or AUROC is not "
            "near-chance. Downgrade I2 to supplementary material."
        )

    summary = {
        "n_clips_total": len(clip_rows),
        "n_us_with_tide": len(us),
        "n_china_excluded": skipped_china,
        "n_currituck_labeled": len(cur),
        "n_rip_detections_parsed": len(rip_times),
        "n_rip_with_tide": len(det_ok),
        "tide_timezone": "GMT/UTC (CO-OPS time_zone=gmt; clip_id trailing Z)",
        "bhi_mean_by_eta_tercile": bhi_by_terc,
        "bhi_mean_by_phase_bin": bhi_by_phase,
        "bhi_low_minus_high": perm,
        "mannwhitney_low_vs_high_bhi": {"U": mw[0], "p": mw[1]},
        "spearman_bhi_vs_eta": {"rho": rho_eta, "p": p_eta},
        "spearman_bhi_vs_phase": {"rho": rho_ph, "p": p_ph},
        "currituck_same_date_prevalence_by_tercile": prev_date,
        "currituck_pm30_prevalence_by_tercile": prev_30,
        "auroc_bhi_same_date": auroc_all,
        "auprc_bhi_same_date": auprc_safe([c["y_same_date"] for c in cur], [c["bhi"] for c in cur]),
        "auroc_bhi_pm30": auroc_30,
        "auroc_same_date_by_tercile": auroc_terc,
        "rip_detection_phase_frac": {k: _frac(det_phase_c, k) for k in ("low_water", "high_water", "ebb", "flood")},
        "background_phase_frac": {k: _frac(bg_phase_c, k) for k in ("low_water", "high_water", "ebb", "flood")},
        "rip_detection_daylight_phase_frac": {k: _frac(det_day_phase, k) for k in ("low_water", "high_water", "ebb", "flood")},
        "rip_hour_utc_counts": hour_det,
        "us_clip_hour_utc_counts": hour_clip,
        "n_us_by_group": {g: sum(1 for c in us if c["group"] == g) for g in sorted(US_GROUPS)},
        "decision": decision,
        "decision_text": decision_text,
        "locked_webcoos_auroc_reference": 0.52,
        "caveats": [
            "China cameras (huangcuo, xishawan) excluded: no NOAA CO-OPS station.",
            "WebCOOS catalog is detection products, not a complete hourly presence/absence series; "
            "case-vs-background tide uses Duck hourly predictions over the detection date span as the null.",
            "YOLO detections are likely daylight-biased; daylight-only phase fractions are reported.",
            "Clip-level same-date labels match the locked 295/1289 construction only if counts agree.",
        ],
    }
    write_json(out / "i2_tidal_summary.json", summary)
    _write_report(out / "i2_tidal_report.md", summary, us, cur)
    _plot(fig_dir / "fig_i2_tidal_modulation.png", us, cur, det_ok, summary)
    print(f"I2 decision={decision} → {out / 'i2_tidal_report.md'}")


def _write_report(path: Path, s: dict, us: list, cur: list) -> None:
    def fmt(x, nd=3):
        if x is None or (isinstance(x, float) and not np.isfinite(x)):
            return "NA"
        return f"{x:.{nd}f}"

    bt = s["bhi_mean_by_eta_tercile"]
    lines = [
        "# I2 Tidal modulation and scale mismatch",
        "",
        f"**Decision: {s['decision']}.** {s['decision_text']}",
        "",
        f"- US clips with interpolated tide: **{s['n_us_with_tide']}** / {s['n_clips_total']} "
        f"(China excluded: {s['n_china_excluded']}).",
        f"- Timebase: {s['tide_timezone']}.",
        f"- Currituck clips with same-date / ±30 min labels: **{s['n_currituck_labeled']}**.",
        f"- WebCOOS rip detections with tide: **{s['n_rip_with_tide']}** / {s['n_rip_detections_parsed']}.",
        "",
        "## BHI vs water-level tercile (US cameras, station-specific cuts)",
        "",
        f"| Tercile | Mean BHI |",
        f"|---|---:|",
        f"| low | {fmt(bt.get('low'))} |",
        f"| mid | {fmt(bt.get('mid'))} |",
        f"| high | {fmt(bt.get('high'))} |",
        "",
        f"Low − high mean BHI = **{fmt(s['bhi_low_minus_high']['diff'])}** "
        f"(permutation p={fmt(s['bhi_low_minus_high']['p'], 4)}, n_perm={s['bhi_low_minus_high']['n_perm']}).",
        f"Mann–Whitney p={fmt(s['mannwhitney_low_vs_high_bhi']['p'], 4)}.",
        f"Spearman BHI vs η: ρ={fmt(s['spearman_bhi_vs_eta']['rho'])}, p={fmt(s['spearman_bhi_vs_eta']['p'], 4)}.",
        "",
        "## Independent rip labels vs tide (Currituck)",
        "",
        "Same-date prevalence (locked-style y):",
        "",
        "| Tercile | n | pos | P(y=1) |",
        "|---|---:|---:|---:|",
    ]
    for lab in ("low", "mid", "high"):
        d = s["currituck_same_date_prevalence_by_tercile"][lab]
        lines.append(f"| {lab} | {d['n']} | {d['pos']} | {fmt(d['prev'], 3)} |")
    lines += [
        "",
        f"Clip-level BHI AUROC (same-date) = **{fmt(s['auroc_bhi_same_date'])}** "
        f"(locked reference 0.52 is BHI+Hs+Tp logistic, different protocol).",
        f"±30 min AUROC = {fmt(s['auroc_bhi_pm30'])}.",
        "",
        "AUROC within tercile (same-date):",
    ]
    for lab, d in s["auroc_same_date_by_tercile"].items():
        lines.append(f"- {lab} (n={d['n']}): {fmt(d['same_date'])}")
    lines += [
        "",
        "## Rip detections vs background tidal phase (Duck)",
        "",
        "Detections are case-only; background is hourly Duck predictions over the same date span.",
        "",
        "| Phase bin | Detections | Background | Daylight detections |",
        "|---|---:|---:|---:|",
    ]
    for k in ("low_water", "ebb", "flood", "high_water"):
        lines.append(
            f"| {k} | {fmt(s['rip_detection_phase_frac'][k])} | "
            f"{fmt(s['background_phase_frac'][k])} | "
            f"{fmt(s['rip_detection_daylight_phase_frac'][k])} |"
        )
    lines += [
        "",
        "## Caveats",
        "",
    ]
    for c in s["caveats"]:
        lines.append(f"- {c}")
    lines += [
        "",
        "## Files",
        "",
        "- `outputs/innovation/i2_clips_with_tide.csv`",
        "- `outputs/innovation/i2_currituck_clips_labeled.csv`",
        "- `outputs/innovation/i2_rip_detections_with_tide.csv`",
        "- `outputs/innovation/i2_tidal_summary.json`",
        "- `outputs/figures/fig_i2_tidal_modulation.png`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(path: Path, us, cur, det_ok, summary) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from plot_style import FIG_DPI, use_science_style

    use_science_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))
    order = ["low", "mid", "high"]
    ax = axes[0, 0]
    data = [[c["bhi"] for c in us if c.get("eta_tercile") == lab] for lab in order]
    ax.boxplot(data, tick_labels=order, showfliers=False)
    ax.set_xlabel("Station-specific water-level tercile")
    ax.set_ylabel("BHI")
    ax.set_title("(a) US-camera BHI vs tide tercile")

    ax = axes[0, 1]
    prev = summary["currituck_same_date_prevalence_by_tercile"]
    xs = np.arange(3)
    ax.bar(xs, [prev[l]["prev"] if prev[l]["n"] else 0 for l in order], color="#c62828")
    ax.set_xticks(xs)
    ax.set_xticklabels(order)
    ax.set_ylabel("P(same-date rip)")
    ax.set_title("(b) Currituck clip rip prevalence vs tide")
    for i, lab in enumerate(order):
        ax.text(i, 0.01, f"n={prev[lab]['n']}", ha="center", va="bottom", fontsize=8)

    ax = axes[1, 0]
    phase_order = ["high_water", "ebb", "low_water", "flood"]
    bhi_p = [summary["bhi_mean_by_phase_bin"].get(k, float("nan")) for k in phase_order]
    det_p = [summary["rip_detection_phase_frac"].get(k, float("nan")) for k in phase_order]
    bg_p = [summary["background_phase_frac"].get(k, float("nan")) for k in phase_order]
    x = np.arange(len(phase_order))
    ax.plot(x, bhi_p, "o-", color="#1565c0", label="Mean BHI (US clips)")
    ax.set_ylabel("Mean BHI", color="#1565c0")
    ax2 = ax.twinx()
    ax2.plot(x, det_p, "s--", color="#c62828", label="Rip detections (frac)")
    ax2.plot(x, bg_p, "^:", color="#9e9e9e", label="Background tide hours (frac)")
    ax2.set_ylabel("Fraction")
    ax.set_xticks(x)
    ax.set_xticklabels(phase_order, rotation=20, ha="right")
    ax.set_title("(c) Phase: BHI vs detection vs background")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="best")

    ax = axes[1, 1]
    hours = np.arange(24)
    det_h = np.array(summary["rip_hour_utc_counts"], dtype=float)
    clip_h = np.array(summary["us_clip_hour_utc_counts"], dtype=float)
    if det_h.sum():
        det_h = det_h / det_h.sum()
    if clip_h.sum():
        clip_h = clip_h / clip_h.sum()
    ax.plot(hours, det_h, color="#c62828", label="Rip detections")
    ax.plot(hours, clip_h, color="#1565c0", label="US VWBT clips")
    ax.set_xlabel("Hour (UTC)")
    ax.set_ylabel("Share")
    ax.set_title("(d) Hour-of-day sampling (confound check)")
    ax.legend(fontsize=7)
    ax.set_xlim(0, 23)

    fig.suptitle(f"I2 | Tidal modulation — decision {summary['decision']}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
