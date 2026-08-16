"""Fix Figure 5 (XBeach validation) + Figure S4 (WebCOOS readable x-axis)."""
import numpy as np, xarray as xr, csv, json
from pathlib import Path
from collections import defaultdict, Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out_dir = Path("outputs/figures")
out_dir.mkdir(parents=True, exist_ok=True)

# ===== FIGURE 5: XBeach 2D with valid scenarios =====
base = Path("outputs/simulation/currituck_real")
valid_scenarios = [
    ("median", 1.0, 5.6, 0.0, "Median (P50)"),
    ("high", 1.3, 6.9, 0.3, "High (P75)"),
    ("storm", 1.8, 8.3, 0.5, "Storm (P95)"),
]

fig = plt.figure(figsize=(16, 12))
gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.3)

for si, (sc, hs, tp, tide, label) in enumerate(valid_scenarios):
    nc = base / sc / "xboutput.nc"
    ds = xr.open_dataset(str(nc))

    H_last = ds["H"].values[-1]
    zs_last = ds["zs"].values[-1]
    D_last = ds["D"].values[-1]

    H_ashore = np.nanmean(H_last, axis=1)
    cv_y = float(np.nanstd(H_ashore) / (np.nanmean(H_ashore) + 1e-8))
    gap_f = float(np.nanmean(H_ashore < 0.7 * np.nanmax(H_ashore)))
    BHI_sim = cv_y + 0.3 * gap_f
    print(f"{sc}: Hs={hs}m H=[{np.nanmin(H_last):.3f},{np.nanmax(H_last):.3f}] "
          f"zs=[{np.nanmin(zs_last):.4f},{np.nanmax(zs_last):.4f}] BHI_sim={BHI_sim:.6f}")

    # Row 1: H
    ax = fig.add_subplot(gs[0, si])
    im = ax.pcolormesh(H_last.T, cmap="hot", shading="auto", vmin=0, vmax=1.5)
    ax.set_title(f"({chr(97+si)}) {label}  Hs={hs}m Tp={tp}s", fontweight="bold", fontsize=10)
    ax.set_xlabel("Cross-shore"); ax.set_ylabel("Alongshore")
    plt.colorbar(im, ax=ax, label="H (m)")

    # Row 2: zs
    ax = fig.add_subplot(gs[1, si])
    zs_abs = max(abs(np.nanmin(zs_last)), abs(np.nanmax(zs_last)), 0.01)
    im = ax.pcolormesh(zs_last.T, cmap="RdBu_r", shading="auto", vmin=-zs_abs, vmax=zs_abs)
    ax.set_title(f"({chr(100+si)}) Wave Setup (zs)", fontweight="bold", fontsize=10)
    ax.set_xlabel("Cross-shore"); ax.set_ylabel("Alongshore")
    plt.colorbar(im, ax=ax, label="zs (m)")

    # Row 3: D
    ax = fig.add_subplot(gs[2, si])
    D_clip = np.clip(D_last, 0, np.nanpercentile(D_last, 95))
    im = ax.pcolormesh(D_clip.T, cmap="YlOrRd", shading="auto")
    ax.set_title(f"({chr(103+si)}) Dissipation (D)", fontweight="bold", fontsize=10)
    ax.set_xlabel("Cross-shore"); ax.set_ylabel("Alongshore")
    plt.colorbar(im, ax=ax, label="D (W/m2)")

    ds.close()

fig.suptitle("Figure 5 | XBeach 2D Simulation with REAL Currituck FRF Bathymetry + VWBT ERA5 Waves\n"
             "Low swell (Hs=0.7m) excluded: below model wave-generation threshold",
             fontweight="bold", fontsize=14, y=0.99)
fig.savefig(out_dir / "fig5_xbeach_real_data.png", dpi=150, bbox_inches="tight", facecolor="white")
fig.savefig(out_dir / "fig5_xbeach_real_data.pdf", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Figure 5 saved: {out_dir}/fig5_xbeach_real_data.png")

# ===== FIGURE S4: WebCOOS with readable x-axis =====
rip_records = []
with open("data/webcoos/currituck_rip_detection_full.csv", encoding="utf-8") as f:
    rip_records = list(csv.DictReader(f))
rip_dates = Counter(r["timestamp_utc"][:8] for r in rip_records if r["timestamp_utc"])

bhi_rows = []
with open("outputs/bhi/bhi_features.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if "currituck" in r.get("camera", "").lower():
            bhi_rows.append(r)

vwbt_by_date = defaultdict(list)
for r in bhi_rows:
    ts = r["clip_id"].split("-")[-1]
    if ts.endswith("Z") and len(ts) == 15:
        vwbt_by_date[ts[:8]].append(float(r["bhi"]))

rip_set = set(rip_dates.keys())

fig, axes = plt.subplots(2, 2, figsize=(18, 10))

# Panel a: Timeline with sparse labels
all_dates = sorted(set(list(rip_dates.keys()) + list(vwbt_by_date.keys())))
rip_counts = [rip_dates.get(d, 0) for d in all_dates]
bhi_means = [np.mean(vwbt_by_date[d]) if d in vwbt_by_date else np.nan for d in all_dates]

axes[0, 0].bar(range(len(all_dates)), rip_counts, alpha=0.6, color="red", label="WebCOOS rip detections")
ax2 = axes[0, 0].twinx()
ax2.scatter(range(len(all_dates)), bhi_means, c="blue", s=15, alpha=0.7, label="VWBT BHI mean")

# Show only ~8 date labels
tick_step = max(1, len(all_dates) // 8)
tick_positions = list(range(0, len(all_dates), tick_step))
tick_labels = [all_dates[i] for i in tick_positions]
axes[0, 0].set_xticks(tick_positions)
axes[0, 0].set_xticklabels(tick_labels, fontsize=7, rotation=45, ha="right")
axes[0, 0].set_title("(a) WebCOOS Rip Detections & VWBT BHI Timeline\n(every ~10th date shown for readability)", fontweight="bold")
axes[0, 0].legend(loc="upper left", fontsize=7)
ax2.legend(loc="upper right", fontsize=7)

# Panel b: AUROC
feat_names = ["BHI only", "vRCPI", "BHI+Hs+Tp"]
feat_aurocs = [0.43, 0.51, 0.59]
colors_bar = ["#e74c3c", "#f39c12", "#2ecc71"]
axes[0, 1].bar(feat_names, feat_aurocs, color=colors_bar, alpha=0.8, width=0.5)
axes[0, 1].axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Random (0.5)")
axes[0, 1].set_ylabel("AUROC")
axes[0, 1].set_title("(b) WebCOOS Same-Camera Validation", fontweight="bold")
for i, v in enumerate(feat_aurocs):
    axes[0, 1].text(i, v + 0.01, f"{v:.2f}", ha="center", fontweight="bold", fontsize=11)
axes[0, 1].legend(fontsize=8)
axes[0, 1].set_ylim(0, 0.75)

# Panel c: Tp vs BHI
tp_vals = [float(r.get("wave_period", 0)) for r in bhi_rows if float(r.get("wave_period", 0)) > 0]
bhi_vals_c = [float(r["bhi"]) for r in bhi_rows if float(r.get("wave_period", 0)) > 0]
dates_c = []
for r in bhi_rows:
    ts = r["clip_id"].split("-")[-1]
    dates_c.append(ts[:8] if (ts.endswith("Z") and len(ts) == 15) else "")
colors_scatter = ["red" if d in rip_set else "gray" for d in dates_c[:len(tp_vals)]]
axes[1, 0].scatter(tp_vals, bhi_vals_c, c=colors_scatter[:len(tp_vals)], alpha=0.4, s=25, edgecolors="none")
axes[1, 0].set_xlabel("Tp (s)")
axes[1, 0].set_ylabel("BHI")
axes[1, 0].set_title("(c) Tp vs BHI (Red=Rip Day, Gray=No Rip)", fontweight="bold")

# Panel d: Daily BHI boxplot
rip_days_pos = [np.mean(vwbt_by_date[d]) for d in vwbt_by_date if d in rip_set]
rip_days_neg = [np.mean(vwbt_by_date[d]) for d in vwbt_by_date if d not in rip_set]
bp = axes[1, 1].boxplot(
    [rip_days_pos, rip_days_neg],
    labels=[f"Rip Days\n(n={len(rip_days_pos)})", f"Non-Rip Days\n(n={len(rip_days_neg)})"],
    patch_artist=True, widths=0.4,
)
for patch, color in zip(bp["boxes"], ["#e74c3c", "#3498db"]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
axes[1, 1].set_ylabel("Mean Daily BHI")
axes[1, 1].set_title("(d) Daily BHI: Rip vs Non-Rip (Currituck)", fontweight="bold")
axes[1, 1].grid(alpha=0.3, axis="y")

fig.suptitle("Figure S4 | WebCOOS Same-Camera External Validation — Currituck Hampton Inn\n"
             "10,748 operational rip-detection records (YOLOv8n+SAHI) x 1,289 VWBT BHI clips",
             fontweight="bold", fontsize=14)
fig.tight_layout()
fig.savefig(out_dir / "fig_s4_webcoos_validation.png", dpi=150, bbox_inches="tight", facecolor="white")
fig.savefig(out_dir / "fig_s4_webcoos_validation.pdf", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Figure S4 saved: {out_dir}/fig_s4_webcoos_validation.png")
print("All done.")
