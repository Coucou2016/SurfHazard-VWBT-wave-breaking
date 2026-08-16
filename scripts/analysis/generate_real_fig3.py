"""Generate real-data Figure 3 from actual VWBT video frames."""
import cv2, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def _find_runs(mask):
    """Find contiguous runs of True in boolean mask."""
    runs, in_run, start = [], False, 0
    for i, v in enumerate(mask):
        if v and not in_run:
            start, in_run = i, True
        elif not v and in_run:
            runs.append((start, i - 1))
            in_run = False
    if in_run:
        runs.append((start, len(mask) - 1))
    return runs


data_root = Path("data/processed/WB_Set_B_jpg")
out_dir = Path("outputs/figures")
out_dir.mkdir(parents=True, exist_ok=True)

# Real clips with extreme BHI values
high_clip = "Spilling-1649-huangcuo_c1-20240726040859Z"  # BHI=4.67
low_clip = "Surging-1711-jennette_south-20221102204128Z"  # BHI=0.01


def load_clip_frames(clip_dir, n=60):
    frames = []
    for i in range(1, n + 1):
        fp = clip_dir / f"frame_{i:06d}.jpg"
        if fp.exists():
            img = cv2.imread(str(fp))
            if img is not None:
                frames.append(img)
    return frames


def compute_features(frames):
    """Compute visual features with adaptive per-frame foam segmentation."""
    stack = np.stack(frames, axis=0).astype(np.float32)
    timex = np.max(stack, axis=0).astype(np.uint8)

    var = np.var(stack, axis=0)
    var_norm = (var / (var.max() + 1e-8) * 255).astype(np.uint8)
    variance = cv2.applyColorMap(var_norm, cv2.COLORMAP_JET)

    masks = []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2].astype(np.float32)
        s = hsv[:, :, 1].astype(np.float32)
        # Adaptive foam detection:
        # Foam = bright (V > frame P90) AND low saturation (S < 50)
        v_thresh = np.percentile(v, 88)  # top 12% brightest pixels
        v_thresh = max(v_thresh, 140)     # but at least 140 (absolute floor)
        v_thresh = min(v_thresh, 200)     # cap at 200
        foam_mask = (v > v_thresh) & (s < 50)
        m = (foam_mask * 255).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        masks.append(m)

    foam_stack = np.stack([m.astype(np.float32) / 255.0 for m in masks], axis=0)
    foam_mean_raw = np.mean(foam_stack, axis=0)
    foam_mean = (foam_mean_raw * 255).astype(np.uint8)
    foam_color = cv2.applyColorMap(foam_mean, cv2.COLORMAP_HOT)

    h, w = foam_mean.shape
    n_bins = 20
    edges = np.linspace(0, h, n_bins + 1, dtype=int)
    p_bar = np.zeros(n_bins)
    for i in range(n_bins):
        if edges[i + 1] > edges[i]:
            p_bar[i] = float(np.mean(foam_mean[edges[i]:edges[i + 1], :] > 0))

    bin_centers = 0.5 * (edges[:-1] + edges[1:]) / h
    col_means = np.mean(foam_mean > 10, axis=0)

    gray_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames[:10]]
    flows = []
    for i in range(len(gray_frames) - 1):
        flow = cv2.calcOpticalFlowFarneback(
            gray_frames[i], gray_frames[i + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        flows.append(flow)
    mean_flow = np.mean(flows, axis=0)
    mag, _ = cv2.cartToPolar(mean_flow[..., 0], mean_flow[..., 1])
    flow_viz = cv2.applyColorMap(
        (mag / (mag.max() + 1e-8) * 255).astype(np.uint8), cv2.COLORMAP_TWILIGHT)

    return {
        "timex": timex, "variance": variance, "foam_mean": foam_color,
        "foam_mean_raw": foam_mean_raw, "p_bar": p_bar, "bin_centers": bin_centers,
        "col_means": col_means, "flow_viz": flow_viz,
        "foam_mask_example": masks[len(masks) // 2],
        "frame_example": frames[len(frames) // 2],
        "n_frames": len(frames),
    }


print("Loading high-BHI clip...")
high_dir = data_root / high_clip
high_frames = load_clip_frames(high_dir)
high_feat = compute_features(high_frames)
print(f"  {len(high_frames)} frames loaded, BHI=4.67, Hs={2.71}m")

print("Loading low-BHI clip...")
low_dir = data_root / low_clip
low_frames = load_clip_frames(low_dir)
low_feat = compute_features(low_frames)
print(f"  {len(low_frames)} frames loaded, BHI=0.01, Hs={1.06}m")

# === BUILD FIGURE 3 ===
fig = plt.figure(figsize=(18, 11), facecolor="white")
gs = fig.add_gridspec(3, 4, hspace=0.38, wspace=0.28)

# Row 1: Frames, Timex, Variance, Optical Flow
for col, (title, img, cmap) in enumerate([
    ("(a) Original Frame\nHuangcuo c1, Hs=2.71m", high_feat["frame_example"], None),
    ("(b) Timex (Max Projection)\nBright = persistent foam", high_feat["timex"], None),
    ("(c) Variance Map\nRed = high temporal change", high_feat["variance"], None),
    ("(d) Optical Flow (Farneback)\nPurple = strong motion", high_feat["flow_viz"], None),
]):
    ax = fig.add_subplot(gs[0, col])
    if cmap is None:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=9, fontweight="bold" if col == 0 else "normal")
    ax.axis("off")
    if col == 3:
        ax.text(10, 30, "offshore", color="white", fontsize=7, fontweight="bold")
        ax.text(10, img.shape[0] - 15, "nearshore", color="white", fontsize=7, fontweight="bold")

# Row 2: Foam mask, Foam mean, Cross-shore profile, Alongshore profile
ax = fig.add_subplot(gs[1, 0])
ax.imshow(high_feat["foam_mask_example"], cmap="gray")
ax.set_title("(e) Single-Frame Foam Mask\nHSV threshold + morph.", fontsize=9)
ax.axis("off")

ax = fig.add_subplot(gs[1, 1])
ax.imshow(cv2.cvtColor(high_feat["foam_mean"], cv2.COLOR_BGR2RGB))
ax.set_title("(f) Mean Foam Probability\n60-frame avg, HOT colormap", fontsize=9)
ax.axis("off")

ax = fig.add_subplot(gs[1, 2])
ax.plot(high_feat["bin_centers"], high_feat["p_bar"], "b-", lw=2.5, label=f"High BHI=4.67 (Huangcuo)")
ax.plot(low_feat["bin_centers"], low_feat["p_bar"], "r--", lw=2.5, label=f"Low BHI=0.01 (Jennette)")
ax.fill_between(high_feat["bin_centers"], 0, high_feat["p_bar"], alpha=0.15, color="blue")
ax.fill_between(low_feat["bin_centers"], 0, low_feat["p_bar"], alpha=0.15, color="red")
ax.set_xlabel("Normalized Cross-Shore Position (0=nearshore, 1=offshore)")
ax.set_ylabel("Foam Probability P_bar")
ax.set_title("(g) Cross-Shore Breaking Profile", fontsize=9, fontweight="bold")
ax.legend(fontsize=7, loc="upper right")
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[1, 3])
ax.plot(high_feat["col_means"], "b-", lw=1.8, alpha=0.85, label="High BHI: CV="
        + f"{np.std(high_feat['col_means'])/(np.mean(high_feat['col_means'])+1e-8):.2f}")
ax.plot(low_feat["col_means"], "r--", lw=1.8, alpha=0.85, label="Low BHI: CV="
        + f"{np.std(low_feat['col_means'])/(np.mean(low_feat['col_means'])+1e-8):.2f}")
ax.axhline(y=0.15, color="gray", ls=":", alpha=0.6, label="Gap threshold (0.15)")
# Highlight gaps
high_gaps = high_feat["col_means"] < 0.15
low_gaps = low_feat["col_means"] < 0.15
if high_gaps.any():
    for start, end in _find_runs(high_gaps):
        ax.axvspan(start, end, alpha=0.2, color="red")
if low_gaps.any():
    for start, end in _find_runs(low_gaps):
        ax.axvspan(start, end, alpha=0.1, color="blue")
ax.set_xlabel("Alongshore Column Index")
ax.set_ylabel("Foam Fraction")
ax.set_title("(h) Alongshore Breaking Intensity", fontsize=9, fontweight="bold")
ax.legend(fontsize=7, loc="upper right")
ax.grid(alpha=0.3)


# Row 3: Low-BHI clip comparison + component bar chart
ax = fig.add_subplot(gs[2, 0])
ax.imshow(cv2.cvtColor(low_feat["frame_example"], cv2.COLOR_BGR2RGB))
ax.set_title("(i) Low-BHI Clip\nJennette South, Hs=1.06m", fontsize=9, fontweight="bold")
ax.axis("off")

ax = fig.add_subplot(gs[2, 1])
ax.imshow(cv2.cvtColor(low_feat["foam_mean"], cv2.COLOR_BGR2RGB))
ax.set_title("(j) Low-BHI Foam Mean\nUniform alongshore breaking", fontsize=9)
ax.axis("off")

ax = fig.add_subplot(gs[2, 2:])
components = ["CV_y\n(Profile CV)", "G_gap\n(Gap Fraction)", "O_offshore\n(Offshore-Nearshore)", "BHI\n(Weighted Sum)"]
high_cv = np.std(high_feat["p_bar"]) / (np.mean(high_feat["p_bar"]) + 1e-8)
low_cv = np.std(low_feat["p_bar"]) / (np.mean(low_feat["p_bar"]) + 1e-8)
high_gap = np.mean(high_feat["col_means"] < 0.15)
low_gap = np.mean(low_feat["col_means"] < 0.15)
high_off = max(0, np.mean(high_feat["p_bar"][:5]) - np.mean(high_feat["p_bar"][-5:]))
low_off = max(0, np.mean(low_feat["p_bar"][:5]) - np.mean(low_feat["p_bar"][-5:]))

high_comp = [high_cv, high_gap, high_off, 4.6734]
low_comp = [low_cv, low_gap, low_off, 0.0101]

x = np.arange(len(components))
width = 0.32
b1 = ax.bar(x - width / 2, high_comp, width, label="High BHI (4.67) — Huangcuo, Hs=2.71m",
            color="#e74c3c", alpha=0.85, edgecolor="white")
b2 = ax.bar(x + width / 2, low_comp, width, label="Low BHI (0.01) — Jennette, Hs=1.06m",
            color="#3498db", alpha=0.85, edgecolor="white")
for bar, val in zip(b1, high_comp):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
            f"{val:.2f}", ha="center", fontsize=7, fontweight="bold")
for bar, val in zip(b2, low_comp):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
            f"{val:.2f}", ha="center", fontsize=7)
ax.set_xticks(x)
ax.set_xticklabels(components, fontsize=8)
ax.set_ylabel("Component Value")
ax.set_title("(k) BHI Component Decomposition — High vs. Low Rip Potential", fontsize=9, fontweight="bold")
ax.legend(fontsize=7.5, loc="upper left")
ax.grid(alpha=0.3, axis="y")

fig.suptitle(
    "Figure 3 | BHI Extraction from Real Shore-Based Video\n"
    "Huangcuo c1 (Xiamen, China) — High rip potential (BHI=4.67)  vs.  "
    "Jennette South (US East Coast) — Low rip potential (BHI=0.01)",
    fontweight="bold", fontsize=14, y=0.99)

for fmt in ["png", "pdf"]:
    fig.savefig(out_dir / f"fig3_bhi_extraction.{fmt}", dpi=150, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"\nReal-data Figure 3 saved: {out_dir}/fig3_bhi_extraction.png")
print(f"High BHI: {high_clip} ({len(high_frames)} frames)")
print(f"Low BHI:  {low_clip} ({len(low_frames)} frames)")
