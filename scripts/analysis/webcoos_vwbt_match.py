"""Match WebCOOS rip detections with VWBT BHI for Currituck camera."""
import json, csv
from pathlib import Path
from datetime import datetime
import numpy as np

# Load WebCOOS rip data
rip_data = json.loads(Path("data/webcoos/rip_detection_sample.json").read_text())
print(f"WebCOOS rip records: {len(rip_data)}")

import re
rip_times = []
for r in rip_data:
    url = r.get("url", "")
    # Extract timestamp from URL path: ...2024-05-31-212114Z.jsonl
    m = re.search(r"(\d{4}-\d{2}-\d{2}-\d{6})Z", url)
    if m:
        try:
            dt = datetime.strptime(m.group(1), "%Y-%m-%d-%H%M%S")
            rip_times.append(dt)
        except Exception:
            pass
print(f"Parsed rip timestamps from URLs: {len(rip_times)}")

# Load VWBT BHI for currituck camera
bhi_rows = []
with open("outputs/bhi/bhi_features.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if "currituck" in r.get("camera", "").lower():
            bhi_rows.append(r)
print(f"VWBT Currituck clips: {len(bhi_rows)}")

# Parse VWBT timestamps
vwbt_times = []
for r in bhi_rows:
    ts_str = r["clip_id"].split("-")[-1] if "-" in r["clip_id"] else ""
    if ts_str and ts_str.endswith("Z"):
        try:
            dt = datetime.strptime(ts_str, "%Y%m%d%H%M%SZ")
            vwbt_times.append({
                "dt": dt, "bhi": float(r["bhi"]),
                "vrcpi": float(r.get("vrcpi", 0)),
                "clip_id": r["clip_id"],
                "wave_height": float(r.get("wave_height", 0)),
            })
        except Exception:
            pass
print(f"Parsed VWBT timestamps: {len(vwbt_times)}")

# Find temporal overlap
vwbt_dates = set(t["dt"].date() for t in vwbt_times)
rip_dates = set(t.date() for t in rip_times)
overlap_dates = vwbt_dates & rip_dates
print(f"\nVWBT date range: {min(vwbt_dates)} to {max(vwbt_dates)}")
print(f"Rip date range: {min(rip_dates)} to {max(rip_dates)}")
print(f"Overlapping dates: {len(overlap_dates)}")

overlap_vwbt = [t for t in vwbt_times if t["dt"].date() in overlap_dates]
print(f"\nOverlapping VWBT clips: {len(overlap_vwbt)}")
if overlap_vwbt:
    bhiv = np.array([t["bhi"] for t in overlap_vwbt])
    whv = np.array([t["wave_height"] for t in overlap_vwbt])
    print(f"BHI: mean={np.mean(bhiv):.4f} std={np.std(bhiv):.4f}")
    print(f"Wave height: mean={np.mean(whv):.2f}m")

# Save match results
match_results = {
    "webcoos_rip_count": len(rip_data),
    "vwbt_currituck_count": len(bhi_rows),
    "overlap_dates": len(overlap_dates),
    "overlap_vwbt_clips": len(overlap_vwbt),
    "rip_date_range": [str(min(rip_dates)), str(max(rip_dates))],
    "vwbt_date_range": [str(min(vwbt_dates)), str(max(vwbt_dates))],
    "note": "WebCOOS rip-detection (YOLOv8n+SAHI) vs VWBT BHI — same camera (Currituck Hampton Inn)",
}
Path("outputs/validation/webcoos_vwbt_match.json").write_text(json.dumps(match_results, indent=2))
print(f"\nSaved: outputs/validation/webcoos_vwbt_match.json")
