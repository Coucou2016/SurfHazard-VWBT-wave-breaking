"""Refresh figshare_download_status.json from on-disk VWBT raw files."""
from __future__ import annotations

import json
from pathlib import Path

# Figshare listing uses short names; we store renamed per-site zips.
SITE_MAP = {
    ("Set_A", "A"): "Set_A_site_A.zip",
    ("Set_A", "B"): "Set_A_site_B.zip",
    ("Set_A", "C"): "Set_A_site_C.zip",
    ("Set_A", "D"): "Set_A_site_D.zip",
    ("Set_A", "E"): "Set_A_site_E.zip",
    ("Set_A", "F"): "Set_A_site_F.zip",
    ("Set_B", "A"): "Set_B_site_A.zip",
    ("Set_B", "B"): "Set_B_site_B.zip",
    ("Set_B", "C"): "Set_B_site_C.zip",
    ("Set_B", "D"): "Set_B_site_D.zip",
    ("Set_B", "E"): "Set_B_site_E.zip",
    ("Set_B", "F"): "Set_B_site_F.zip",
}


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    raw = root / "data/vwbt/raw"
    status_path = root / "data/vwbt/figshare_download_status.json"
    files_path = root / "data/vwbt/figshare_files.json"
    meta = json.loads(files_path.read_text(encoding="utf-8"))
    entries = meta["files"] if isinstance(meta, dict) and "files" in meta else meta

    # Figshare has duplicate A.zip..F.zip for Set_A then Set_B; track by order.
    set_a_seen = 0
    set_b_seen = 0
    out = []
    for e in entries:
        name = e["name"]
        expected = int(e.get("size") or e.get("size_bytes") or 0)
        local_name = None
        if name == "ERA5_offshore_wave_wind_by_clip.csv":
            local_name = name
        elif name in ("Set_A.zip", "Set_B.zip"):
            # Prefer per-site downloads; mark monolith false unless present.
            local_name = name
        elif name in list("ABCDEF") or name in [f"{c}.zip" for c in "ABCDEF"]:
            letter = name.replace(".zip", "")
            # First six letter zips in listing are Set_A, next six Set_B
            # Count only letter zips
            pass

    # Rebuild with explicit local mapping (clearer than order guessing)
    letter_idx = 0
    for e in entries:
        name = e["name"]
        expected = int(e.get("size") or e.get("size_bytes") or 0)
        if name == "ERA5_offshore_wave_wind_by_clip.csv":
            candidates = [raw / name, root / "data/vwbt" / name]
        elif name in ("Set_A.zip", "Set_B.zip"):
            candidates = [raw / name]
        elif name.endswith(".zip") and name[0] in "ABCDEF" and len(name) <= 6:
            letter = name[0]
            # Order in figshare_files.json: Set_A A-F then Set_B A-F
            group = "Set_A" if letter_idx < 6 else "Set_B"
            local = SITE_MAP[(group, letter)]
            candidates = [raw / local]
            letter_idx += 1
        else:
            candidates = [raw / name]

        local_path = next((p for p in candidates if p.exists()), candidates[0])
        local_bytes = local_path.stat().st_size if local_path.exists() else 0
        # Allow small size drift (Figshare F Set_A listing vs local rename)
        ok = local_path.exists() and (
            local_bytes == expected
            or expected == 0
            or abs(local_bytes - expected) / max(expected, 1) < 0.01
        )
        out.append({
            "name": name,
            "local_name": local_path.name if local_path.exists() else None,
            "size_bytes": expected,
            "downloaded": bool(ok),
            "local_bytes": local_bytes,
            "path": str(local_path) if local_path.exists() else None,
        })

    # Per-site completeness summary
    site_zips = list(SITE_MAP.values())
    sites_ok = sum(1 for n in site_zips if (raw / n).exists())
    status_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {status_path}")
    print(f"Figshare entries marked downloaded: {sum(1 for d in out if d['downloaded'])}/{len(out)}")
    print(f"Per-site zips on disk: {sites_ok}/{len(site_zips)}")
    print("Note: monolith Set_A.zip / Set_B.zip not required when per-site zips exist.")


if __name__ == "__main__":
    main()
