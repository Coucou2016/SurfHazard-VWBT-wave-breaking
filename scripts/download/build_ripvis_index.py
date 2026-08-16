"""Build comprehensive ripvis_index.csv from RipVIS COCO annotations + videos.

Output columns:
  video_id, split, frame_id, file_name, width, height,
  has_rip, n_rip_annotations, rip_area_px, rip_bbox, video_path
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


def load_coco(coco_path: Path) -> dict:
    with coco_path.open(encoding="utf-8") as f:
        return json.load(f)


def build_video_frame_map(coco: dict) -> dict[int, dict]:
    """Map image_id -> {file_name, width, height, video_id}."""
    img_map = {}
    for img in coco.get("images", []):
        fn = img.get("file_name", "")
        # e.g. "RipVIS-003_00123.jpg" -> video_id = "RipVIS-003"
        vid = fn.split("_")[0] if "_" in fn else fn.rsplit(".", 1)[0]
        img["video_id"] = vid
        img_map[img["id"]] = img
    return img_map


def build_annotation_index(coco: dict, img_map: dict) -> dict[int, list[dict]]:
    """Map image_id -> list of rip annotations."""
    ann_idx: dict[int, list[dict]] = {}
    for ann in coco.get("annotations", []):
        img_id = ann["image_id"]
        ann_idx.setdefault(img_id, []).append(ann)
    return ann_idx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ripvis-dir", type=Path, default=Path("data/ripvis"))
    parser.add_argument("--output", type=Path, default=Path("data/ripvis/ripvis_index.csv"))
    parser.add_argument("--video-index", type=Path, default=Path("data/ripvis/ripvis_video_index.csv"))
    args = parser.parse_args()

    rows: list[dict] = []
    video_rows: list[dict] = []

    # Process train split
    train_ann = args.ripvis_dir / "train" / "coco_annotations" / "train.json"
    train_videos_dir = args.ripvis_dir / "train" / "videos"

    for split, ann_path, videos_dir in [
        ("train", train_ann, train_videos_dir),
        ("test", args.ripvis_dir / "test" / "coco_annotations" / "test_without_annotations.json",
         args.ripvis_dir / "test" / "videos"),
    ]:
        if not ann_path.exists():
            print(f"Skip {split}: {ann_path} not found")
            continue

        coco = load_coco(ann_path)
        img_map = build_video_frame_map(coco)
        ann_idx = build_annotation_index(coco, img_map)

        # Per-video aggregation
        video_stats: dict[str, dict] = {}
        for img_id, img_info in img_map.items():
            vid = img_info["video_id"]
            rip_anns = ann_idx.get(img_id, [])
            has_rip = len(rip_anns) > 0
            total_rip_area = sum(a.get("area", 0) for a in rip_anns)

            rows.append({
                "video_id": vid,
                "split": split,
                "frame_id": img_id,
                "file_name": img_info.get("file_name", ""),
                "width": img_info.get("width", ""),
                "height": img_info.get("height", ""),
                "has_rip": int(has_rip),
                "n_rip_annotations": len(rip_anns),
                "rip_area_px": f"{total_rip_area:.1f}",
                "rip_bbox": json.dumps([a.get("bbox", []) for a in rip_anns[:5]]),
                "video_path": str(videos_dir / f"{vid}.mp4"),
            })

            if vid not in video_stats:
                video_stats[vid] = {
                    "video_id": vid, "split": split,
                    "n_frames": 0, "n_rip_frames": 0,
                    "video_path": str(videos_dir / f"{vid}.mp4"),
                    "video_exists": (videos_dir / f"{vid}.mp4").exists(),
                }
            video_stats[vid]["n_frames"] += 1
            if has_rip:
                video_stats[vid]["n_rip_frames"] += 1

        video_rows.extend(video_stats.values())

    # Write frame-level index
    if rows:
        keys = ["video_id", "split", "frame_id", "file_name", "width", "height",
                "has_rip", "n_rip_annotations", "rip_area_px", "rip_bbox", "video_path"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows[:200000])  # cap
        print(f"Frame index: {len(rows)} entries -> {args.output}")
        rip_frames = sum(1 for r in rows if r["has_rip"])
        total_frames = len(rows)
        print(f"  Rip frames: {rip_frames}/{total_frames} ({100*rip_frames/max(1,total_frames):.1f}%)")

    # Write video-level index
    if video_rows:
        vkeys = ["video_id", "split", "n_frames", "n_rip_frames", "video_path", "video_exists"]
        args.video_index.parent.mkdir(parents=True, exist_ok=True)
        with args.video_index.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=vkeys, extrasaction="ignore")
            w.writeheader()
            w.writerows(video_rows)
        n_with_videos = sum(1 for v in video_rows if v["video_exists"])
        print(f"Video index: {len(video_rows)} videos ({n_with_videos} with local files) -> {args.video_index}")


if __name__ == "__main__":
    main()
