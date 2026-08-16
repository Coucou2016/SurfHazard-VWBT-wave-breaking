"""SAM zero-shot foam segmentation with UNION mask (fixes foam_frac > 1.0 bug)."""
import cv2, numpy as np, torch, json, csv
from pathlib import Path
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator


def is_foam_like(mask_data: dict, img_rgb: np.ndarray) -> bool:
    """Classify a SAM mask as foam-like based on brightness and geometry."""
    seg = mask_data["segmentation"]
    area = mask_data["area"]
    masked_pixels = img_rgb[seg]
    if len(masked_pixels) < 10:
        return False
    mean_v = float(np.mean(cv2.cvtColor(
        masked_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)[:, :, 2]))
    # Foam: bright (V > 120) and reasonable area (>50 px)
    return mean_v > 120 and area > 50


def compute_union_foam(masks: list, img_rgb: np.ndarray, img_h: int, img_w: int) -> dict:
    """Compute UNION of all foam-like masks (not sum of areas)."""
    foam_union = np.zeros((img_h, img_w), dtype=bool)
    foam_masks = []
    for m in masks:
        if is_foam_like(m, img_rgb):
            foam_union |= m["segmentation"]
            foam_masks.append({
                "area": int(m["area"]),
                "bbox": [int(x) for x in m["bbox"]],
                "stability_score": float(m.get("stability_score", 0)),
            })
    foam_frac = float(np.mean(foam_union))
    return {
        "n_foam_masks": len(foam_masks),
        "foam_frac": round(foam_frac, 6),
        "foam_pixels": int(np.sum(foam_union)),
        "total_pixels": img_h * img_w,
    }


def main():
    ckpt = Path("data/models/sam_vit_b_01ec64.pth")
    if not ckpt.exists():
        print(f"SAM checkpoint not found: {ckpt}")
        return

    print(f"Loading SAM ({ckpt.stat().st_size/1e6:.0f} MB)...")
    sam = sam_model_registry["vit_b"](checkpoint=str(ckpt))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam.to(device)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)

    mask_generator = SamAutomaticMaskGenerator(
        sam, points_per_side=16, pred_iou_thresh=0.86,
        stability_score_thresh=0.92, min_mask_region_area=100,
    )

    # Process samples
    clips = [
        ("VWBT_HighBHI_Huangcuo", "data/processed/WB_Set_B_jpg/Spilling-1649-huangcuo_c1-20240726040859Z", "dir"),
        ("VWBT_LowBHI_Jennette", "data/processed/WB_Set_B_jpg/Surging-1711-jennette_south-20221102204128Z", "dir"),
    ]
    ripvis_dir = Path("data/ripvis/train/videos")
    if ripvis_dir.exists():
        rv = sorted(ripvis_dir.glob("*.mp4"))
        if rv:
            clips.append(("RipVIS_Train", str(rv[0]), "mp4"))

    results = []
    for name, source, src_type in clips:
        print(f"\nProcessing: {name}")
        frames = []
        if src_type == "dir":
            for fp in sorted(Path(source).glob("frame_*.jpg"))[:3]:
                img = cv2.imread(str(fp))
                if img is not None:
                    frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        elif src_type == "mp4":
            cap = cv2.VideoCapture(source)
            for _ in range(3):
                ret, frame = cap.read()
                if ret:
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()

        for fi, img_rgb in enumerate(frames):
            h_orig, w_orig = img_rgb.shape[:2]
            max_size = 512
            if max(h_orig, w_orig) > max_size:
                scale = max_size / max(h_orig, w_orig)
                img_proc = cv2.resize(img_rgb, (int(w_orig * scale), int(h_orig * scale)))
            else:
                img_proc = img_rgb
            h_proc, w_proc = img_proc.shape[:2]

            with torch.no_grad():
                all_masks = mask_generator.generate(img_proc)

            foam = compute_union_foam(all_masks, img_proc, h_proc, w_proc)
            results.append({
                "source": name, "frame": fi,
                "n_total_sam_masks": len(all_masks),
                "n_foam_masks": foam["n_foam_masks"],
                "foam_frac_union": foam["foam_frac"],
                "img_size_processed": f"{w_proc}x{h_proc}",
                "img_size_original": f"{w_orig}x{h_orig}",
            })
            print(f"  Frame {fi}: {len(all_masks)} masks, {foam['n_foam_masks']} foam "
                  f"(union frac={foam['foam_frac']:.4f}) [was >1.0 bug, now fixed]")

    out = Path("outputs/segmentation/sam_foam_results_fixed.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {out}")
    for r in results:
        assert 0 <= r["foam_frac_union"] <= 1.01, f"foam_frac still invalid: {r['foam_frac_union']}"
    print("All foam_frac values in [0,1] — union fix verified.")


if __name__ == "__main__":
    main()
