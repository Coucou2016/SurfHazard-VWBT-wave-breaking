"""SAM zero-shot foam segmentation on VWBT + RipVIS frames."""
import cv2, numpy as np, torch, json
from pathlib import Path
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator


def main():
    ckpt = Path("data/models/sam_vit_b_01ec64.pth")
    print(f"Loading SAM ({ckpt.stat().st_size/1e6:.0f} MB)...")
    sam = sam_model_registry["vit_b"](checkpoint=str(ckpt))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sam.to(device)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.20)
    print(f"SAM loaded on {device}")

    mask_generator = SamAutomaticMaskGenerator(
        sam, points_per_side=16, pred_iou_thresh=0.86,
        stability_score_thresh=0.92, min_mask_region_area=100,
    )

    clips = [
        ("VWBT_HighBHI_Huangcuo", Path("data/processed/WB_Set_B_jpg/Spilling-1649-huangcuo_c1-20240726040859Z"), "dir"),
        ("VWBT_LowBHI_Jennette", Path("data/processed/WB_Set_B_jpg/Surging-1711-jennette_south-20221102204128Z"), "dir"),
    ]
    ripvis_videos = sorted(Path("data/ripvis/train/videos").glob("*.mp4"))
    if ripvis_videos:
        clips.append(("RipVIS_Train", ripvis_videos[0], "mp4"))

    results = []
    for name, source, src_type in clips:
        print(f"\nProcessing: {name}")
        frames_data = []
        if src_type == "dir":
            for fp in sorted(source.glob("frame_*.jpg"))[:2]:
                img = cv2.imread(str(fp))
                if img is not None:
                    frames_data.append(img)
        elif src_type == "mp4":
            cap = cv2.VideoCapture(str(source))
            for _ in range(2):
                ret, frame = cap.read()
                if ret:
                    frames_data.append(frame)
            cap.release()

        for fi, img_bgr in enumerate(frames_data):
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]
            max_size = 512
            if max(h, w) > max_size:
                scale = max_size / max(h, w)
                img_rgb = cv2.resize(img_rgb, (int(w * scale), int(h * scale)))

            with torch.no_grad():
                masks = mask_generator.generate(img_rgb)

            foam_masks = []
            for m in masks:
                seg = m["segmentation"]
                area = m["area"]
                masked = img_rgb[seg]
                if len(masked) > 0:
                    mv = float(np.mean(cv2.cvtColor(masked.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)[:, :, 2]))
                    if mv > 120 and area > 50:
                        foam_masks.append({"area": area, "mean_v": mv, "bbox": list(m["bbox"])})

            foam_frac = sum(x["area"] for x in foam_masks) / (h * w) if foam_masks else 0.0
            results.append({
                "source": name, "frame": fi,
                "n_total_masks": len(masks),
                "n_foam_masks": len(foam_masks),
                "foam_frac_sam": round(foam_frac, 6),
                "image_size": f"{w}x{h}",
            })
            nf = len(foam_masks)
            print(f"  Frame {fi}: {len(masks)} SAM masks, {nf} foam-like, frac={foam_frac:.4f}")

    out = Path("outputs/validation/sam_foam_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    n_with_foam = sum(1 for r in results if r["n_foam_masks"] > 0)
    print(f"\nSaved: {out}")
    print(f"SAM foam: {n_with_foam}/{len(results)} frames have foam")


if __name__ == "__main__":
    main()
