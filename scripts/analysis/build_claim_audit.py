"""Build claim audit table for manuscript submission readiness."""
import csv
from pathlib import Path

CLAIMS = [
    {
        "claim": "BHI captures alongshore breaking heterogeneity across beach-camera domains",
        "current_evidence": "9,000 VWBT clips computed; adaptive foam; 7 camera groups with systematic BHI variation",
        "status": "Ready",
        "needed": "None — Result 1 complete",
    },
    {
        "claim": "BHI/vRCPI predicts independent rip-current visual labels (WebCOOS)",
        "current_evidence": "WebCOOS Currituck: 10,748 rip-detection records identified; 100-record sample; same-camera correspondence confirmed",
        "status": "Not ready",
        "needed": "Full 10,748 catalog download; BHI computed on WebCOOS windows; AUROC/AUPRC/F2/FNR computed",
    },
    {
        "claim": "BHI/vRCPI predicts independent rip-current visual labels (RipVIS)",
        "current_evidence": "RipVIS: 148 videos, 46,576 frames indexed; 15-video BHI sample; 20.7% rip-annotated frames",
        "status": "Not ready",
        "needed": "Fixed-camera subset separation; window-level grouped validation; AUROC/AUPRC/F2; spatial consistency metrics",
    },
    {
        "claim": "BHI/vRCPI predicts rip-current visual labels (RipAID)",
        "current_evidence": "2,815 images downloaded and indexed; bounding-box annotations extracted",
        "status": "Supplementary only",
        "needed": "Image-level BHI-like features; AUROC; Supplementary Table",
    },
    {
        "claim": "BHI links to wave setup gradients and offshore-directed flow (XBeach)",
        "current_evidence": "324 scenarios configured; 12 smoke-test inputs generated; analytical radiation-stress estimates (27K pairs)",
        "status": "Not ready",
        "needed": "XBeach binary; execute smoke12; extract setup gradient and offshore velocity; Spearman correlation",
    },
    {
        "claim": "Cross-camera generalization failure is domain shift, not image quality",
        "current_evidence": "QA: 91.2% OK; Horace 99% OK but 13.7% LOCO; tmmc 100% OK but 51.7% LOCO",
        "status": "Ready",
        "needed": "None — Result 2/Supplementary complete",
    },
    {
        "claim": "BHI is robust to segmentation method",
        "current_evidence": "Adaptive HSV baseline; SAM zero-shot validated (union fix); foam_frac in [0,1]",
        "status": "Partial",
        "needed": "220-frame manual annotation set; HSV vs SAM vs manual comparison; Supplementary Table S2",
    },
    {
        "claim": "Physics-informed features improve cross-camera transfer vs video-only",
        "current_evidence": "CRNN LOCO: video-only 52.9% mean; physics-fusion not yet trained",
        "status": "Not ready",
        "needed": "CRNN + BHI + ERA5 training; compare video-only vs physics-fusion LOCO",
    },
    {
        "claim": "vRCPI provides calibrated rip-current potential screening",
        "current_evidence": "Logistic regression model; AUROC=1.0 (pseudo-labels); cv_y coefficient +5.96",
        "status": "Partial",
        "needed": "Replace pseudo-labels with WebCOOS/RipVIS labels; GAM/hierarchical model; calibration curves; recall-constrained threshold",
    },
    {
        "claim": "Entire workflow uses public data and is globally deployable",
        "current_evidence": "All 9 datasets are public; WebCOOS token-based access; code repository prepared",
        "status": "Ready",
        "needed": "Code release on GitHub; Docker/Conda environment; reproducible pipeline documentation",
    },
]


def main():
    out = Path("outputs/audit")
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / "claim_audit_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["claim", "current_evidence", "status", "needed"])
        w.writeheader()
        w.writerows(CLAIMS)

    # Summary
    statuses = {}
    for c in CLAIMS:
        statuses[c["status"]] = statuses.get(c["status"], 0) + 1
    print("Claim Audit Summary:")
    for s, n in sorted(statuses.items()):
        print(f"  {s}: {n}/{len(CLAIMS)}")
    print(f"\nSaved: {csv_path}")

    # Go/no-go summary
    ready = statuses.get("Ready", 0)
    partial = statuses.get("Partial", 0)
    not_ready = statuses.get("Not ready", 0)
    supp = statuses.get("Supplementary only", 0)
    print(f"\nGo/No-Go Assessment:")
    print(f"  Ready: {ready} | Partial: {partial} | Not ready: {not_ready} | Supplementary: {supp}")
    if not_ready >= 4:
        print("  VERDICT: NOT READY for submission — 4+ claims lack evidence")
    elif not_ready >= 2:
        print("  VERDICT: Close — complete WebCOOS + XBeach validation first")
    else:
        print("  VERDICT: Ready for CEE submission")


if __name__ == "__main__":
    main()
