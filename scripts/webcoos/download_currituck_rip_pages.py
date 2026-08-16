"""Download WebCOOS Currituck rip-detection catalog with paginated retry."""
import os, json, time, requests, csv
from pathlib import Path
from datetime import datetime
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
from load_tokens import get_webcoos_token

BASE = "https://app.webcoos.org/webcoos/api/v1"
SERVICE = "currituck_hampton_inn-rip-detection-results-s3"


def build_session():
    session = requests.Session()
    retry = Retry(
        total=8, backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def parse_timestamp(el: dict) -> str | None:
    """Try multiple fields to extract timestamp."""
    data = el.get("data", {})
    common = data.get("common", {})
    props = data.get("properties", {})

    candidates = [
        common.get("datetime"),
        common.get("datestr"),
        common.get("date"),
        props.get("timestamp"),
        props.get("start_time"),
        props.get("valid_time"),
    ]
    for c in candidates:
        if c:
            return str(c)

    # Parse from URL
    url = props.get("url", "")
    import re
    m = re.search(r"(\d{4}-\d{2}-\d{2}-\d{6})Z", url)
    if m:
        return m.group(1).replace("-", "") + "Z"
    return None


def main():
    token = get_webcoos_token()
    headers = {"Authorization": f"Token {token}", "Accept": "application/json",
               "User-Agent": "surfhazard-research/0.1"}
    session = build_session()

    out_dir = Path("data/webcoos/currituck_rip_pages")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Download pages
    total_downloaded = 0
    for page in range(1, 200):
        outfile = out_dir / f"page_{page:04d}.json"
        if outfile.exists():
            try:
                data = json.loads(outfile.read_text())
                total_downloaded += len(data.get("results", []))
                continue
            except Exception:
                outfile.unlink()

        params = {"service": SERVICE, "limit": 100, "page": page}
        try:
            r = session.get(f"{BASE}/elements/", headers=headers, params=params, timeout=90)
            r.raise_for_status()
            data = r.json()
            results = data.get("results", [])
            outfile.write_text(json.dumps(data, indent=2))
            n = len(results)
            total_downloaded += n
            print(f"Page {page}: {n} records (total: {total_downloaded})")
            if n == 0:
                break
            time.sleep(1.0)
        except Exception as e:
            print(f"Page {page}: FAILED — {str(e)[:100]}")
            time.sleep(10)
            continue

    print(f"\nDownload complete: {total_downloaded} records across {page} pages")

    # Parse all records into unified CSV
    all_records = []
    for fp in sorted(out_dir.glob("page_*.json")):
        data = json.loads(fp.read_text())
        for el in data.get("results", []):
            props = el["data"]["properties"]
            common = el["data"]["common"]
            ts = parse_timestamp(el)
            all_records.append({
                "record_id": common.get("uuid", ""),
                "camera_slug": "currituck_hampton_inn",
                "timestamp_utc": ts or "",
                "annotated_image_url": props.get("annotated_image_url", ""),
                "raw_url": props.get("url", ""),
                "model_name": "YOLOv8n+SAHI",
                "model_version": "webcoos-operational",
            })

    csv_path = Path("data/webcoos/currituck_rip_detection_full.csv")
    if all_records:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
            w.writeheader()
            w.writerows(all_records)
        print(f"CSV: {csv_path} ({len(all_records)} records)")
    else:
        print("No records parsed — check timestamp extraction")


if __name__ == "__main__":
    main()
