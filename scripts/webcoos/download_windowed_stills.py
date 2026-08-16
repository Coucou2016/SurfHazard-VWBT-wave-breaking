"""Download windowed WebCOOS one-minute stills (not the million-image archive).

Primary: Currituck Hampton Inn on VWBT overlap dates plus a matched set of
non-rip dates. Optional small Jennette / Oak Island sample.

Resume-safe filenames under data/webcoos/downloads/. Never logs the API token.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "config"))
from load_tokens import get_webcoos_token  # noqa: E402

BASE = "https://app.webcoos.org/webcoos/api/v1"
CAMERAS = {
    "currituck_hampton_inn": {
        "name": "Beachfront from Hampton Inn, Corolla, NC",
        "stills_service": "currituck_hampton_inn-one-minute-stills-s3",
    },
    "jennette_north": {
        "name": "Jennette's Pier (north view), Nags Head, NC",
        "stills_service": "jennette_north-one-minute-stills-s3",
    },
    "oakisland_east": {
        "name": "Beachfront (east view), Oak Island, NC",
        "stills_service": "oakisland_east-one-minute-stills-s3",
    },
}


def build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=6,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def parse_ts(raw: str) -> datetime | None:
    if not raw:
        return None
    s = raw.replace("-", "").replace(":", "").replace("T", "").replace("Z", "")
    s = s[:14]
    try:
        return datetime.strptime(s, "%Y%m%d%H%M%S")
    except ValueError:
        return None


def load_rip_times(rip_csv: Path) -> list[datetime]:
    times = []
    with rip_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            dt = parse_ts(r.get("timestamp_utc") or "")
            if dt:
                times.append(dt)
    return times


def load_vwbt_currituck_dates(meta_csv: Path) -> dict[str, list[datetime]]:
    """camera_slug -> list of clip datetimes."""
    by_cam: dict[str, list[datetime]] = defaultdict(list)
    with meta_csv.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cam = (r.get("camera") or "").strip()
            dt = parse_ts(r.get("timestamp") or "")
            if dt and cam:
                by_cam[cam].append(dt)
    return by_cam


def pick_hours_for_date(dts: list[datetime], max_n: int) -> list[int]:
    hours = sorted({d.hour for d in dts})
    if len(hours) <= max_n:
        return hours
    # Evenly spaced subset
    idxs = [round(i * (len(hours) - 1) / (max_n - 1)) for i in range(max_n)]
    return [hours[i] for i in idxs]


def plan_currituck(
    vwbt_times: list[datetime],
    rip_times: list[datetime],
    stills_per_date: int,
    n_nonrip: int,
    rng: random.Random,
) -> tuple[list[date], list[date], list[tuple[date, int, str]]]:
    """Return overlap dates, non-rip dates, and (date, hour, label) slots."""
    vwbt_by_date: dict[date, list[datetime]] = defaultdict(list)
    for t in vwbt_times:
        vwbt_by_date[t.date()].append(t)
    rip_by_date: dict[date, list[datetime]] = defaultdict(list)
    for t in rip_times:
        rip_by_date[t.date()].append(t)

    vwbt_dates = set(vwbt_by_date)
    if not vwbt_dates:
        return [], [], []
    dmin, dmax = min(vwbt_dates), max(vwbt_dates)
    rip_in_range = {d for d in rip_by_date if dmin <= d <= dmax}
    overlap = sorted(vwbt_dates & set(rip_by_date))
    # Also include rip-in-range dates even if VWBT missed that calendar day,
    # but primary is the locked overlap (VWBT ∩ rip).
    nonrip_pool = sorted(d for d in vwbt_dates if d not in rip_by_date)
    n_nonrip = min(n_nonrip, len(nonrip_pool), max(len(overlap), 1))
    nonrip = sorted(rng.sample(nonrip_pool, n_nonrip)) if n_nonrip else []

    slots: list[tuple[date, int, str]] = []
    for d in overlap:
        hours = pick_hours_for_date(rip_by_date[d], stills_per_date)
        for h in hours:
            slots.append((d, h, "rip_overlap"))
    # Matched hours of day for non-rip dates
    rip_hours = sorted({h for _, h, _ in slots})
    if not rip_hours:
        rip_hours = [14, 16, 18, 20, 22]
    for d in nonrip:
        hours = rip_hours[:stills_per_date]
        if len(rip_hours) > stills_per_date:
            idxs = [round(i * (len(rip_hours) - 1) / (stills_per_date - 1)) for i in range(stills_per_date)]
            hours = [rip_hours[i] for i in idxs]
        for h in hours:
            slots.append((d, h, "nonrip"))
    return overlap, nonrip, slots


def fetch_one_element(
    session: requests.Session,
    headers: dict,
    service: str,
    day: date,
    hour: int,
) -> dict | None:
    start = datetime(day.year, day.month, day.day, hour, 0, 0)
    stop = start + timedelta(minutes=8)
    params = {
        "service": service,
        "starting_after": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "starting_before": stop.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": 5,
    }
    r = session.get(f"{BASE}/elements/", headers=headers, params=params, timeout=90)
    if r.status_code in (401, 403):
        raise SystemExit(f"STOP: API returned {r.status_code} unauthorized")
    r.raise_for_status()
    results = r.json().get("results") or []
    if results:
        return results[0]
    return None


def element_url_ts(el: dict) -> tuple[str | None, str | None]:
    data = el.get("data") or {}
    props = data.get("properties") or {}
    url = props.get("url") or props.get("media_url")
    tmin = ((data.get("extents") or {}).get("temporal") or {}).get("min")
    if not tmin:
        tmin = (data.get("common") or {}).get("datetime")
    return url, tmin


def safe_name(camera: str, tmin: str | None, url: str) -> str:
    dt = parse_ts(tmin or "")
    if dt:
        stamp = dt.strftime("%Y%m%dT%H%M%SZ")
    else:
        stamp = Path(url.split("?")[0]).stem.replace(":", "").replace(" ", "_")
    ext = Path(url.split("?")[0]).suffix or ".jpg"
    if ext.lower() not in {".jpg", ".jpeg", ".png"}:
        ext = ".jpg"
    return f"{camera}_{stamp}{ext}"


def download_file(session: requests.Session, url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return False
    r = session.get(url, stream=True, timeout=120)
    r.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with tmp.open("wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
    tmp.replace(dest)
    return True


def write_manifest(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stills-per-date", type=int, default=6)
    parser.add_argument("--n-nonrip", type=int, default=19)
    parser.add_argument("--sleep", type=float, default=0.6)
    parser.add_argument("--extra-sample", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    token = get_webcoos_token()
    headers = {
        "Authorization": f"Token {token}",
        "Accept": "application/json",
        "User-Agent": "surfhazard-research/0.1",
    }
    session = build_session()
    rng = random.Random(args.seed)

    meta_csv = ROOT / "data" / "vwbt" / "vwbt_master_metadata.csv"
    rip_csv = ROOT / "data" / "webcoos" / "currituck_rip_detection_full.csv"
    out_dir = ROOT / "data" / "webcoos" / "downloads"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "download_manifest.csv"
    plan_path = out_dir / "download_plan.json"

    vwbt = load_vwbt_currituck_dates(meta_csv)
    cur_times = vwbt.get("currituck_hampton_inn", [])
    rip_times = load_rip_times(rip_csv)
    overlap, nonrip, slots = plan_currituck(
        cur_times, rip_times, args.stills_per_date, args.n_nonrip, rng
    )
    print(f"VWBT Currituck clips: {len(cur_times)}")
    print(f"Rip records parsed: {len(rip_times)}")
    print(f"Overlap dates: {len(overlap)}")
    print(f"Non-rip dates sampled: {len(nonrip)}")
    print(f"Currituck slots: {len(slots)}")
    if overlap:
        print(f"  overlap range: {overlap[0]} .. {overlap[-1]}")

    extra_slots: list[tuple[str, date, int, str]] = []
    if args.extra_sample and overlap:
        # 4 dates x 4 hours for Jennette and Oak Island around overlap window
        extra_dates = overlap[:2] + overlap[-2:] if len(overlap) >= 4 else overlap
        extra_hours = [14, 17, 20]
        for cam in ("jennette_north", "oakisland_east"):
            for d in extra_dates[:3]:
                for h in extra_hours:
                    extra_slots.append((cam, d, h, "extra_sample"))

    plan = {
        "n_overlap_dates": len(overlap),
        "n_nonrip_dates": len(nonrip),
        "overlap_dates": [d.isoformat() for d in overlap],
        "nonrip_dates": [d.isoformat() for d in nonrip],
        "n_currituck_slots": len(slots),
        "n_extra_slots": len(extra_slots),
        "cameras": ["currituck_hampton_inn"] + (["jennette_north", "oakisland_east"] if extra_slots else []),
    }
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"Wrote plan: {plan_path}")

    jobs: list[tuple[str, date, int, str]] = [
        ("currituck_hampton_inn", d, h, lab) for d, h, lab in slots
    ]
    jobs.extend(extra_slots)

    existing = {p.name for p in out_dir.glob("*.jpg")} | {p.name for p in out_dir.glob("*.jpeg")}
    rows: list[dict] = []
    n_new = 0
    n_skip = 0
    n_miss = 0
    for i, (cam, day, hour, label) in enumerate(jobs, 1):
        service = CAMERAS[cam]["stills_service"]
        try:
            el = fetch_one_element(session, headers, service, day, hour)
        except SystemExit:
            raise
        except Exception as e:
            print(f"[{i}/{len(jobs)}] {cam} {day} {hour:02d}Z QUERY FAIL: {type(e).__name__}")
            n_miss += 1
            time.sleep(args.sleep)
            continue
        if el is None:
            n_miss += 1
            if i <= 5 or i % 20 == 0:
                print(f"[{i}/{len(jobs)}] {cam} {day} {hour:02d}Z no element")
            time.sleep(args.sleep)
            continue
        url, tmin = element_url_ts(el)
        if not url:
            n_miss += 1
            time.sleep(args.sleep)
            continue
        fname = safe_name(cam, tmin, url)
        dest = out_dir / fname
        if fname in existing or dest.exists():
            n_skip += 1
            downloaded = False
        else:
            try:
                downloaded = download_file(session, url, dest)
                if downloaded:
                    n_new += 1
                    existing.add(fname)
            except Exception as e:
                print(f"[{i}/{len(jobs)}] DOWNLOAD FAIL {fname}: {type(e).__name__}")
                n_miss += 1
                time.sleep(args.sleep)
                continue
        rows.append({
            "camera": cam,
            "date": day.isoformat(),
            "hour_utc": hour,
            "label_plan": label,
            "timestamp_utc": tmin or "",
            "filename": fname,
            "url": url,
            "downloaded_now": int(downloaded),
        })
        if i <= 8 or i % 15 == 0 or downloaded:
            print(f"[{i}/{len(jobs)}] {fname} new={int(downloaded)} label={label}")
        time.sleep(args.sleep)

    write_manifest(manifest_path, rows)
    jpg_count = len(list(out_dir.glob("*.jpg"))) + len(list(out_dir.glob("*.jpeg")))
    print(
        f"DONE stills_on_disk={jpg_count} new={n_new} resume_skip={n_skip} "
        f"miss={n_miss} manifest_rows={len(rows)}"
    )
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
