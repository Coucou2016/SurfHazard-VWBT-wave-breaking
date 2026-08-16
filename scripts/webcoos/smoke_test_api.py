"""Smoke-test WebCOOS API with token from accounts/.env. Never print the token."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "config"))
sys.path.insert(0, str(ROOT / "repos" / "py-webcoos-client"))

from load_tokens import get_webcoos_token  # noqa: E402


def main() -> int:
    token = get_webcoos_token()
    if not token or len(token) < 16:
        print("SMOKE FAIL: token missing or too short")
        return 2

    try:
        import pywebcoos
        api = pywebcoos.API(token, verbose=False)
        cams = api.get_cameras()
        n = len(cams)
        names = list(cams["Camera Name"].values)
        print(f"SMOKE PASS: pywebcoos assets OK, n_cameras={n}")
        for needle in ("Hampton Inn", "Jennette", "Oak Island"):
            hits = [n_ for n_ in names if needle.lower() in n_.lower()]
            print(f"  match '{needle}': {hits[:3]}")
        # Fetch one still element (metadata only)
        products = api.get_products("Beachfront from Hampton Inn, Corolla, NC")
        print(f"  currituck products: {products}")
        return 0
    except Exception as e:
        print(f"pywebcoos path failed: {type(e).__name__}: {e}")

    import requests

    headers = {"Authorization": f"Token {token}", "Accept": "application/json"}
    r = requests.get("https://app.webcoos.org/webcoos/api/v1/assets/", headers=headers, timeout=60)
    print(f"REST status={r.status_code}")
    if r.status_code in (401, 403):
        print("SMOKE FAIL: unauthorized")
        return 1
    if r.status_code != 200:
        print(f"SMOKE FAIL: HTTP {r.status_code}")
        return 1
    data = r.json()
    n = len(data.get("results", []))
    print(f"SMOKE PASS: REST assets OK, n_results={n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
