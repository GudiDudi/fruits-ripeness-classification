"""Download the avocado classes of Fruits-360 (100x100) from the GitHub mirror.

Only the five avocado folders are fetched (about 18 MB), the full dataset is ~1.2 GB.
"""
import json
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "fruits-360/fruits-360-100x100"
BRANCH = "main"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\TEMP\opencode\data\fruits-360")

API = f"https://api.github.com/repos/{REPO}/git/trees/{BRANCH}?recursive=1"
RAW = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/"


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "avocado-dataset-fetch"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def fetch(entry) -> str:
    rel = entry["path"]
    dest = OUT / rel
    if dest.exists() and dest.stat().st_size == entry["size"]:
        return "cached"
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = RAW + urllib.parse.quote(rel)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "avocado-dataset-fetch"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = resp.read()
            if len(data) != entry["size"]:
                raise ValueError(f"size mismatch {len(data)} != {entry['size']}")
            dest.write_bytes(data)
            return "ok"
        except Exception as exc:  # noqa: BLE001
            if attempt == 3:
                return f"FAIL {rel}: {exc}"
    return "unreachable"


def main() -> int:
    tree = get_json(API)
    files = [
        e
        for e in tree["tree"]
        if e["type"] == "blob" and e["path"].split("/")[0] in ("Training", "Test") and "avocado" in e["path"].lower()
    ]
    print(f"files to fetch: {len(files)}")
    counts = {}
    errors = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for result in pool.map(fetch, files):
            if result.startswith("FAIL"):
                errors.append(result)
            counts[result] = counts.get(result, 0) + 1
    print("results:", counts)
    for err in errors[:20]:
        print(err)
    total = sum(p.stat().st_size for p in OUT.rglob("*.jpg"))
    print(f"downloaded {total / 1048576:.1f} MB into {OUT}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
