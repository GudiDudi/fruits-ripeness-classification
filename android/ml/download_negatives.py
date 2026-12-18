"""Download negative ("not avocado") images for the avocado gate.

Sources:
  * other fruit/vegetable classes of Fruits-360 (100x100) from the same GitHub mirror
    as download_dataset.py -> OUT/fruits-360-other/{Training,Test}/<class>/*.jpg
  * ImageNette2-160 (10 real-world ImageNet classes, ~95 MB) -> OUT/imagenette2-160/

The Fruits-360 mirror is fetched as one branch tarball (~350 MB): the GitHub tree
API is truncated for this repository (only the first ~78k files are listed), so the
API-based listing silently misses most Training classes. Only the members of the
selected classes are extracted from the archive.

Usage:
  python download_negatives.py [OUT_ROOT]   # default: C:/TEMP/opencode/data
"""
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

FRUITS_TGZ = "https://codeload.github.com/fruits-360/fruits-360-100x100/tar.gz/refs/heads/main"

# Avocado classes are excluded; the rest was picked to cover common fruits/vegetables
# that look somewhat similar to an avocado (dark berries, green apples, etc.).
OTHER_CLASSES = {
    "Apple 10", "Apple 11", "Apple 12", "Apple 13", "Apple 14",
    "Apple Golden 1", "Apple Granny Smith 1", "Apple Red 1",
    "Banana 1", "Banana 2", "Apricot 1", "Beetroot 1",
    "Cabbage red 1", "Cabbage white 1", "Blackberry 1", "Blueberry 1",
    "Cactus fruit 1", "Bean pod 1", "Almonds 1", "Caju seed 1",
}

IMAGENETTE_URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"


def download_fruits_other(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    expected = 2 * len(OTHER_CLASSES)  # Training + Test folders
    have = {p.parent.name for p in out.rglob("*.jpg") if p.parent.parent.name in ("Training", "Test")}
    if len(have) >= expected and all(
        (out / split / cls).is_dir()
        for split in ("Training", "Test")
        for cls in OTHER_CLASSES
    ):
        print("[fruits-360-other] already present:", out)
        return

    archive = out.parent / "fruits360-100x100.tar.gz"
    if not archive.exists() or archive.stat().st_size < 300_000_000:
        print("[fruits-360-other] downloading", FRUITS_TGZ, flush=True)
        t0 = time.time()
        req = urllib.request.Request(FRUITS_TGZ, headers={"User-Agent": "avocado-negatives-fetch"})
        with urllib.request.urlopen(req, timeout=600) as resp, open(archive, "wb") as f:
            n = 0
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                n += len(chunk)
                if n % (50 << 20) < (1 << 20):
                    print(f"  {n / 1048576:.0f} MB in {time.time() - t0:.0f}s", flush=True)
        print(f"[fruits-360-other] downloaded {n / 1048576:.0f} MB in {time.time() - t0:.0f}s", flush=True)

    print("[fruits-360-other] extracting selected classes", flush=True)
    kept = 0
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            parts = member.name.split("/", 3)  # <repo>/<split>/<class>/<file>
            if len(parts) != 4:
                continue
            _, split, cls, name = parts
            if split in ("Training", "Test") and cls in OTHER_CLASSES:
                dest = out / split / cls / name
                if dest.exists() and dest.stat().st_size == member.size:
                    kept += 1
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    dest.write_bytes(src.read())
                    kept += 1
    print("[fruits-360-other] extracted", kept, "files (cached included)", flush=True)


def download_imagenette(root: Path) -> None:
    dest = root / "imagenette2-160"
    if dest.exists() and any(dest.iterdir()):
        print("[imagenette] already present:", dest)
        return
    archive = root / "imagenette2-160.tgz"
    root.mkdir(parents=True, exist_ok=True)
    if not archive.exists() or archive.stat().st_size < 50_000_000:
        print("[imagenette] downloading", IMAGENETTE_URL)
        req = urllib.request.Request(IMAGENETTE_URL, headers={"User-Agent": "avocado-negatives-fetch"})
        with urllib.request.urlopen(req, timeout=600) as resp, open(archive, "wb") as f:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    print("[imagenette] extracting", archive.stat().st_size // 1024 // 1024, "MB")
    with tarfile.open(archive, "r:gz") as tf:
        tf.extractall(root)
    print("[imagenette] done:", dest)


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else r"C:\TEMP\opencode\data")
    download_fruits_other(root / "fruits-360-other")
    download_imagenette(root)
    n_fruit = sum(1 for _ in (root / "fruits-360-other").rglob("*.jpg"))
    n_im = sum(1 for _ in (root / "imagenette2-160").rglob("*.JPEG"))
    print(f"fruits-360-other: {n_fruit} images, imagenette: {n_im} images")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
