"""Download the Zenodo files, resuming partial downloads and checking MD5.

    python scripts/download_data.py --list
    python scripts/download_data.py test_sets

Data goes to <name>.part first and is renamed only once its size and MD5 match,
so a file with its final name has always been verified.
"""

import argparse
import hashlib
import json
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHUNK = 4 * 1024 * 1024
SPARE_BYTES = 5 * 10**9


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def free_bytes(folder: Path) -> int:
    """Free space, limited by the Windows drive when running inside WSL.

    WSL's virtual disk reports up to 1 TB free even when C: has far less.
    """
    free = shutil.disk_usage(folder).free
    windows = Path("/mnt/c")
    if windows.is_mount():
        free = min(free, shutil.disk_usage(windows).free)
    return free


def fetch(url: str, part: Path, size: int) -> None:
    """Append the missing bytes of `url` to `part`."""
    have = part.stat().st_size if part.exists() else 0
    if have == size:
        return
    headers = {"User-Agent": "python-urllib"}
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=60) as response:
        # 206 means the server honoured the range. 200 means it is sending the
        # whole file, so start again rather than append a second copy.
        resuming = response.status == 206
        done = have if resuming else 0
        last = time.monotonic()
        with open(part, "ab" if resuming else "wb") as f:
            while block := response.read(CHUNK):
                f.write(block)
                done += len(block)
                if time.monotonic() - last > 15:
                    print(f"  {done / 1e9:.2f} / {size / 1e9:.2f} GB", flush=True)
                    last = time.monotonic()


def download(url: str, dest: Path, size: int, md5: str, retries: int = 8, wait: float = 5) -> None:
    if dest.exists():
        if dest.stat().st_size == size and md5sum(dest) == md5:
            print(f"{dest.name}: already downloaded, checksum OK")
            return
        raise SystemExit(f"{dest} exists but fails its checksum. Move it away and retry.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if part.exists() and part.stat().st_size > size:
        raise SystemExit(f"{part} is larger than expected. Move it away and retry.")
    needed = size - (part.stat().st_size if part.exists() else 0)
    if free_bytes(dest.parent) < needed + SPARE_BYTES:
        raise SystemExit(f"Not enough disk space: need {needed / 1e9:.1f} GB plus 5 GB spare.")

    for attempt in range(1, retries + 1):
        try:
            fetch(url, part, size)
        except (urllib.error.URLError, OSError) as error:
            print(f"  attempt {attempt}/{retries}: {error}", flush=True)
        if part.exists() and part.stat().st_size >= size:
            break
        if attempt < retries:
            time.sleep(wait)
    else:
        raise SystemExit("Download incomplete. Run the same command again to resume.")

    if part.stat().st_size != size or md5sum(part) != md5:
        raise SystemExit(f"{part} fails its checksum. Move it away and retry.")
    part.rename(dest)
    print(f"{dest.name}: downloaded, checksum OK")


def main() -> None:
    config = json.loads((ROOT / "configs" / "data.json").read_text())
    files = config["files"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", metavar="FILE", help=", ".join(files))
    parser.add_argument("--list", action="store_true", help="show the files and exit")
    args = parser.parse_args()

    if args.list or not args.files:
        for key, info in files.items():
            print(f"{key:14s} {info['size'] / 1e9:.2f} GB  {info['name']}\n{'':14s} {info['use']}")
        return
    if unknown := set(args.files) - set(files):
        parser.error(f"unknown file: {', '.join(sorted(unknown))}")
    for key in args.files:
        info = files[key]
        url = f"{config['base_url']}/{info['name']}/content"
        download(url, ROOT / "data" / info["name"], info["size"], info["md5"])


if __name__ == "__main__":
    main()
