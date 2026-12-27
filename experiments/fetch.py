"""Download or verify immutable Open Bandit Random logs using the standard library."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = json.loads((ROOT / "study/source.json").read_bytes())
CAMPAIGNS = ("all", "men", "women")


def verify(path: Path, spec: dict) -> None:
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"unexpected length of {path}")
    with path.open("rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    if actual != spec["sha256"]:
        raise ValueError(f"digest mismatch for {path}")


def checked(directory: Path, name: str) -> Path:
    spec = SOURCE["files"][name]
    path = directory / f"{name}.csv"
    verify(path, spec)
    return path


def transfer(url: str, path: Path, size: int) -> None:
    start = path.stat().st_size if path.exists() else 0
    if start > size:
        raise ValueError(f"oversized partial file {path}")
    if start == size:
        return
    headers = {"Range": f"bytes={start}-"} if start else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as response:
        if response.status == 206:
            wanted = f"bytes {start}-{size - 1}/{size}"
            if response.headers.get("Content-Range") != wanted:
                raise ValueError("unexpected range response")
        elif response.status == 200:
            start = 0
        else:
            raise OSError(f"unexpected status {response.status}")
        with path.open("ab" if start else "wb") as stream:
            while chunk := response.read(1 << 20):
                if stream.tell() + len(chunk) > size:
                    raise ValueError("download larger than manifest")
                stream.write(chunk)
            if stream.tell() != size:
                raise OSError("incomplete transfer")


def fetch(directory: Path, name: str) -> Path:
    spec = SOURCE["files"][name]
    if spec["path"] != f"random/{name}/{name}.csv":
        raise ValueError("unrecognized source layout")
    directory.mkdir(exist_ok=True, parents=True)
    dst = directory / f"{name}.csv"
    if dst.exists():
        return checked(directory, name)
    partial = dst.with_suffix(".csv.part")
    rev = SOURCE["revision"]
    url = (
        f"https://huggingface.co/datasets/zozonext/open-bandit/resolve/{rev}/"
        f"{spec['path']}?download=true"
    )
    for attempt in range(4):
        try:
            transfer(url, partial, spec["bytes"])
            break
        except (OSError, http.client.IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    verify(partial, spec)
    partial.replace(dst)
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--campaigns", nargs="+", choices=CAMPAIGNS, default=CAMPAIGNS)
    parser.add_argument("--check", action="store_true", help="Verify existing files offline")
    args = parser.parse_args()
    for name in args.campaigns:
        path = (checked if args.check else fetch)(args.directory, name)
        print(f"verified {path.name} ({path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
