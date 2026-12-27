"""Compile the allocation-free browser bridge with Zig's Clang and LLD."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compiler(zig: Path | None = None) -> tuple[Path, Path]:
    if zig is None:
        pkg = importlib.util.find_spec("ziglang")
        if pkg is None or not pkg.origin:
            raise ValueError("install ziglang==0.14.1 or pass --zig /path/to/zig")
        zig = Path(pkg.origin).parent / ("zig.exe" if os.name == "nt" else "zig")
    root = zig.resolve(strict=True)
    include = root.parent / "lib" / "include"
    if not (include / "stdint.h").is_file():
        raise ValueError("expected a Zig distribution with lib/include")
    return root, include


def build(out: Path, zig: Path | None = None):
    exe, include = compiler(zig)
    version = subprocess.check_output([exe, "version"], text=True).strip()
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        objects = []
        for name in ("slatetide", "wasm"):
            obj = Path(tmp) / f"{name}.o"
            subprocess.run(
                [
                    exe,
                    "clang",
                    "--target=wasm32-unknown-unknown",
                    "-nostdlib",
                    "-std=c11",
                    "-ffreestanding",
                    "-isystem",
                    include,
                    "-O3",
                    "-ffp-contract=off",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-c",
                    f"native/{name}.c",
                    "-o",
                    obj,
                ],
                cwd=ROOT,
                check=True,
            )
            objects.append(obj)
        result = Path(tmp) / "slatetide.wasm"
        subprocess.run(
            [
                exe,
                "wasm-ld",
                "--no-entry",
                "--export-memory",
                "--strip-all",
                *objects,
                "-o",
                result,
            ],
            cwd=ROOT,
            check=True,
        )
        raw = result.read_bytes()
        if not raw.startswith(b"\0asm\x01\0\0\0"):
            raise ValueError("unexpected output format")
        out.write_bytes(raw)
    print("Zig", version, out.name, len(raw), hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--zig", type=Path)
    args = p.parse_args()
    build(args.output, args.zig)
