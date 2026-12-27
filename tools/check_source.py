"""Check source distribution, wheel contents and stable ABI tags against this Git tree."""

from __future__ import annotations

import argparse
import base64
import configparser
import csv
import hashlib
import io
import re
import stat
import subprocess
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

PROJECT = tomllib.loads(Path("pyproject.toml").read_text("utf-8"))["project"]
VERSION = PROJECT["version"]
BASE = f"slatetide-{VERSION}"
INFO = f"{BASE}.dist-info/"
EGG = "src/slatetide.egg-info/"


def tracked():
    paths = subprocess.check_output(["git", "ls-files", "-z"]).decode().rstrip("\0").split("\0")
    result = {k for k in paths if not k.startswith((".", "docs/"))}
    if not {"pyproject.toml", "study/source.json", "LICENSE", "NOTICE.md"} <= result:
        raise ValueError("run from the project Git root")
    for name in result:
        path = Path(name)
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"expected a regular file: {name}")
    return result


def metadata(raw):
    msg = BytesParser().parsebytes(raw)
    fields = {
        "Name": "slatetide",
        "Version": VERSION,
        "License-Expression": "MIT",
        "Requires-Python": PROJECT["requires-python"],
        "Description-Content-Type": "text/markdown",
    }
    if any(msg.get_all(k) != [v] for k, v in fields.items()):
        raise ValueError("incorrect package metadata")
    if sorted(msg.get_all("License-File", [])) != sorted(PROJECT["license-files"]):
        raise ValueError("unexpected license metadata")
    body = msg.get_payload(decode=True).decode("utf-8").replace("\r\n", "\n").rstrip()
    if body != Path("README.md").read_text("utf-8").rstrip():
        raise ValueError("incorrect long description")


def source(path, expected, dest):
    if path.name != f"{BASE}.tar.gz":
        raise ValueError("unexpected package name")
    generated = {"PKG-INFO", "setup.cfg"} | {
        EGG + n
        for n in (
            "PKG-INFO",
            "entry_points.txt",
            "SOURCES.txt",
            "top_level.txt",
            "dependency_links.txt",
            "requires.txt",
        )
    }
    seen = set()
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=False)
    with tarfile.open(path, "r:gz") as package:
        for item in package:
            if item.isdir():
                continue
            prefix, sep, name = item.name.partition("/")
            if (
                not item.isfile()
                or prefix != BASE
                or not sep
                or name in seen
                or name not in expected | generated
            ):
                raise ValueError(f"unexpected source member: {item.name}")
            seen.add(name)
            with package.extractfile(item) as f:
                content = f.read()
            if name in ("PKG-INFO", EGG + "PKG-INFO"):
                metadata(content)
            if name not in expected:
                continue
            if content != Path(name).read_bytes():
                raise ValueError(f"source changed: {name}")
            if dest is not None:
                out = dest / name
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(content)
    missing = (expected | generated) - seen
    if missing:
        raise ValueError(f"incomplete source archive: {sorted(missing)}")
    print(f"{path.name}: {len(expected)} tracked source and study files matched")


def payload_files(package):
    """Accept auditwheel's optional directory entries, never unlisted payloads."""
    names = package.namelist()
    if len(names) != len(set(names)):
        raise ValueError("duplicate wheel entry")
    members = [item.filename for item in package.infolist() if not item.is_dir()]
    ancestors = {
        str(parent) + "/"
        for name in members
        for parent in PurePosixPath(name).parents
        if parent.parts
    }
    for item in package.infolist():
        kind = stat.S_IFMT(item.external_attr >> 16)
        if item.is_dir():
            if (
                item.filename not in ancestors
                or item.file_size
                or kind not in (0, stat.S_IFDIR)
            ):
                raise ValueError(f"unexpected directory entry: {item.filename}")
        elif kind not in (0, stat.S_IFREG):
            raise ValueError(f"unexpected wheel file type: {item.filename}")
    return members


def records(package, members):
    name = INFO + "RECORD"
    entries = list(csv.reader(io.StringIO(package.read(name).decode())))
    if sorted(x[0] for x in entries) != sorted(members):
        raise ValueError("RECORD does not cover the wheel")
    for filename, digest, size in entries:
        content = package.read(filename)
        value = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip("=")
        wanted = ("", "") if filename == name else ("sha256=" + value, str(len(content)))
        if (digest, size) != wanted:
            raise ValueError(f"inconsistent RECORD for {filename}")


def verify_machine(name, data, target):
    """Check both the file name and the binary built for each release runner."""
    families = {
        "linux-x64": r"manylinux[0-9_]+_x86_64",
        "linux-arm64": r"manylinux[0-9_]+_aarch64",
        "windows-x64": "win_amd64",
        "macos-x64": r"macosx_\d+_\d+_x86_64",
        "macos-arm64": r"macosx_\d+_\d+_arm64",
    }
    if target not in families or not all(
        re.fullmatch(families[target], tag) for tag in name.split(".")
    ):
        raise ValueError(f"wrong wheel tag {name!r} for {target}")
    arm = target.endswith("arm64")
    if len(data) < 64:
        raise ValueError("missing native header")
    if target.startswith("windows"):
        pos = int.from_bytes(data[60:64], "little")
        valid = data[:2] == b"MZ" and data[pos : pos + 6] == b"PE\0\0d\x86"
    elif target.startswith("linux"):
        valid = data[:6] == b"\x7fELF\x02\x01" and int.from_bytes(data[18:20], "little") == (
            183 if arm else 62
        )
    else:
        valid = data[:4] == b"\xcf\xfa\xed\xfe" and int.from_bytes(data[4:8], "little") == (
            0x100000C if arm else 0x1000007
        )
    if not valid:
        raise ValueError(f"unexpected extension architecture for {target}")


def wheel(path, expected, target=None):
    m = re.fullmatch(re.escape(BASE) + r"-cp311-abi3-([a-z0-9_.]+)\.whl", path.name)
    if not m:
        raise ValueError(f"not a CPython 3.11 stable ABI wheel: {path}")
    tags = m[1].split(".")
    ext = "_core.pyd" if m[1] == "win_amd64" else "_core.abi3.so"
    native = f"slatetide/{ext}"
    files = {n[4:]: Path(n) for n in expected if n.startswith("src/slatetide/")}
    files.update({INFO + "licenses/" + name: Path(name) for name in PROJECT["license-files"]})
    extras = {
        INFO + n for n in ("entry_points.txt", "METADATA", "WHEEL", "top_level.txt", "RECORD")
    }
    with zipfile.ZipFile(path) as package:
        members = payload_files(package)
        if sorted(set(files) | extras | {native}) != sorted(members):
            raise ValueError(
                f"unexpected wheel contents: {set(members) ^ (set(files) | extras | {native})}"
            )
        records(package, members)
        if target is not None:
            verify_machine(m[1], package.read(native), target)
        metadata(package.read(INFO + "METADATA"))
        fields = BytesParser().parsebytes(package.read(INFO + "WHEEL"))
        if fields["Root-Is-Purelib"] != "false" or set(fields.get_all("Tag", [])) != {
            "cp311-abi3-" + t for t in tags
        }:
            raise ValueError("wheel tags disagree")
        if package.getinfo(native).file_size < 4096:
            raise ValueError("missing native library")
        cli = configparser.ConfigParser(interpolation=None)
        cli.read_string(package.read(INFO + "entry_points.txt").decode())
        if cli.sections() != ["console_scripts"] or dict(cli["console_scripts"]) != {
            "slatetide": "slatetide.cli:main"
        }:
            raise ValueError("unexpected entry points")
        for name, original in files.items():
            if original.read_bytes() != package.read(name):
                raise ValueError(f"changed in wheel: {name}")
    print(f"{path.name}: {len(members)} files, CLI, licenses, headers and digests verified")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--target", help="Expected native release target for every wheel")
    p.add_argument("--copy-to", type=Path, help="New folder for verified sources")
    p.add_argument(
        "--wheels-only",
        action="store_true",
        help="Verify all native artifacts without a source tarball",
    )
    args = p.parse_args()
    expected = tracked()
    sdists = list(args.directory.glob("*.tar.gz"))
    wheels = list(args.directory.glob("*.whl"))
    if not wheels:
        p.error("expected at least one wheel")
    if args.wheels_only:
        if args.copy_to:
            p.error("--copy-to needs a source distribution")
    else:
        if len(sdists) != 1:
            p.error("expected exactly one source archive")
        source(sdists[0], expected, args.copy_to)
    for path in sorted(wheels):
        wheel(path, expected, args.target)


if __name__ == "__main__":
    main()
