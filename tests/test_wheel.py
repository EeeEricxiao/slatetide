"""Exercise archives with and without auditwheel's directory entries."""

import base64
import hashlib
import io
import stat
import zipfile

import pytest

from tools.check_source import INFO, payload_files, records, verify_machine

FILE = "slatetide/package.py"
DATA = b"a=1\n"
INDEX = INFO + "RECORD"


def packed(dirs=(), body=DATA, symlink=False):
    target = io.BytesIO()
    digest = base64.urlsafe_b64encode(hashlib.sha256(DATA).digest()).decode().rstrip("=")
    with zipfile.ZipFile(target, "w") as z:
        for name, data in dirs:
            z.writestr(name, data)
        item = zipfile.ZipInfo(FILE)
        if symlink:
            item.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(item, body)
        z.writestr(INDEX, f"{FILE},sha256={digest},{len(DATA)}\n{INDEX},,\n")
    return zipfile.ZipFile(target)


@pytest.mark.parametrize("entries", [[], [(INFO, b""), ("slatetide/", b"")]])
def test_optional_parent_directories(entries):
    with packed(entries) as z:
        members = payload_files(z)
        assert members == [FILE, INDEX]
        records(z, members)


@pytest.mark.parametrize("entries", [[("unused/", b"")], [(INFO, b"x")]])
def test_refuse_directory_anomalies(entries):
    with packed(entries) as z, pytest.raises(ValueError, match="directory"):
        payload_files(z)


def test_refuse_symlink_and_changed_bytes():
    with packed(symlink=True) as z, pytest.raises(ValueError, match="file type"):
        payload_files(z)
    with packed(body=b"a=2\n") as z, pytest.raises(ValueError, match="inconsistent RECORD"):
        records(z, payload_files(z))


def test_refuse_duplicates():
    with pytest.warns(UserWarning, match="Duplicate"):
        z = packed([(INFO, b""), (INFO, b"")])
    with z, pytest.raises(ValueError, match="duplicate"):
        payload_files(z)


@pytest.mark.parametrize(
    "target,tag,prefix",
    [
        ("macos-arm64", "macosx_11_0_arm64", b"\xcf\xfa\xed\xfe\x0c\0\0\x01"),
        ("macos-x64", "macosx_11_0_x86_64", b"\xcf\xfa\xed\xfe\x07\0\0\x01"),
        (
            "linux-x64",
            "manylinux2014_x86_64.manylinux_2_17_x86_64",
            b"\x7fELF\x02\x01" + b"\0" * 12 + b"\x3e\0",
        ),
        ("linux-arm64", "manylinux_2_17_aarch64", b"\x7fELF\x02\x01" + b"\0" * 12 + b"\xb7\0"),
        ("windows-x64", "win_amd64", b"MZ" + b"\0" * 58 + b"\x40\0\0\0PE\0\0d\x86"),
    ],
)
def test_release_targets(target, tag, prefix):
    data = prefix.ljust(100, b"\0")
    verify_machine(tag, data, target)
    with pytest.raises(ValueError, match="architecture"):
        verify_machine(tag, b"\0" * 100, target)
    with pytest.raises(ValueError, match="tag"):
        verify_machine("macosx_11_0_universal2", data, target)
    with pytest.raises(ValueError, match="tag"):
        verify_machine("manylinux_2_17_s390x." + tag, data, target)
