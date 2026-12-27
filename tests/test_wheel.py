"""Exercise archives with and without auditwheel's directory entries."""

import base64
import hashlib
import io
import stat
import zipfile

import pytest

from tools.check_source import INFO, payload_files, records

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
