from __future__ import annotations

import hashlib
import io
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_array_equal

from experiments import data, fetch
from experiments.data import DAY, TRAIN_END, VAL_END, Events, _microseconds


def events(t, profile, pos, items=None):
    n = len(t)
    return Events(
        1000 * np.asarray(t, np.int64),
        np.arange(n, dtype=np.int32) % 3,
        np.asarray(profile, np.int32),
        np.asarray(pos, np.int8),
        np.asarray(items if items is not None else pos, np.int16),
        np.arange(n, dtype=np.int8) % 2,
    )


def test_linkage_keeps_only_complete_components():
    log = events(
        [0, 2, 4, 5, 8, 10, 16, 17, 18, 19, 41, 42, 43, 61, 62, 63],
        [1, 2, 2, 1, 2, 1, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5],
        [1, 2, 1, 0, 0, 2, 0, 1, 1, 2, 1, 0, 2, 0, 0, 2],
        [2, 2, 1, 0, 0, 1, 0, 1, 2, 3, 1, 1, 0, 2, 3, 4],
    )
    expected = [[3, 0, 5], [4, 2, 1]]
    assert_array_equal(log.grouped(5), expected)
    assert_array_equal(log.grouped(4), expected[1:])
    log.y.fill(1)
    assert_array_equal(log.grouped(5), expected)
    assert log.interval(0, 0).grouped(5).shape == (0, 3)
    assert log.grouped(0).shape == (0, 3)
    with pytest.raises(ValueError):
        log.grouped(-1)


def test_chronological_boundaries_and_aggregation():
    assert _microseconds("2019-11-24 00:00:00.000001+00:00") == 1
    assert _microseconds("2019-11-27 23:50:00+00:00") == TRAIN_END
    assert _microseconds("2019-11-28 23:50:00+00:00") == VAL_END
    with pytest.raises(ValueError):
        _microseconds("2019-11-24 00:00:00")
    log = events([1, 2, 2, 3, 5], [0] * 5, [1, 0, 1, 2, 0])
    piece = log.interval(2000, 5000)
    assert_array_equal(piece.us, [2000, 2000, 3000])
    counts = piece.counts(4, 3)
    assert counts.shape == (2, 4, 3, 3)
    assert_array_equal(counts.sum(axis=(1, 2, 3)), [3, 2])
    assert_array_equal(counts[:, 0, 2, 2], [1, 1])


def test_split_stops_before_future_and_handles_unknown_fields(tmp_path, monkeypatch):
    path = tmp_path / "test.csv"
    days = (
        "24 00:00:00",
        "26 13:02:00",
        "27 23:50:00",
        "28 10:00:00",
        "28 23:50:00",
        "29 00:00:00",
        "29 00:00:00.001",
        "29 00:00:00.002",
    )
    with path.open("w", encoding="ascii") as f:
        print(data._header(4), file=f)
        for i, stamp in enumerate(days):
            field = "known" if i < 2 else "unknown"
            print(
                f"{i},2019-11-{stamp}+00:00,{i % 3},{1 + i % 3},{i % 2},0.25,{field},b,c,d,0,0,0,0",
                file=f,
            )
    monkeypatch.setitem(data.ROWS, "test", len(days))
    monkeypatch.setitem(data.ITEMS, "test", 4)
    monkeypatch.setattr(data, "checked", lambda *_: path)
    dev = data.read(tmp_path, "test")
    assert len(dev.events) == 4
    assert_array_equal(dev.features, [[1, 1, 1, 1], [0, 1, 1, 1]])
    train = data.aggregate(dev, "test")
    assert_array_equal(train.train.sum(axis=(1, 2, 3)), [2, 1])
    assert_array_equal(train.validation.sum(axis=(1, 2, 3)), [1, 1])
    full = data.read(tmp_path, "test", test=True)
    test = full.events.interval(5 * DAY, 7 * DAY)
    assert_array_equal(test.grouped(10), [[1, 2, 0]])


def test_digest_and_download_resume(tmp_path, monkeypatch):
    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Range": "bytes 2-5/6"}

    def open_range(req, timeout):
        assert timeout > 0 and req.get_header("Range") == "bytes=2-"
        return Response(b"cdef")

    file = tmp_path / "x.part"
    file.write_bytes(b"ab")
    monkeypatch.setattr(
        fetch.urllib,
        "request",
        SimpleNamespace(
            Request=fetch.urllib.request.Request,
            urlopen=open_range,
        ),
    )
    url = "https://example.org/sample"
    Response.headers = {"Content-Range": "bytes 1-4/6"}
    with pytest.raises(ValueError, match="range"):
        fetch.transfer(url, file, 6)
    Response.headers = {"Content-Range": "bytes 2-5/6"}
    fetch.transfer(url, file, 6)
    assert file.read_bytes() == b"abcdef"
    spec = {"bytes": 6, "sha256": hashlib.sha256(b"abcdef").hexdigest()}
    fetch.verify(file, spec)
    file.write_bytes(b"abcdxy")
    with pytest.raises(ValueError, match="digest"):
        fetch.verify(file, spec)
