import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from slatetide import solve
from slatetide.cli import main

DEMO = Path(__file__).parents[1] / "examples/posters.csv"
HEADER = "item,score1,score2,score3"
CSV = HEADER + "\nx,4,0,9\ny,0,-1,4\nz,3,8,2\n"


def test_repeated_poster_draws(capsys):
    arguments = ["solve", str(DEMO), "--draws", "20", "--seed", "83"]
    main(arguments)
    body = capsys.readouterr().out
    result = json.loads(body)
    assert result["slates"] == 120
    assert result["above_floor"] == 43
    assert result["ess_fraction"] == 0.25
    assert result["expected_sum"] == pytest.approx(235.2457216052)
    assert all(len(set(row["slate"])) == 3 for row in result["draws"])
    assert all(0 < row["probability"] < 1 for row in result["draws"])
    main(arguments)
    assert capsys.readouterr().out == body


def test_comparison_aligns_labels(capsys, tmp_path, monkeypatch):
    other = tmp_path / "alternate.csv"
    other.write_text(HEADER + "\nz,3,8,2\ny,0,-1,4\nx,4,0,9\n", encoding="utf-8-sig")
    source = io.StringIO(CSV)
    monkeypatch.setattr(sys, "stdin", source)
    main(["solve", "-", "--compare", str(other)])
    result = json.loads(capsys.readouterr().out)
    assert not source.closed
    assert result["comparison"]["input_score_gap"] == 0
    assert result["comparison"]["rms_interference_coefficient"] == 0
    other.write_text(HEADER + "\nz,90,2,0\ny,1,8,2\nx,-1,1,0\n", encoding="utf-8")
    source.seek(0)
    main(["solve", "-", "--compare", str(other)])
    contrast = json.loads(capsys.readouterr().out)["comparison"]
    assert contrast["input_score_gap"] > 1
    assert contrast["rms_interference_coefficient"] > 0
    assert all(0 <= v <= 1 for v in contrast["total_variation_per_slot"])


def test_lab_export_order_and_detection(capsys, tmp_path):
    x = np.random.default_rng(3).normal(size=(3, 8))
    p = solve(x, 7.25, floor=0.07)
    path = tmp_path / "export.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow((HEADER + ",prob1,prob2,prob3,appearance,budget,floor").split(","))
        for i in np.argsort(-p.marginals.sum(0)):
            writer.writerow(
                [i, *x[:, i], *p.marginals[:, i], p.marginals[:, i].sum(), 7.25, 0.07]
            )
    main(["solve", str(path), "--check"])
    output = json.loads(capsys.readouterr().out)
    assert output["max_probability_error"] < 1e-12
    assert output["budget"] == 7.25
    assert output["floor"] == 0.07
    assert [item["item"] for item in output["items"]] == list(map(str, range(8)))
    with pytest.raises(SystemExit, match="2"):
        main(["solve", str(path), "--floor", "0.5", "--check"])
    captured = capsys.readouterr()
    assert not captured.out
    assert "export mismatch" in captured.err


def test_unicode_and_literal_labels(capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(CSV.replace("x,", '"胡桃,木",')))
    main(["solve", "-", "--floor", "1"])
    result = json.loads(capsys.readouterr().out)
    assert result["items"][0]["item"] == "胡桃,木"
    assert result["above_floor"] == 0
    assert result["mode"] == "uniform"


@pytest.mark.parametrize(
    "text,keys,needle",
    [
        (CSV.replace("score3", "score2"), [], "headers"),
        (CSV.replace("x,", "z,"), [], "duplicate"),
        (CSV.replace("x,", ","), [], "empty"),
        (CSV.replace("x,4", "x,nan"), [], "finite"),
        (CSV.replace("x,4", "x,oops"), [], "numeric columns"),
        (HEADER, [], "32768"),
        (CSV + "bad,1,3", [], "field count"),
        (CSV + "bad,1,3,4,5", [], "field count"),
        (
            CSV.replace("score3", "score3,budget")
            .replace("4,0,9", "4,0,9,3")
            .replace("-1,4", "-1,4,4")
            .replace("8,2", "8,2,3"),
            [],
            "single budget",
        ),
        (CSV, ["--compare", "-"], "standard input"),
        (CSV, ["--compare", str(DEMO)], "labels"),
        (CSV, ["--draws", "-2"], "nonnegative"),
        (CSV, ["--check"], "numeric columns"),
        (CSV, ["--budget", "inf"], "invalid budget"),
        (CSV, ["--floor", "-0.01"], "invalid budget"),
    ],
)
def test_invalid_input(text, keys, needle, capsys, monkeypatch):
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    with pytest.raises(SystemExit, match="2"):
        main(["solve", "-", *keys])
    failure = capsys.readouterr()
    assert not failure.out
    assert needle in failure.err
