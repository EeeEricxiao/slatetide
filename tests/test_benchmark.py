import pytest

from tools.benchmark import ROOT, summarize, verify_study


def test_benchmark_evidence_and_guards():
    shared = ROOT / "shared"
    verify_study()
    lines = (shared / "trials.csv").read_text().splitlines()
    for invalid in (lines[:-1], lines + [lines[1]], lines[:1] + lines[2:]):
        with pytest.raises(ValueError, match="sample|cells"):
            summarize("\n".join(invalid))
    for index, value in [
        (4, "80"),
        (5, "0"),
        (6, "-1"),
        (7, "-10"),
        (8, "0"),
        (9, "nan"),
        (10, "1.0"),
    ]:
        fields = lines[2].split(",")
        fields[index] = value
        rows = lines.copy()
        rows[2] = ",".join(fields)
        with pytest.raises(ValueError, match="invalid"):
            summarize("\n".join(rows))
