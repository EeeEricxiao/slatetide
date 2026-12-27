import json
import shutil

import pytest

from experiments.fetch import ROOT
from experiments.report import load
from tools.parameters import models

STUDY = ROOT / "study"


@pytest.mark.parametrize("edit", ["archive", "revision", "log"])
def test_drift_in_frozen_selection_or_parameters_is_detected(tmp_path, edit):
    shutil.copytree(STUDY / "weights", tmp_path / "weights")
    selection = tmp_path / "selection.json"
    shutil.copyfile(STUDY / "selection.json", selection)
    record = json.loads(selection.read_bytes())
    if edit == "archive":
        # Appended bytes need not disturb NumPy decoding.
        with (tmp_path / "weights/all.npz").open("ab") as f:
            f.write(b"x")
    else:
        if edit == "revision":
            record["source"] = "changed"
        else:
            record["seeds"][0] += 1
        selection.write_text(json.dumps(record), encoding="utf-8")
    if edit != "log":
        with pytest.raises(ValueError, match="parameter lock"):
            models(tmp_path)
    with pytest.raises(ValueError, match="lock"):
        load(STUDY / "results", tmp_path)
