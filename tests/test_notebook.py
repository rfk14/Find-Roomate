"""Runs the notebook's code in a scratch folder and checks it still matches the app and evaluate.py."""
import json
import shutil
from pathlib import Path

import matplotlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_runs_and_makes_the_same_test_pairs(tmp_path, monkeypatch):
    matplotlib.use("Agg")  # no windows
    for name in ["profiles1.csv", "real_students.csv", "training_data.csv"]:
        shutil.copy(ROOT / name, tmp_path / name)
    monkeypatch.chdir(tmp_path)

    cells = json.loads((ROOT / "data_demo.ipynb").read_text())["cells"]
    namespace = {}
    for cell in cells:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), namespace)

    # The held-out pairs the notebook makes are the ones evaluate.py and the app use.
    made = pd.read_csv(tmp_path / "blind_test_pairs.csv")
    committed = pd.read_csv(ROOT / "blind_test_pairs.csv")
    pd.testing.assert_frame_equal(made, committed)
    assert namespace["benchmark"]["Pearson r"].iloc[1] > 0.8
