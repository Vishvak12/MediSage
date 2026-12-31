import json
from pathlib import Path

import numpy as np

from forest_check import add_extra, split

DATA = Path(__file__).parent / "data"


def test_split_never_puts_one_symptom_set_in_both_halves():
    X = np.random.default_rng(0).integers(0, 2, (500, 4))  # 16 possible sets, so many repeats
    for seed in range(3):
        tr, te = split(X, seed)
        assert len(te) and len(tr) and not {tuple(r) for r in X[tr]} & {tuple(r) for r in X[te]}


def test_every_note_flag_is_a_kaggle_column():
    cols = set(json.loads((DATA / "kaggle_columns.json").read_text()))
    flags = json.loads((DATA / "note_flags.json").read_text())
    assert len(flags) == 10 and all(f in cols for fl in flags.values() for f in fl)


def test_extra_symptom_is_never_on_the_disease_list():
    lists = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 1]], bool)
    d = np.array([0, 1] * 200)
    X = lists[d].astype(np.int8)
    out = add_extra(X, d, lists, np.random.default_rng(0))
    new = out - X
    assert (new.sum(1) == 1).all() and not (new.astype(bool) & lists[d]).any()
