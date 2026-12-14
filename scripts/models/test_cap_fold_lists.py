"""Smoke test: stratified cap_fold_lists must not collapse to class-sorted prefix."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_crnn_physics_loco import CLASS_NAMES, cap_fold_lists  # noqa: E402


def _counts(labels: list[int]) -> dict[int, int]:
    return {int(k): int(v) for k, v in Counter(labels).items()}


def test_no_prefix_collapse_valid():
    # Mimic class-sorted CSV: all Plunging then Spilling then Surging
    n_p, n_sp, n_su = 425, 582, 282
    folders = [f"p{i}" for i in range(n_p)] + [f"sp{i}" for i in range(n_sp)] + [f"su{i}" for i in range(n_su)]
    labels = [0] * n_p + [1] * n_sp + [2] * n_su
    rng = np.random.default_rng(42)
    capped_f, capped_y = cap_fold_lists(folders, labels, 256, rng)
    assert len(capped_f) == 256
    c = _counts(capped_y)
    # Naive [:256] would be 256/0/0; stratified must keep all three classes.
    assert set(c) == {0, 1, 2}, f"expected 3 classes, got {c}"
    assert c[0] < 200 and c[1] > 50 and c[2] > 20, f"unbalanced collapse? {c}"
    print(f"OK valid-like cap: P/Sp/Su={c.get(0,0)}/{c.get(1,0)}/{c.get(2,0)} (names={CLASS_NAMES})")


def test_train_not_oakisland_prefix():
    # Two cameras concatenated oakisland-then-other; oakisland first 2558 all Plunging-heavy
    oak = ([f"oak{i}" for i in range(2558)], [0] * 1142 + [1] * 528 + [2] * 888)
    other = ([f"oth{i}" for i in range(2000)], [0] * 700 + [1] * 700 + [2] * 600)
    folders = oak[0] + other[0]
    labels = oak[1] + other[1]
    rng = np.random.default_rng(7)
    capped_f, capped_y = cap_fold_lists(folders, labels, 2048, rng)
    assert len(capped_f) == 2048
    n_oak = sum(1 for f in capped_f if f.startswith("oak"))
    n_oth = sum(1 for f in capped_f if f.startswith("oth"))
    # Naive [:2048] => 2048 oak / 0 other
    assert n_oth > 100, f"expected multi-cam mix, got oak={n_oak} oth={n_oth}"
    c = _counts(capped_y)
    assert len(c) == 3, f"train classes {c}"
    print(f"OK train-like cap: oak={n_oak} oth={n_oth} P/Sp/Su={c.get(0,0)}/{c.get(1,0)}/{c.get(2,0)}")


def test_noop_when_under_cap():
    folders = ["a", "b", "c"]
    labels = [0, 1, 2]
    out_f, out_y = cap_fold_lists(folders, labels, 256, np.random.default_rng(0))
    assert out_f == folders and out_y == labels
    print("OK noop under cap")


if __name__ == "__main__":
    test_no_prefix_collapse_valid()
    test_train_not_oakisland_prefix()
    test_noop_when_under_cap()
    print("ALL PASS")
