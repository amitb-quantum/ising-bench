"""Checks that the simulated arm decodes a real surface code. Run: python -m pytest tests"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import ising_benchmark as ib


def gf2_rank(m):
    m, rank = m.copy() % 2, 0
    for col in range(m.shape[1]):
        rows = np.flatnonzero(m[rank:, col]) + rank
        if len(rows):
            m[[rank, rows[0]]] = m[[rows[0], rank]]
            others = np.flatnonzero(m[:, col])
            m[others[others != rank]] ^= m[rank]
            rank += 1
            if rank == len(m):
                break
    return rank


def matrices(d):
    x, z, lx, lz = ib.rotated_surface_code(d)
    n = d * d
    return (ib.parity_matrix([q for _, q in x], n), ib.parity_matrix([q for _, q in z], n),
            ib.parity_matrix([lx], n), ib.parity_matrix([lz], n))


@pytest.mark.parametrize("d", [3, 5, 7])
def test_is_a_valid_code_with_one_logical_qubit(d):
    hx, hz, lx, lz = matrices(d)
    assert len(hx) == len(hz) == (d * d - 1) // 2
    assert not (hx @ hz.T % 2).any()                              # checks commute
    assert not (hx @ lz.T % 2).any() and not (hz @ lx.T % 2).any()  # logicals commute with checks
    assert (lx @ lz.T % 2).item() == 1                            # and anticommute with each other
    assert gf2_rank(hx) + gf2_rank(hz) == d * d - 1               # leaves exactly one logical qubit


@pytest.mark.parametrize("d", [3, 5])
def test_distance(d):
    hx, hz, lx, lz = matrices(d)
    for checks, logical in ((hz, lz), (hx, lx)):
        for w in range(1, d + 1):
            errors = np.zeros((0, d * d), int) if w == 0 else np.array(
                [np.isin(np.arange(d * d), c) for c in combinations(range(d * d), w)], int)
            undetected = errors[~(errors @ checks.T % 2).any(axis=1)]
            found = bool((undetected @ logical.T % 2).any())
            assert found == (w == d)


def test_exact_optimum():
    table, best = ib.exact_optimum(0.05)
    # Using Z checks only, the known d=3 value is 0.0175292 (X-flip rate 2p/3).
    # X checks add information through Y errors, so the full optimum is lower.
    assert 0.0 < best < 0.0175292
    X, y = ib.generate_surface_code_data(3, 300_000, 0.05, np.random.default_rng(5))
    got = (table[ib.syndrome_index(X)] != y).mean()
    assert abs(got - best) < 4 * (best / 300_000) ** 0.5


def test_cnn_learns_something(monkeypatch):
    """The earlier version trained to exactly the always-guess-no error rate."""
    monkeypatch.setattr(ib, "SIM_EPOCHS", 5)
    X, y = ib.generate_surface_code_data(3, 60_000, 0.05, np.random.default_rng(6))
    model = ib.train_cnn(X[:40_000], y[:40_000], 3, seed=0)
    pred = (model(ib.torch.tensor(X[40_000:], device=ib.DEVICE)) > 0).cpu().numpy()
    assert (pred != y[40_000:]).mean() < 0.35 * y[40_000:].mean()
