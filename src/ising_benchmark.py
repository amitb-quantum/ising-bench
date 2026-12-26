#!/usr/bin/env python3
"""
Ising-style learned-vs-memoryless comparative benchmark.

Two arms, same question ("does a learned model beat an independence-assuming
baseline?"), instantiated on the data each source genuinely contains:

  SIMULATED ARM  — true quantum error correction.
      NumPy samples depolarizing errors on a rotated surface code with perfect
      syndrome measurement, giving (syndrome, logical-flip) pairs. A small CNN
      decoder is compared on logical error rate with always guessing "no flip",
      a linear baseline, and (at distance 3) the exact optimal decoder.

  REAL ARM       — correlation structure (NOT decoding).
      Your quantum_central_db jobs hold raw measurement counts, not QEC
      syndromes. So here we test the non-Markovian thesis directly: does a
      learned joint model of the measured bitstring distribution capture
      bit-bit correlations that a factorized (independent-bit) model misses?
      Same learned-vs-memoryless philosophy, honestly matched to the data.

Sized for an RTX A1000 6GB (fp32). All GPU work fits comfortably.

Author: Quantum-Clarity LLC
"""

from __future__ import annotations
import os
import json
import glob
import sqlite3
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------- 
# CONFIG — change these here, nowhere else.
# -----------------------------------------------------------------------------
DB_PATH       = "/home/manager/quantum_central_db/quantum_data.db"
DATA_DIR      = "/home/manager/quantum_central_db"
RESULTS_DIR   = Path.home() / "ising-bench" / "results"
N_RECENT_JOBS = 50            # real arm: cap most-recent jobs pulled
SURFACE_DIST  = 3             # simulated arm: code distance (odd)
N_TRAIN       = 200_000       # simulated arm: training samples
N_TEST        = 200_000       # simulated arm: held-out samples
PHYS_ERROR    = 0.05          # simulated arm: depolarizing rate
SIM_EPOCHS    = 6             # simulated arm: passes over the training samples
SIM_BATCH     = 1024
SIM_REPEATS   = 3             # simulated arm: independent CNN trainings
EPOCHS        = 30            # real arm
SEED          = 1234

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cpu":
    torch.set_num_threads(1)  # these networks are so small that more threads run slower
torch.manual_seed(SEED)
np.random.seed(SEED)


# =============================================================================
# SIMULATED ARM — rotated surface code, code-capacity depolarizing noise
# =============================================================================
def rotated_surface_code(d: int):
    """Checks of the distance-d rotated surface code on d*d data qubits.

    Returns (x_checks, z_checks, logical_x, logical_z). Each check is
    ((row, col), qubits), where (row, col) is its place on a (d+1) x (d+1) grid.
    X and Z checks alternate like a chessboard. Only X checks sit on the top and
    bottom edges and only Z checks on the left and right edges.
    """
    if d < 3 or d % 2 == 0:
        raise ValueError("distance must be odd and at least 3")
    x_checks, z_checks = [], []
    for r in range(d + 1):
        for c in range(d + 1):
            qubits = [i * d + j for i in (r - 1, r) for j in (c - 1, c)
                      if 0 <= i < d and 0 <= j < d]
            is_x = (r + c) % 2 == 0
            on_top_or_bottom, on_side = r in (0, d), c in (0, d)
            if len(qubits) == 4 or (len(qubits) == 2 and (is_x if on_top_or_bottom else not is_x)):
                (x_checks if is_x else z_checks).append(((r, c), qubits))
    logical_x = [i * d for i in range(d)]  # left column
    logical_z = list(range(d))             # top row
    return x_checks, z_checks, logical_x, logical_z


def parity_matrix(supports, n: int) -> np.ndarray:
    m = np.zeros((len(supports), n), dtype=np.int64)
    for row, qubits in enumerate(supports):
        m[row, qubits] = 1
    return m


def measure(x_part, z_part, d: int):
    """Syndromes (X checks first, then Z checks) and the logical-Z flip.

    Z checks and logical Z see the X part of an error; X checks see the Z part.
    """
    x_checks, z_checks, _, logical_z = rotated_surface_code(d)
    hx = parity_matrix([q for _, q in x_checks], d * d)
    hz = parity_matrix([q for _, q in z_checks], d * d)
    syndromes = np.concatenate([z_part @ hx.T % 2, x_part @ hz.T % 2], axis=1)
    return syndromes, x_part[:, logical_z].sum(axis=1) % 2


def generate_surface_code_data(distance: int, n_samples: int, p_err: float, rng):
    """Sample depolarizing noise: each qubit gets X, Y or Z with probability p/3 each."""
    n = distance * distance
    pauli = np.where(rng.random((n_samples, n)) < p_err, rng.integers(1, 4, (n_samples, n)), 0)
    syndromes, labels = measure((pauli == 1) | (pauli == 2), (pauli == 2) | (pauli == 3), distance)
    return syndromes.astype(np.float32), labels.astype(np.float32)


def exact_optimum(p_err: float):
    """Optimal d=3 decoder from all 4**9 error patterns: (lookup table, exact LER)."""
    d, n = 3, 9
    pauli = np.arange(4 ** n)[:, None] // 4 ** np.arange(n) % 4
    weight = (pauli > 0).sum(axis=1)
    prob = (p_err / 3) ** weight * (1 - p_err) ** (n - weight)
    syndromes, flips = measure((pauli == 1) | (pauli == 2), (pauli == 2) | (pauli == 3), d)
    joint = np.zeros((2 ** (n - 1), 2))
    np.add.at(joint, (syndrome_index(syndromes), flips), prob)
    return joint.argmax(axis=1), float(joint.min(axis=1).sum())


def syndrome_index(syndromes) -> np.ndarray:
    return syndromes.astype(np.int64) @ (1 << np.arange(syndromes.shape[1]))


class CNNDecoder(nn.Module):
    """Small 2D CNN. X and Z checks are separate channels on the (d+1) x (d+1) check grid."""
    def __init__(self, d: int, width: int = 32):
        super().__init__()
        x_checks, z_checks, _, _ = rotated_surface_code(d)
        side = d + 1
        cells = [r * side + c for (r, c), _ in x_checks] + [side * side + r * side + c for (r, c), _ in z_checks]
        self.register_buffer("cells", torch.tensor(cells))
        self.side = side
        self.net = nn.Sequential(
            nn.Conv2d(2, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(width * side * side, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, syndromes):
        grid = syndromes.new_zeros(len(syndromes), 2 * self.side ** 2)
        grid[:, self.cells] = syndromes
        return self.net(grid.view(-1, 2, self.side, self.side)).squeeze(-1)


def train_cnn(X, y, d: int, seed: int) -> CNNDecoder:
    torch.manual_seed(seed)
    model = CNNDecoder(d).to(DEVICE)
    X, y = torch.tensor(X, device=DEVICE), torch.tensor(y, device=DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, SIM_EPOCHS)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(SIM_EPOCHS):
        for batch in torch.randperm(len(X), device=DEVICE).split(SIM_BATCH):
            opt.zero_grad()
            loss_fn(model(X[batch]), y[batch]).backward()
            opt.step()
        sched.step()
    return model.eval()


def linear_baseline(syndromes_train, labels_train, syndromes_test):
    """Logistic regression on the raw syndrome bits.

    A linear model cannot represent the parities that decoding needs, so this is
    a weak reference. It is not a stand-in for matching.
    """
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(syndromes_train, labels_train)
    return clf.predict(syndromes_test)


def run_simulated_arm():
    d, p = SURFACE_DIST, PHYS_ERROR
    print("\n" + "=" * 70)
    print(f"SIMULATED ARM — distance-{d} rotated surface code, p={p:.3f}")
    print("=" * 70)

    train_rng, test_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(SEED).spawn(2))
    Xtr, ytr = generate_surface_code_data(d, N_TRAIN, p, train_rng)
    Xte, yte = generate_surface_code_data(d, N_TEST, p, test_rng)

    def ler(pred):
        return float((np.asarray(pred) != yte).mean())

    result = {"distance": d, "phys_error": p, "n_train": N_TRAIN, "n_test": N_TEST,
              "always_no_flip_ler": ler(np.zeros_like(yte)),
              "linear_ler": ler(linear_baseline(Xtr, ytr, Xte))}
    if d == 3:
        table, result["exact_optimum"] = exact_optimum(p)
        result["optimal_decoder_ler"] = ler(table[syndrome_index(Xte)])

    result["cnn_ler"] = []
    for k in range(SIM_REPEATS):
        model = train_cnn(Xtr, ytr, d, SEED + k)
        with torch.no_grad():
            pred = torch.cat([model(b) > 0 for b in torch.tensor(Xte, device=DEVICE).split(65536)])
        result["cnn_ler"].append(ler(pred.cpu().numpy()))

    print(f"  always guess 'no flip'   LER {result['always_no_flip_ler']:.4f}")
    print(f"  linear baseline          LER {result['linear_ler']:.4f}")
    print(f"  CNN ({SIM_REPEATS} trainings)        LER {', '.join(f'{v:.4f}' for v in result['cnn_ler'])}")
    if d == 3:
        print(f"  optimal decoder          LER {result['optimal_decoder_ler']:.4f}  (exact {result['exact_optimum']:.4f})")
    return result


# =============================================================================
# REAL ARM — correlation structure from quantum_central_db
# =============================================================================
def load_recent_jobs(db_path: str, data_dir: str, n: int):
    """Read the N most-recent jobs directly from the JSON files on disk.

    NOTE: quantum_data.db is intentionally NOT used here — its job_ids are
    from a different batch than the files on disk and don't match. The JSON
    files carry 'completed_at' internally, so we sort on that and skip the DB.
    Jobs are grouped by qubit width (bitstring length); the largest same-width
    group is returned, since correlation analysis requires fixed width.
    """
    files = [f for f in glob.glob(os.path.join(data_dir, "job_*results_*.json"))
             if ":sec" not in f]

    # read each file's completed_at + counts, skipping unreadable/empty ones
    loaded = []
    for f in files:
        try:
            d = json.load(open(f))
        except Exception:
            continue
        counts = d.get("results", {}).get("counts", {})
        if not counts:
            continue
        ts = d.get("completed_at") or d.get("submitted_at") or ""
        loaded.append((ts, counts))

    if not loaded:
        return None, None

    # most-recent first, take N
    loaded.sort(key=lambda x: x[0], reverse=True)
    loaded = loaded[:n]

    # group by qubit width
    by_width = defaultdict(list)
    for _, counts in loaded:
        width = len(next(iter(counts)))
        by_width[width].append(counts)

    width = max(by_width, key=lambda w: len(by_width[w]))
    print(f"  files scanned: {len(files)}, usable: {len(loaded)}")
    print(f"  qubit-width groups: { {w: len(v) for w, v in by_width.items()} }")
    print(f"  using width={width} ({len(by_width[width])} jobs)")
    return by_width[width], width


def counts_to_samples(counts_list, width, max_samples=40000):
    """Expand count dicts into a (N, width) array of individual bit samples."""
    samples = []
    for counts in counts_list:
        for bitstring, n in counts.items():
            bits = np.array([int(b) for b in bitstring], dtype=np.float32)
            n = min(int(n), 2000)  # cap per-state to keep memory sane
            samples.append(np.tile(bits, (n, 1)))
    if not samples:
        return None
    X = np.vstack(samples)
    if len(X) > max_samples:
        idx = np.random.choice(len(X), max_samples, replace=False)
        X = X[idx]
    return X


def run_real_arm():
    print("\n" + "=" * 70)
    print(f"REAL ARM — bit-correlation structure, N={N_RECENT_JOBS} recent jobs")
    print("=" * 70)

    counts_list, width = load_recent_jobs(DB_PATH, DATA_DIR, N_RECENT_JOBS)
    if counts_list is None:
        print("  no usable count data found — skipping real arm")
        return None

    X = counts_to_samples(counts_list, width)
    if X is None or len(X) < 100:
        print("  insufficient samples — skipping real arm")
        return None
    print(f"  bit samples: {X.shape}")

    n_tr = int(0.8 * len(X))
    Xtr, Xte = X[:n_tr], X[n_tr:]

    # Task: predict bit 0 from bits 1..width-1.
    # A FACTORIZED (independent) model can only use the marginal of bit 0.
    # A LEARNED joint model exploits cross-bit correlations — exactly the
    # non-Markovian / spatial-correlation signal. If learned beats marginal,
    # the bits are correlated beyond independence.
    target_train, feat_train = Xtr[:, 0], Xtr[:, 1:]
    target_test, feat_test = Xte[:, 0], Xte[:, 1:]

    # memoryless / factorized baseline: predict the global marginal of bit 0
    marginal = target_train.mean()
    base_pred = np.full_like(target_test, float(marginal > 0.5))
    base_acc = float((base_pred == target_test).mean())

    # learned joint model
    model = nn.Sequential(
        nn.Linear(width - 1, 64), nn.ReLU(), nn.Linear(64, 1)
    ).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    ft = torch.tensor(feat_train, device=DEVICE)
    tt = torch.tensor(target_train, device=DEVICE)
    for ep in range(EPOCHS):
        opt.zero_grad()
        loss = loss_fn(model(ft).squeeze(-1), tt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (torch.sigmoid(model(torch.tensor(feat_test, device=DEVICE)).squeeze(-1)).cpu().numpy() > 0.5)
    learned_acc = float((pred == target_test).mean())

    print(f"  factorized (marginal) accuracy: {base_acc:.4f}")
    print(f"  learned (joint) accuracy:       {learned_acc:.4f}")
    print(f"  correlation signal (lift):      {learned_acc - base_acc:+.4f}")
    return {"baseline_acc": base_acc, "learned_acc": learned_acc, "width": width}


# =============================================================================
# REPORT
# =============================================================================
def plot_results(sim, real, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    if sim:
        bars = {"always\n'no flip'": sim["always_no_flip_ler"], "linear": sim["linear_ler"],
                "CNN\n(mean)": float(np.mean(sim["cnn_ler"]))}
        if "exact_optimum" in sim:
            bars["optimal\n(exact)"] = sim["exact_optimum"]
        axes[0].bar(list(bars), list(bars.values()),
                    color=["#8d99ae", "#e76f51", "#2a9d8f", "#264653"][:len(bars)])
        axes[0].set_ylabel("logical error rate (lower = better)")
        axes[0].set_title("Simulated arm — surface-code QEC")

    if real:
        axes[1].bar(["learned\n(joint)", "factorized\n(marginal)"],
                    [real["learned_acc"], real["baseline_acc"]],
                    color=["#2a9d8f", "#e76f51"])
        axes[1].set_ylabel("prediction accuracy (higher = better)")
        axes[1].set_title(f"Real arm — bit correlations (w={real['width']})")

    fig.tight_layout()
    path = out_dir / "figures" / "comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f"\n  figure saved: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sim", action="store_true")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    print(f"device: {DEVICE}  ({torch.cuda.get_device_name(0) if DEVICE.type=='cuda' else 'cpu'})")

    sim = None if args.skip_sim else run_simulated_arm()
    real = None if args.skip_real else run_real_arm()

    plot_results(sim, real, args.results_dir)

    # log the run
    log = args.results_dir / "logs" / "last_run.json"
    log.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"simulated": sim, "real": real}, open(log, "w"), indent=2)
    print(f"  metrics logged: {log}")


if __name__ == "__main__":
    main()
