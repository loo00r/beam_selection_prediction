"""Canonical benchmark dataset and waveweaver-style spatial split loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

DEFAULT_CACHE_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "o1_tx3_rx1_ula32_1m_full.npz"
)
N_ANT = 32
N_BEAMS = 64


@dataclass(frozen=True)
class BenchmarkData:
    """Unified O1_28 (TX_3 -> RX_1, ULA 32x1 -> 64 DFT) arrays, spatial split, and core mask."""

    pos: np.ndarray           # (N, 2) float32
    bs_pos: np.ndarray        # (2,) float32
    los: np.ndarray           # (N,) int8
    h: np.ndarray             # (N, 32) complex64
    aod_az: np.ndarray        # (N,) float32
    gain_db: np.ndarray       # (N, 64) float32
    best: np.ndarray          # (N,) int16
    split: np.ndarray         # (N,) '<U5': 'train' | 'cal' | 'test'
    train_mask: np.ndarray    # (N,) bool
    cal_mask: np.ndarray      # (N,) bool
    test_mask: np.ndarray     # (N,) bool
    test_core_mask: np.ndarray  # (N,) bool: test users with dist to (train | cal) >= core_dist_m
    delta_train: float        # max |h| computed strictly on train_mask


def tile_split(pos: np.ndarray, tile_m: float = 30.0, seed: int = 0) -> np.ndarray:
    """Tile-disjoint 60/20/20 split (exact waveweaver/data.py logic, val renamed to cal)."""
    tx, ty = np.floor(pos[:, 0] / tile_m).astype(int), np.floor(pos[:, 1] / tile_m).astype(int)
    tiles = np.unique(np.stack([tx, ty], 1), axis=0)
    perm = np.random.default_rng(seed).permutation(len(tiles))
    lab = np.empty(len(tiles), dtype="<U5")
    lab[perm[: int(0.6 * len(tiles))]] = "train"
    lab[perm[int(0.6 * len(tiles)) : int(0.8 * len(tiles))]] = "cal"
    lab[perm[int(0.8 * len(tiles)) :]] = "test"
    index = {tuple(t): lab[i] for i, t in enumerate(tiles)}
    return np.array([index[(a, b)] for a, b in zip(tx, ty, strict=True)])


def random_split(n: int, seed: int = 0) -> np.ndarray:
    """Per-user random 60/20/20 split — control baseline to quantify neighbor leakage."""
    u = np.random.default_rng(seed).random(n)
    return np.where(u < 0.6, "train", np.where(u < 0.8, "cal", "test"))


def load_benchmark_data(
    cache_path: Path = DEFAULT_CACHE_PATH,
    *,
    split_mode: str = "tile",
    tile_m: float = 30.0,
    seed: int = 0,
    core_dist_m: float = 5.0,
) -> BenchmarkData:
    """Load cached O1_28 dataset and build canonical split, test_core mask, and delta_train."""
    if not Path(cache_path).exists():
        raise FileNotFoundError(f"Benchmark cache not found: {cache_path}")

    raw = dict(np.load(cache_path))
    pos = raw["pos"]
    if split_mode == "tile":
        split = tile_split(pos, tile_m=tile_m, seed=seed)
    elif split_mode == "random":
        split = random_split(len(pos), seed=seed)
    else:
        raise ValueError(f"Unknown split_mode '{split_mode}'. Expected 'tile' or 'random'.")

    train_mask = split == "train"
    cal_mask = split == "cal"
    test_mask = split == "test"

    seen_mask = train_mask | cal_mask
    d_te_seen, _ = cKDTree(pos[seen_mask]).query(pos[test_mask], k=1)
    test_core_mask = np.zeros(len(pos), dtype=bool)
    test_core_mask[test_mask] = d_te_seen >= core_dist_m

    delta_train = float(np.max(np.abs(raw["h"][train_mask])))
    return BenchmarkData(
        pos=pos,
        bs_pos=raw["bs_pos"],
        los=raw["los"],
        h=raw["h"],
        aod_az=raw["aod_az"],
        gain_db=raw["gain_db"],
        best=raw["best"],
        split=split,
        train_mask=train_mask,
        cal_mask=cal_mask,
        test_mask=test_mask,
        test_core_mask=test_core_mask,
        delta_train=delta_train,
    )
