"""Thin, Clean-Code loader for DeepMIMO v4 O1 scenarios (uses native DeepMIMO v4 API)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_SCENARIOS_DIR = Path("deepmimo_scenarios")
DEFAULT_ANTENNA_SHAPE = (32, 1)  # Canonical 32-element horizontal ULA along Y (waveweaver / RL / SAC standard)
DEFAULT_RX_NAMES = ("RX_1", "RX_2", "RX_3")


@dataclass(frozen=True)
class O1Dataset:
    """Narrowband MISO channel dataset for one base station across O1 user grids."""

    scenario: str
    bs_name: str
    tx_pos: np.ndarray            # (3,) float32
    rx_pos: np.ndarray            # (N, 3) float32
    los: np.ndarray               # (N,) int8: 1=LoS, 0=NLoS
    grid_id: np.ndarray           # (N,) int8: 0=RX_1, 1=RX_2, 2=RX_3
    channels: np.ndarray          # (N, M) complex64
    aod_az: np.ndarray            # (N,) float32 dominant path AoD azimuth (deg)
    aod_el: np.ndarray            # (N,) float32 dominant path AoD polar elevation (deg, 90=horizon)
    n_paths: np.ndarray           # (N,) int16 active propagation paths per user
    delay_spread_ns: np.ndarray   # (N,) float32 RMS delay spread (ns)
    bs_antenna_shape: tuple[int, int]
    target_spacing_m: float


def resolve_txrx_sets(
    scenario: str = "o1_28",
    scenarios_dir: Path = DEFAULT_SCENARIOS_DIR,
) -> dict[str, int]:
    """Map human-readable TX/RX set names (e.g. 'TX_3', 'RX_1') to DeepMIMO v4 set IDs."""
    params_path = Path(scenarios_dir) / scenario.lower() / "params.json"
    if not params_path.exists():
        raise FileNotFoundError(f"Scenario params.json not found: {params_path}")

    with params_path.open("r", encoding="utf-8") as f:
        params = json.load(f)

    return {cfg["name"]: int(cfg["id"]) for cfg in params["txrx_sets"].values()}


def _rms_delay_spread_ns(power_db: np.ndarray, delay_s: np.ndarray) -> np.ndarray:
    """Compute per-user power-weighted RMS delay spread in nanoseconds."""
    valid = ~np.isnan(power_db) & ~np.isnan(delay_s)
    p_lin = np.where(valid, 10.0 ** (np.where(valid, power_db, -300.0) / 10.0), 0.0)
    tau_ns = np.where(valid, delay_s * 1e9, 0.0)
    p_sum = np.sum(p_lin, axis=1) + 1e-30
    tau_mean = np.sum(p_lin * tau_ns, axis=1) / p_sum
    var = np.sum(p_lin * (tau_ns - tau_mean[:, None]) ** 2, axis=1) / p_sum
    return np.sqrt(np.maximum(var, 0.0)).astype(np.float32)


def make_channel_params(
    bs_antenna_shape: tuple[int, int] = DEFAULT_ANTENNA_SHAPE,
    num_paths: int = 15,
    bandwidth_hz: float = 50e6,
):
    """Build standard DeepMIMO v4 ChannelParameters for narrowband MISO."""
    import deepmimo as dm

    ch_params = dm.ChannelParameters()
    ch_params.bs_antenna.shape = np.array(bs_antenna_shape, dtype=int)
    ch_params.ue_antenna.shape = np.array([1, 1], dtype=int)
    ch_params.num_paths = num_paths
    ch_params.ofdm.bandwidth = bandwidth_hz
    ch_params.ofdm.subcarriers = 512
    ch_params.ofdm.selected_subcarriers = np.array([0])
    return ch_params


def load_o1_scenario(
    scenario: str = "o1_28",
    bs_name: str = "TX_3",
    rx_names: tuple[str, ...] = DEFAULT_RX_NAMES,
    target_spacing_m: float = 1.0,
    bs_antenna_shape: tuple[int, int] = DEFAULT_ANTENNA_SHAPE,
    num_paths: int = 15,
    bandwidth_hz: float = 50e6,
    scenarios_dir: Path = DEFAULT_SCENARIOS_DIR,
) -> O1Dataset:
    """Load one BS and selected RX grids from DeepMIMO v4 at uniform physical spacing."""
    import deepmimo as dm

    scen = scenario.lower()
    dm.config("scenarios_folder", str(Path(scenarios_dir).resolve()))
    name_to_id = resolve_txrx_sets(scen, scenarios_dir=scenarios_dir)
    if bs_name not in name_to_id:
        raise KeyError(f"Unknown BS '{bs_name}'. Available: {sorted(name_to_id)}")
    tx_id = name_to_id[bs_name]
    ch_params = make_channel_params(bs_antenna_shape, num_paths, bandwidth_hz)

    n_ant = int(bs_antenna_shape[0] * bs_antenna_shape[1])
    rx_pos_l, los_l, grid_l, ch_l, az_l, el_l, np_l, ds_l = [], [], [], [], [], [], [], []
    tx_pos: np.ndarray | None = None

    for g_idx, rx_name in enumerate(rx_names):
        ds = dm.load(scen, tx_sets=[tx_id], rx_sets=[name_to_id[rx_name]])
        if tx_pos is None:
            tx_pos = np.asarray(ds.tx_pos[0], dtype=np.float32)

        steps = [max(1, round(target_spacing_m / float(s))) for s in np.asarray(ds.grid_spacing)[:2]]
        ds_sub = ds.trim(idxs=ds.get_idxs("uniform", steps=steps))

        active = np.asarray(ds_sub.los, dtype=np.int8) >= 0
        if not np.any(active):
            continue

        ds_act = ds_sub.trim(idxs=np.flatnonzero(active))
        h = np.asarray(ds_act.compute_channels(ch_params)).reshape(-1, n_ant)
        nonzero = np.linalg.norm(h, axis=1) > 0
        if not np.any(nonzero):
            continue

        rx_pos_l.append(np.asarray(ds_act.rx_pos, dtype=np.float32)[nonzero])
        los_l.append(np.asarray(ds_act.los, dtype=np.int8)[nonzero])
        grid_l.append(np.full(int(nonzero.sum()), g_idx, dtype=np.int8))
        ch_l.append(h[nonzero].astype(np.complex64))
        az_l.append(np.asarray(ds_act.aod_az[:, 0], dtype=np.float32)[nonzero])
        el_l.append(np.asarray(ds_act.aod_el[:, 0], dtype=np.float32)[nonzero])
        np_l.append(np.asarray(ds_act.n_paths, dtype=np.int16)[nonzero])
        ds_l.append(_rms_delay_spread_ns(np.asarray(ds_act.power), np.asarray(ds_act.delay))[nonzero])

    if tx_pos is None or not ch_l:
        raise RuntimeError(f"No active users found for {scen} / {bs_name} / {rx_names}")

    return O1Dataset(
        scenario=scen,
        bs_name=bs_name,
        tx_pos=tx_pos,
        rx_pos=np.concatenate(rx_pos_l, axis=0),
        los=np.concatenate(los_l, axis=0),
        grid_id=np.concatenate(grid_l, axis=0),
        channels=np.concatenate(ch_l, axis=0),
        aod_az=np.concatenate(az_l, axis=0),
        aod_el=np.concatenate(el_l, axis=0),
        n_paths=np.concatenate(np_l, axis=0),
        delay_spread_ns=np.concatenate(ds_l, axis=0),
        bs_antenna_shape=bs_antenna_shape,
        target_spacing_m=target_spacing_m,
    )
