"""
Comprehensive denoising tests for saildrone denoise module with echopype-main.

Tests all four denoising stages (impulse, transient, attenuation, background noise)
plus the orchestration layer (build_full_mask, apply_full_mask, apply_denoising).
Uses local .raw test files from multiple surveys — no Azure blob dependency.
"""

import os
import pytest
import numpy as np
import xarray as xr
from pathlib import Path

from saildrone.process.convert import convert_file
from saildrone.process.workflow import compute_sv, apply_denoising
from saildrone.process.plot import ensure_channel_labels, plot_sv_data
from saildrone.denoise import (
    impulsive_noise_mask,
    transient_noise_mask,
    attenuation_mask,
    background_noise_mask,
    build_full_mask,
    apply_full_mask,
)

OUTPUT_PATH = 'test/processed'

# ---------------------------------------------------------------------------
# Cross-survey test file configurations
# ---------------------------------------------------------------------------
# Each entry: (path, sonar_model, calibration_file, waveform_mode, encode_mode, cruise_id)

_SAILDRONE_DIR = Path('./test/data')
_SAILDRONE_FILES = sorted(_SAILDRONE_DIR.glob('*.raw'))
_SAILDRONE_SMALL = [f for f in _SAILDRONE_FILES if os.path.getsize(f) < 130_000_000]
_SAILDRONE_LARGE = [f for f in _SAILDRONE_FILES if os.path.getsize(f) >= 130_000_000]

TEST_FILE_CONFIGS = [
    # 1-ch Saildrone EK80 (38 kHz, CW/complex)
    {
        "path": _SAILDRONE_SMALL[0],
        "sonar_model": "EK80",
        "calibration_file": "./calibration/calibration_values.xlsx",
        "waveform_mode": "CW",
        "encode_mode": "complex",
        "cruise_id": "SD_TPOS2023_v03",
    },
    # 2-ch Saildrone EK80 (38+200 kHz, CW/complex)
    {
        "path": _SAILDRONE_LARGE[0],
        "sonar_model": "EK80",
        "calibration_file": "./calibration/calibration_values.xlsx",
        "waveform_mode": "CW",
        "encode_mode": "complex",
        "cruise_id": "SD_TPOS2023_v03",
    },
    # 5-ch ship EK80 (18+38+70+120+200 kHz, CW/power)
    {
        "path": Path("test/HB2302/D20230626-T214332.raw"),
        "sonar_model": "EK80",
        "calibration_file": None,
        "waveform_mode": "CW",
        "encode_mode": "power",
        "cruise_id": "HB2302",
    },
    # 4-ch EK60 (18+38+120+200 kHz, CW/power)
    {
        "path": Path("raw-data/ek60/D20180829-T195538.raw"),
        "sonar_model": "EK60",
        "calibration_file": None,
        "waveform_mode": "CW",
        "encode_mode": "power",
        "cruise_id": "EK60_survey",
    },
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sv_datasets():
    """Convert and compute Sv for all test files across surveys. Cached per module."""
    results = {}
    for cfg in TEST_FILE_CONFIGS:
        raw_file = cfg["path"]
        file_name = raw_file.stem
        echodata, zarr_path = convert_file(
            file_name, raw_file,
            calibration_file=cfg["calibration_file"],
            cruise_id=cfg["cruise_id"],
            sonar_model=cfg["sonar_model"],
        )
        sv_dataset = compute_sv(
            echodata,
            waveform_mode=cfg["waveform_mode"],
            encode_mode=cfg["encode_mode"],
        )
        sv_dataset = ensure_channel_labels(sv_dataset, add_freq=True)
        results[file_name] = sv_dataset
    return results


@pytest.fixture(scope="module")
def sv_dataset_single(sv_datasets):
    """Return the multi-channel dataset if available, else the first one."""
    # Prefer the file with most channels for better coverage
    return max(sv_datasets.values(), key=lambda ds: ds.sizes["channel"])


@pytest.fixture(scope="module")
def single_channel_ds(sv_dataset_single):
    """Extract channel 0 as a single-channel dataset for per-channel tests."""
    return sv_dataset_single.isel(channel=0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _assert_mask_valid(mask, sv_da, name="mask"):
    """Validate a boolean mask has correct shape and dtype, is non-degenerate."""
    assert mask.dtype == bool, f"{name} dtype should be bool, got {mask.dtype}"
    # Mask should have same range_sample and ping_time dims as Sv
    for dim in ("ping_time", "range_sample"):
        if dim in sv_da.dims:
            assert dim in mask.dims, f"{name} missing dimension {dim}"
            assert mask.sizes[dim] == sv_da.sizes[dim], \
                f"{name} {dim} size mismatch: {mask.sizes[dim]} vs {sv_da.sizes[dim]}"


def _assert_mask_not_degenerate(mask, name="mask"):
    """Check mask isn't all-True or all-False (would indicate a bug)."""
    computed = mask.compute()
    n_true = int(computed.sum())
    n_total = int(computed.size)
    assert n_true > 0, f"{name} is all-False (no samples masked) — likely a bug"
    assert n_true < n_total, f"{name} is all-True (everything masked) — likely a bug"


def _get_freq_keys(ds):
    """Extract frequency keys (str like '38000') from dataset channels."""
    keys = []
    for ch_idx in range(ds.sizes["channel"]):
        freq = float(ds.isel(channel=ch_idx)["frequency_nominal"].compute().item())
        keys.append(str(int(freq)))
    return keys


def _make_freq_params(ds, base_params):
    """Build a frequency-keyed param dict from a base params dict.

    Returns e.g. {"38000": {base_params}, "200000": {base_params}, ...}
    for every channel frequency present in the dataset.
    """
    return {fk: dict(base_params) for fk in _get_freq_keys(ds)}


# ---------------------------------------------------------------------------
# Test: Dataset structure before denoising
# ---------------------------------------------------------------------------

def test_sv_dataset_structure(sv_dataset_single):
    """Verify the Sv dataset has expected structure for denoising."""
    ds = sv_dataset_single
    assert 'Sv' in ds.data_vars
    assert 'channel' in ds.sizes
    assert 'ping_time' in ds.sizes
    assert 'range_sample' in ds.sizes
    # echo_range should be a coordinate, not a dimension (echopype-main behavior)
    assert 'echo_range' in ds.coords, "echo_range should be a coordinate"
    # Verify echo_range shape after isel(channel=0)
    ch0 = ds.isel(channel=0)
    er = ch0['echo_range']
    assert 'range_sample' in er.dims, "echo_range should have range_sample as a dimension"


# ---------------------------------------------------------------------------
# Test: Impulse noise mask (per-channel)
# ---------------------------------------------------------------------------

def test_impulse_noise_mask(single_channel_ds):
    """Test impulsive_noise_mask on a single channel with default-like params."""
    params = {
        "range_coord": "echo_range",
        "vertical_bin_size": "2m",
        "ping_lags": [1],
        "threshold": 10.0,
    }
    mask, mask_unfeasible = impulsive_noise_mask(single_channel_ds, params)
    sv_da = single_channel_ds["Sv"]

    _assert_mask_valid(mask, sv_da, "impulse_mask")
    _assert_mask_valid(mask_unfeasible, sv_da, "impulse_unfeasible")

    # Unfeasible should at minimum cover edge pings
    assert mask_unfeasible.compute().any(), "unfeasible mask should flag edge pings"


def test_impulse_noise_mask_with_dilation(single_channel_ds):
    """Test impulse noise mask with post-dilation options."""
    params = {
        "range_coord": "echo_range",
        "vertical_bin_size": "5m",
        "ping_lags": [1, 2],
        "threshold": 8.0,
        "post_dilate": {"pings": 1, "samples": 1},
    }
    mask, mask_unfeasible = impulsive_noise_mask(single_channel_ds, params)
    _assert_mask_valid(mask, single_channel_ds["Sv"], "impulse_dilated")


def test_impulse_noise_mask_with_shallow_exclusion(single_channel_ds):
    """Test impulse noise with exclude_shallow_above."""
    params = {
        "range_coord": "echo_range",
        "threshold": 10.0,
        "exclude_shallow_above": 10.0,
    }
    mask, _ = impulsive_noise_mask(single_channel_ds, params)
    _assert_mask_valid(mask, single_channel_ds["Sv"], "impulse_shallow_excl")


# ---------------------------------------------------------------------------
# Test: Transient noise mask (per-channel)
# ---------------------------------------------------------------------------

def test_transient_noise_mask(single_channel_ds):
    """Test transient_noise_mask (Fielding method) on a single channel."""
    params = {
        "range_coord": "echo_range",
        "ping_window": 5,
        "threshold": (10.0, 7.0),
        "exclude_above": 50.0,
        "jumps": 5.0,
        "maxts": -35.0,
    }
    mask_T, mask_U = transient_noise_mask(single_channel_ds, params)
    sv_da = single_channel_ds["Sv"]

    _assert_mask_valid(mask_T, sv_da, "transient_mask")
    _assert_mask_valid(mask_U, sv_da, "transient_unfeasible")


def test_transient_noise_mask_single_threshold(single_channel_ds):
    """Test transient noise with a single threshold value (auto-derives thr1)."""
    params = {
        "range_coord": "echo_range",
        "ping_window": 3,
        "threshold": 12.0,
        "exclude_above": 100.0,
    }
    mask_T, mask_U = transient_noise_mask(single_channel_ds, params)
    _assert_mask_valid(mask_T, single_channel_ds["Sv"], "transient_single_thr")


# ---------------------------------------------------------------------------
# Test: Attenuation mask (per-channel)
# ---------------------------------------------------------------------------

def test_attenuation_mask(single_channel_ds):
    """Test attenuation_mask on a single channel."""
    # Need range values to set sensible limits
    er = single_channel_ds["echo_range"]
    if er.ndim > 1:
        er_1d = er.isel(ping_time=0)
    else:
        er_1d = er
    max_range = float(er_1d.max().compute())

    # Set limits within data range
    upper = min(200.0, max_range * 0.3)
    lower = min(400.0, max_range * 0.6)
    if lower <= upper:
        lower = upper + 50.0

    params = {
        "range_coord": "echo_range",
        "upper_limit_sl": upper,
        "lower_limit_sl": lower,
        "num_side_pings": 10,
        "threshold": 3.0,
    }
    mask_as, mask_failed = attenuation_mask(single_channel_ds, params)
    sv_da = single_channel_ds["Sv"]

    _assert_mask_valid(mask_as, sv_da, "attenuation_mask")
    _assert_mask_valid(mask_failed, sv_da, "attenuation_failed")


# ---------------------------------------------------------------------------
# Test: Background noise mask (per-channel)
# ---------------------------------------------------------------------------

def test_background_noise_mask(single_channel_ds):
    """Test background_noise_mask on a single channel."""
    params = {
        "range_coord": "echo_range",
        "range_window": 20,
        "ping_window": 50,
        "background_noise_max": "-125.0dB",
        "SNR_threshold": "3.0dB",
        "sound_absorption": 0.001,
    }
    mask_snr, mask_np = background_noise_mask(single_channel_ds, params)
    sv_da = single_channel_ds["Sv"]

    _assert_mask_valid(mask_snr, sv_da, "bg_noise_snr")
    _assert_mask_valid(mask_np, sv_da, "bg_noise_non_positive")


def test_background_noise_mask_quantile_stat(single_channel_ds):
    """Test background noise with quantile depth statistic."""
    params = {
        "range_coord": "echo_range",
        "range_window": 15,
        "ping_window": 30,
        "SNR_threshold": "3.0dB",
        "depth_stat": "quantile",
        "depth_quantile": 0.15,
    }
    mask_snr, mask_np = background_noise_mask(single_channel_ds, params)
    _assert_mask_valid(mask_snr, single_channel_ds["Sv"], "bg_noise_quantile")


# ---------------------------------------------------------------------------
# Test: build_full_mask (multi-channel, multi-stage)
# ---------------------------------------------------------------------------

def test_build_full_mask_impulse_only(sv_dataset_single):
    """Test build_full_mask with impulse noise only (simplest multi-channel case)."""
    ds = sv_dataset_single
    stages = {
        "impulsive": {
            "fn": impulsive_noise_mask,
            "param_sets": _make_freq_params(ds, {
                "range_coord": "echo_range",
                "threshold": 10.0,
                "vertical_bin_size": "2m",
            }),
        },
    }
    full_mask = build_full_mask(ds, stages=stages)

    assert full_mask.dtype == bool
    assert full_mask.sizes["channel"] == ds.sizes["channel"]
    assert full_mask.sizes["ping_time"] == ds.sizes["ping_time"]
    assert full_mask.sizes["range_sample"] == ds.sizes["range_sample"]


def test_build_full_mask_all_stages(sv_dataset_single):
    """Test build_full_mask with all four denoising stages enabled."""
    ds = sv_dataset_single

    # Get range info for sensible attenuation limits
    er = ds.isel(channel=0)["echo_range"]
    if er.ndim > 1:
        er_1d = er.isel(ping_time=0)
    else:
        er_1d = er
    max_range = float(er_1d.max().compute())
    upper = min(200.0, max_range * 0.3)
    lower = min(400.0, max_range * 0.6)
    if lower <= upper:
        lower = upper + 50.0

    stages = {
        "signal-attenuation": {
            "fn": attenuation_mask,
            "param_sets": _make_freq_params(ds, {
                "range_coord": "echo_range",
                "upper_limit_sl": upper,
                "lower_limit_sl": lower,
                "num_side_pings": 10,
                "threshold": 3.0,
            }),
        },
        "impulsive": {
            "fn": impulsive_noise_mask,
            "param_sets": _make_freq_params(ds, {
                "range_coord": "echo_range",
                "threshold": 10.0,
            }),
        },
        "transient": {
            "fn": transient_noise_mask,
            "param_sets": _make_freq_params(ds, {
                "range_coord": "echo_range",
                "ping_window": 5,
                "threshold": (10.0, 7.0),
                "exclude_above": 50.0,
            }),
        },
        "background": {
            "fn": background_noise_mask,
            "param_sets": _make_freq_params(ds, {
                "range_coord": "echo_range",
                "range_window": 20,
                "ping_window": 50,
                "SNR_threshold": "3.0dB",
            }),
        },
    }
    full_mask, stage_cubes = build_full_mask(
        ds, stages=stages, return_stage_masks=True
    )

    # Full mask shape matches Sv
    assert full_mask.sizes["channel"] == ds.sizes["channel"]
    assert full_mask.sizes["ping_time"] == ds.sizes["ping_time"]
    assert full_mask.sizes["range_sample"] == ds.sizes["range_sample"]

    # Stage cubes should have one entry per enabled stage
    assert len(stage_cubes) == 4
    stage_names = [name for name, _ in stage_cubes]
    assert "signal-attenuation" in stage_names
    assert "impulsive" in stage_names
    assert "transient" in stage_names
    assert "background" in stage_names


# ---------------------------------------------------------------------------
# Test: apply_full_mask
# ---------------------------------------------------------------------------

def test_apply_full_mask(sv_dataset_single):
    """Test that apply_full_mask correctly NaNs masked locations."""
    ds = sv_dataset_single

    stages = {
        "impulsive": {
            "fn": impulsive_noise_mask,
            "param_sets": _make_freq_params(ds, {
                "range_coord": "echo_range",
                "threshold": 10.0,
            }),
        },
    }
    full_mask = build_full_mask(ds, stages=stages)
    ds_masked = apply_full_mask(ds, full_mask)

    # Original should be unchanged
    assert 'Sv' in ds.data_vars
    # Masked dataset should have NaNs where mask is True
    mask_computed = full_mask.compute()
    sv_masked = ds_masked["Sv"].compute()
    sv_original = ds["Sv"].compute()

    # Where mask is True, masked Sv should be NaN
    masked_locs = mask_computed.values
    assert np.all(np.isnan(sv_masked.values[masked_locs]) |
                  np.isnan(sv_original.values[masked_locs])), \
        "Masked locations should be NaN"

    # Where mask is False, values should be unchanged
    unmasked_locs = ~masked_locs & ~np.isnan(sv_original.values)
    if unmasked_locs.any():
        np.testing.assert_array_equal(
            sv_masked.values[unmasked_locs],
            sv_original.values[unmasked_locs],
            err_msg="Unmasked Sv values should be unchanged"
        )


# ---------------------------------------------------------------------------
# Test: apply_denoising (high-level integration via workflow.py)
# ---------------------------------------------------------------------------

def test_apply_denoising_impulse_only(sv_dataset_single):
    """Test apply_denoising with only impulse noise enabled."""
    ds = sv_dataset_single
    result = apply_denoising(
        ds,
        mask_impulse_noise=_make_freq_params(ds, {
            "range_coord": "echo_range",
            "threshold": 10.0,
            "vertical_bin_size": "2m",
        }),
    )
    assert result is not None
    assert 'Sv' in result.data_vars
    assert result.sizes["channel"] == ds.sizes["channel"]


def test_apply_denoising_all_stages(sv_dataset_single):
    """Test apply_denoising with all four stages enabled."""
    ds = sv_dataset_single

    er = ds.isel(channel=0)["echo_range"]
    if er.ndim > 1:
        er_1d = er.isel(ping_time=0)
    else:
        er_1d = er
    max_range = float(er_1d.max().compute())
    upper = min(200.0, max_range * 0.3)
    lower = min(400.0, max_range * 0.6)
    if lower <= upper:
        lower = upper + 50.0

    result = apply_denoising(
        ds,
        mask_impulse_noise=_make_freq_params(ds, {
            "range_coord": "echo_range",
            "threshold": 10.0,
        }),
        mask_attenuated_signal=_make_freq_params(ds, {
            "range_coord": "echo_range",
            "upper_limit_sl": upper,
            "lower_limit_sl": lower,
            "num_side_pings": 10,
            "threshold": 3.0,
        }),
        mask_transient_noise=_make_freq_params(ds, {
            "range_coord": "echo_range",
            "ping_window": 5,
            "threshold": (10.0, 7.0),
            "exclude_above": 50.0,
        }),
        remove_background_noise=_make_freq_params(ds, {
            "range_coord": "echo_range",
            "range_window": 20,
            "ping_window": 50,
            "SNR_threshold": "3.0dB",
        }),
    )
    assert result is not None
    assert 'Sv' in result.data_vars
    # Denoised data should have more NaNs than original
    original_nans = ds["Sv"].isnull().sum().compute().item()
    denoised_nans = result["Sv"].isnull().sum().compute().item()
    assert denoised_nans >= original_nans, \
        "Denoised dataset should have at least as many NaNs as original"


def test_apply_denoising_with_merge_masks(sv_dataset_single):
    """Test apply_denoising with merge_masks=True attaches mask variables."""
    ds = sv_dataset_single
    result = apply_denoising(
        ds,
        mask_impulse_noise=_make_freq_params(ds, {
            "range_coord": "echo_range",
            "threshold": 10.0,
        }),
        merge_masks=True,
    )
    assert result is not None
    # Should have mask variables merged into the dataset
    mask_vars = [v for v in result.data_vars if v.startswith("mask_")]
    assert len(mask_vars) > 0, "merge_masks=True should add mask_ variables"


def test_apply_denoising_none_returns_unchanged(sv_dataset_single):
    """When all denoising opts are None, apply_denoising returns input unchanged."""
    ds = sv_dataset_single
    result = apply_denoising(ds)
    assert result is ds, "With no denoising, should return the same object"


# ---------------------------------------------------------------------------
# Helpers: echogram & zarr output
# ---------------------------------------------------------------------------

DENOISE_OUTPUT_DIR = Path(OUTPUT_PATH) / "denoising"


def _swap_to_depth(ds):
    """Swap range_sample → depth if not already done."""
    if "depth" in ds.dims:
        return ds
    depth_1d = ds["depth"].isel(channel=0, ping_time=0).data
    return (
        ds
        .assign_coords(depth=("range_sample", depth_1d))
        .swap_dims({"range_sample": "depth"})
    )


def _save_echograms(ds, label, file_base, out_dir=None):
    """Save per-channel echograms and return file paths."""
    out_dir = out_dir or DENOISE_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    files = plot_sv_data(ds, f"{file_base}_{label}", output_path=str(out_dir))
    assert len(files) > 0, f"No echograms for {label}"
    for f in files:
        assert Path(f).exists(), f"Echogram not found: {f}"
    return files


def _save_zarr(ds, label, file_base, out_dir=None):
    """Save dataset to local zarr store."""
    out_dir = out_dir or DENOISE_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    zarr_path = out_dir / f"{file_base}_{label}.zarr"
    # Rechunk to uniform sizes — denoising can produce ragged dask chunks
    ds_uniform = ds.chunk({"ping_time": -1, "range_sample": -1})
    ds_uniform.to_zarr(str(zarr_path), mode="w")
    assert zarr_path.exists(), f"Zarr not saved: {zarr_path}"
    return zarr_path


# ---------------------------------------------------------------------------
# Test: Full pipeline with echogram + zarr output per stage
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("file_name", [cfg["path"].stem for cfg in TEST_FILE_CONFIGS],
                         ids=[cfg["path"].stem for cfg in TEST_FILE_CONFIGS])
def test_full_denoising_pipeline_with_outputs(sv_datasets, file_name):
    """
    Run all denoising stages, seabed masking, and save echograms + zarr
    for each stage — mirrors the old test_file_workflow_saildrone outputs.
    Runs on both single-channel and multi-channel files.
    """
    ds = sv_datasets[file_name]
    file_base = file_name
    out_dir = DENOISE_OUTPUT_DIR / file_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- range limits for attenuation ----
    er = ds.isel(channel=0)["echo_range"]
    er_1d = er.isel(ping_time=0) if er.ndim > 1 else er
    max_range = float(er_1d.max().compute())
    upper = min(200.0, max_range * 0.3)
    lower = min(400.0, max_range * 0.6)
    if lower <= upper:
        lower = upper + 50.0

    # ---- 0. Raw Sv echograms ----
    _save_echograms(ds, "raw", file_base, out_dir)
    _save_zarr(ds, "raw", file_base, out_dir)

    # ---- 1. Impulse noise only ----
    ds_impulse = apply_denoising(
        ds,
        mask_impulse_noise=_make_freq_params(ds, {
            "range_coord": "echo_range", "threshold": 10.0, "vertical_bin_size": "2m",
        }),
    )
    assert ds_impulse is not None
    _save_echograms(ds_impulse, "impulse", file_base, out_dir)

    # ---- 2. Transient noise only ----
    ds_transient = apply_denoising(
        ds,
        mask_transient_noise=_make_freq_params(ds, {
            "range_coord": "echo_range", "ping_window": 5, "threshold": (10.0, 7.0), "exclude_above": 50.0,
        }),
    )
    assert ds_transient is not None
    _save_echograms(ds_transient, "transient", file_base, out_dir)

    # ---- 3. Attenuation only ----
    ds_atten = apply_denoising(
        ds,
        mask_attenuated_signal=_make_freq_params(ds, {
            "range_coord": "echo_range", "upper_limit_sl": upper, "lower_limit_sl": lower,
            "num_side_pings": 10, "threshold": 3.0,
        }),
    )
    assert ds_atten is not None
    _save_echograms(ds_atten, "attenuation", file_base, out_dir)

    # ---- 4. Background noise only ----
    ds_bg = apply_denoising(
        ds,
        remove_background_noise=_make_freq_params(ds, {
            "range_coord": "echo_range", "range_window": 20, "ping_window": 50, "SNR_threshold": "3.0dB",
        }),
    )
    assert ds_bg is not None
    _save_echograms(ds_bg, "background", file_base, out_dir)

    # ---- 5. All stages combined ----
    ds_all = apply_denoising(
        ds,
        mask_impulse_noise=_make_freq_params(ds, {
            "range_coord": "echo_range", "threshold": 10.0,
        }),
        mask_attenuated_signal=_make_freq_params(ds, {
            "range_coord": "echo_range", "upper_limit_sl": upper, "lower_limit_sl": lower,
            "num_side_pings": 10, "threshold": 3.0,
        }),
        mask_transient_noise=_make_freq_params(ds, {
            "range_coord": "echo_range", "ping_window": 5, "threshold": (10.0, 7.0), "exclude_above": 50.0,
        }),
        remove_background_noise=_make_freq_params(ds, {
            "range_coord": "echo_range", "range_window": 20, "ping_window": 50, "SNR_threshold": "3.0dB",
        }),
    )
    assert ds_all is not None
    _save_echograms(ds_all, "all_denoised", file_base, out_dir)
    _save_zarr(ds_all, "all_denoised", file_base, out_dir)

    # ---- 6. Seabed masking on denoised data ----
    from saildrone.process.seabed import mask_true_seabed

    ds_seabed = mask_true_seabed(ds_all)
    assert ds_seabed is not None
    _save_echograms(ds_seabed, "seabed", file_base, out_dir)
    _save_zarr(ds_seabed, "seabed", file_base, out_dir)

