"""
Tests for saildrone.process.bathymetry — GEBCO / web API bathymetric lookup.
"""

import numpy as np
import pytest
import xarray as xr
from unittest.mock import patch, MagicMock

from saildrone.process.bathymetry import (
    get_bathymetry,
    estimate_seabed_depth,
    _query_local_gebco,
    _query_web_api,
    _find_gebco_path,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_sv_dataset_with_coords(lat=7.5, lon=-170.0):
    """Minimal Sv dataset with lat/lon coordinates attached."""
    n_ping = 50
    n_range = 100
    ds = xr.Dataset(
        {
            "Sv": (["channel", "ping_time", "range_sample"],
                   np.random.uniform(-80, -30, (1, n_ping, n_range)).astype(np.float32)),
        },
        coords={
            "channel": ["38 kHz"],
            "ping_time": np.arange(n_ping),
            "range_sample": np.arange(n_range),
            "latitude": ("ping_time", np.full(n_ping, lat)),
            "longitude": ("ping_time", np.full(n_ping, lon)),
            "echo_range": (["channel", "ping_time", "range_sample"],
                           np.tile(np.linspace(0, 1000, n_range), (1, n_ping, 1))),
        },
    )
    return ds


# ---------------------------------------------------------------------------
# _find_gebco_path
# ---------------------------------------------------------------------------

def test_find_gebco_path_env_var(tmp_path):
    """Env var GEBCO_GRID_PATH points to an existing file."""
    fake = tmp_path / "GEBCO_2024.nc"
    fake.write_text("")
    with patch.dict("os.environ", {"GEBCO_GRID_PATH": str(fake)}):
        assert _find_gebco_path() == str(fake)


def test_find_gebco_path_missing():
    """No env var set and no default paths exist → None."""
    with patch.dict("os.environ", {}, clear=True):
        assert _find_gebco_path() is None


# ---------------------------------------------------------------------------
# _query_local_gebco
# ---------------------------------------------------------------------------

def test_query_local_gebco_ocean(tmp_path):
    """Local GEBCO returns positive depth for a negative elevation."""
    import saildrone.process.bathymetry as bmod

    # Build a tiny GEBCO-like grid: 5×5, all -4500 m
    lat = np.linspace(-1, 1, 5)
    lon = np.linspace(-1, 1, 5)
    elev = np.full((5, 5), -4500.0)
    grid = xr.Dataset({"elevation": (["lat", "lon"], elev)},
                      coords={"lat": lat, "lon": lon})

    old = bmod._gebco_ds
    try:
        bmod._gebco_ds = grid
        depth = _query_local_gebco(0.0, 0.0)
        assert depth == 4500.0
    finally:
        bmod._gebco_ds = old


def test_query_local_gebco_land(tmp_path):
    """Positive elevation → returns 0 (land)."""
    import saildrone.process.bathymetry as bmod

    lat = np.linspace(-1, 1, 5)
    lon = np.linspace(-1, 1, 5)
    elev = np.full((5, 5), 200.0)
    grid = xr.Dataset({"elevation": (["lat", "lon"], elev)},
                      coords={"lat": lat, "lon": lon})

    old = bmod._gebco_ds
    try:
        bmod._gebco_ds = grid
        depth = _query_local_gebco(0.0, 0.0)
        assert depth == 0.0
    finally:
        bmod._gebco_ds = old


def test_query_local_gebco_no_file():
    """No GEBCO file → returns None (no crash)."""
    import saildrone.process.bathymetry as bmod

    old = bmod._gebco_ds
    try:
        bmod._gebco_ds = None  # reset cache
        with patch.dict("os.environ", {}, clear=True):
            result = _query_local_gebco(0.0, 0.0)
        assert result is None
    finally:
        bmod._gebco_ds = old


# ---------------------------------------------------------------------------
# _query_web_api
# ---------------------------------------------------------------------------

def test_query_web_api_ocean():
    """Web API returns negative elevation → positive depth."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"value": "-4200"}
    mock_resp.raise_for_status = MagicMock()

    with patch("requests.get", return_value=mock_resp) as mock_get:
        depth = _query_web_api(7.5, -170.0)

    assert depth == 4200.0
    mock_get.assert_called_once()


def test_query_web_api_land():
    """Web API returns positive elevation → 0."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"value": "150"}
    mock_resp.raise_for_status = MagicMock()

    with patch("requests.get", return_value=mock_resp):
        depth = _query_web_api(60.0, 10.0)

    assert depth == 0.0


def test_query_web_api_no_data():
    """Web API returns NoData → None."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"value": "NoData"}
    mock_resp.raise_for_status = MagicMock()

    with patch("requests.get", return_value=mock_resp):
        assert _query_web_api(0.0, 0.0) is None


def test_query_web_api_timeout():
    """Network timeout → returns None, no crash."""
    import requests as req

    with patch("requests.get", side_effect=req.Timeout("timeout")):
        assert _query_web_api(0.0, 0.0) is None


# ---------------------------------------------------------------------------
# get_bathymetry (integration of local + web)
# ---------------------------------------------------------------------------

def test_get_bathymetry_local_first():
    """If local GEBCO succeeds, web API is never called."""
    with patch("saildrone.process.bathymetry._query_local_gebco", return_value=5000.0) as mock_local, \
         patch("saildrone.process.bathymetry._query_web_api") as mock_web:
        depth = get_bathymetry(7.5, -170.0)

    assert depth == 5000.0
    mock_local.assert_called_once()
    mock_web.assert_not_called()


def test_get_bathymetry_falls_back_to_web():
    """If local returns None, web API is tried."""
    with patch("saildrone.process.bathymetry._query_local_gebco", return_value=None), \
         patch("saildrone.process.bathymetry._query_web_api", return_value=3200.0) as mock_web:
        depth = get_bathymetry(7.5, -170.0)

    assert depth == 3200.0
    mock_web.assert_called_once()


def test_get_bathymetry_both_fail():
    """Both sources fail → None."""
    with patch("saildrone.process.bathymetry._query_local_gebco", return_value=None), \
         patch("saildrone.process.bathymetry._query_web_api", return_value=None):
        assert get_bathymetry(0.0, 0.0) is None


# ---------------------------------------------------------------------------
# estimate_seabed_depth
# ---------------------------------------------------------------------------

def test_estimate_seabed_depth_with_coords():
    """Dataset with lat/lon → queries bathymetry at median position."""
    ds = _make_sv_dataset_with_coords(lat=7.5, lon=-170.0)

    with patch("saildrone.process.bathymetry.get_bathymetry", return_value=4800.0) as mock_bathy:
        depth = estimate_seabed_depth(ds)

    assert depth == 4800.0
    mock_bathy.assert_called_once_with(7.5, -170.0)


def test_estimate_seabed_depth_no_coords():
    """Dataset without lat/lon → returns None, no crash."""
    ds = xr.Dataset({"Sv": (["ping_time"], np.zeros(10))},
                    coords={"ping_time": np.arange(10)})
    assert estimate_seabed_depth(ds) is None


def test_estimate_seabed_depth_nan_coords():
    """Dataset with all-NaN lat/lon → returns None."""
    ds = _make_sv_dataset_with_coords()
    ds["latitude"] = ("ping_time", np.full(50, np.nan))
    assert estimate_seabed_depth(ds) is None
