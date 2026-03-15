import os
import pytest

from unittest.mock import patch, MagicMock
from contextlib import contextmanager
from pathlib import Path

from saildrone.process.convert import convert_file
from saildrone.process.workflow import compute_sv
from saildrone.process import process_raw_file, plot_sv_data

TEST_DATA_DIR = Path('./test/data')
CALIBRATION_FILE = './calibration/calibration_values.xlsx'
OUTPUT_PATH = 'test/processed'

# All available test .raw files
TEST_FILES = sorted(TEST_DATA_DIR.glob('*.raw'))


@contextmanager
def _mock_dask_client():
    """Context manager that replaces get_dask_client with a no-op."""
    yield MagicMock()


@pytest.fixture
def mock_dask():
    with patch('saildrone.process.process_raw_file.get_dask_client', _mock_dask_client):
        yield


@pytest.fixture
def mock_db_not_processed():
    """Mock PostgresDB so is_file_processed always returns False and DB writes are no-ops."""
    mock_db = MagicMock()
    mock_fs = MagicMock()
    mock_fs.is_file_processed.return_value = False
    mock_fs.insert_file_record.return_value = 1

    with patch('saildrone.process.process_raw_file.PostgresDB') as MockPgDB, \
         patch('saildrone.process.process_raw_file.FileSegmentService', return_value=mock_fs):
        MockPgDB.return_value.__enter__ = MagicMock(return_value=mock_db)
        MockPgDB.return_value.__exit__ = MagicMock(return_value=False)
        yield mock_fs


@pytest.fixture
def mock_db_already_processed():
    """Mock PostgresDB so is_file_processed always returns True (file already done)."""
    mock_db = MagicMock()
    mock_fs = MagicMock()
    mock_fs.is_file_processed.return_value = True

    with patch('saildrone.process.process_raw_file.PostgresDB') as MockPgDB, \
         patch('saildrone.process.process_raw_file.FileSegmentService', return_value=mock_fs):
        MockPgDB.return_value.__enter__ = MagicMock(return_value=mock_db)
        MockPgDB.return_value.__exit__ = MagicMock(return_value=False)
        yield mock_fs


# ---------------------------------------------------------------------------
# Test: convert_file produces valid echodata for each test file
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("raw_file", TEST_FILES, ids=[f.stem for f in TEST_FILES])
def test_convert_file(raw_file):
    """Convert each .raw file and verify echodata structure."""
    file_name = raw_file.stem
    echodata, zarr_path = convert_file(
        file_name, raw_file,
        calibration_file=CALIBRATION_FILE,
        cruise_id='SD_TPOS2023_v03',
        sonar_model='EK80',
    )

    assert echodata is not None, f"convert_file returned None for {file_name}"
    assert zarr_path == f"SD_TPOS2023_v03/{file_name}.zarr"

    # Verify echodata has expected top-level groups
    assert hasattr(echodata, 'top') or hasattr(echodata, 'sonar_model')
    if echodata.beam is not None:
        assert 'backscatter_r' in echodata.beam or 'backscatter_i' in echodata.beam


# ---------------------------------------------------------------------------
# Test: compute_sv produces a valid Sv dataset
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("raw_file", TEST_FILES[:3], ids=[f.stem for f in TEST_FILES[:3]])
def test_compute_sv(raw_file):
    """Convert a file and compute Sv, verifying the output dataset."""
    file_name = raw_file.stem
    echodata, zarr_path = convert_file(
        file_name, raw_file,
        calibration_file=CALIBRATION_FILE,
        cruise_id='SD_TPOS2023_v03',
        sonar_model='EK80',
    )

    if echodata.beam is None:
        pytest.skip(f"No beam data in {file_name}")

    sv_dataset = compute_sv(echodata, waveform_mode='CW', encode_mode='complex')

    assert sv_dataset is not None
    assert 'Sv' in sv_dataset.data_vars, "Sv variable missing from dataset"
    assert 'channel' in sv_dataset.sizes, "channel dimension missing"
    assert 'ping_time' in sv_dataset.sizes, "ping_time dimension missing"
    assert 'range_sample' in sv_dataset.sizes, "range_sample dimension missing"
    assert sv_dataset.sizes['channel'] >= 1, "Expected at least 1 channel"
    assert sv_dataset.sizes['ping_time'] > 0, "Expected pings > 0"

    # Plot echograms for each channel
    echogram_dir = Path(OUTPUT_PATH) / file_name
    echogram_dir.mkdir(parents=True, exist_ok=True)
    echogram_files = plot_sv_data(sv_dataset, file_name, output_path=str(echogram_dir))
    assert len(echogram_files) > 0, "No echogram files were generated"
    for f in echogram_files:
        assert Path(f).exists(), f"Echogram file not found: {f}"


# ---------------------------------------------------------------------------
# Test: process_raw_file skips already-processed files
# ---------------------------------------------------------------------------
@patch('saildrone.store.save_zarr_store')
def test_process_file_already_processed(mock_save_zarr, mock_db_already_processed, mock_dask):
    """When a file is already processed, process_raw_file should return (None, None, None)."""
    raw_file = TEST_FILES[0]
    result = process_raw_file(
        file_path=raw_file,
        survey_id='SD_TPOS2023_v03',
        sonar_model='EK80',
        calibration_file=CALIBRATION_FILE,
    )

    assert result == (None, None, None)
    mock_db_already_processed.is_file_processed.assert_called_once_with(raw_file.stem)


# ---------------------------------------------------------------------------
# Test: full process_raw_file pipeline with local output
# ---------------------------------------------------------------------------
@patch('saildrone.store.save_zarr_store')
def test_process_file_success(mock_save_zarr, mock_db_not_processed, mock_dask):
    """Run process_raw_file end-to-end with mocked DB, verify Sv output."""
    raw_file = TEST_FILES[0]
    file_name = raw_file.stem

    sv_dataset, zarr_store, sv_zarr_path = process_raw_file(
        file_path=raw_file,
        survey_id='SD_TPOS2023_v03',
        sonar_model='EK80',
        calibration_file=CALIBRATION_FILE,
        output_path=OUTPUT_PATH,
    )

    assert sv_dataset is not None, f"process_raw_file returned None sv_dataset for {file_name}"
    assert 'Sv' in sv_dataset.data_vars
    assert sv_dataset.sizes['channel'] >= 1
    assert sv_dataset.sizes['ping_time'] > 0

    # Verify output zarr was written
    expected_zarr = f"{OUTPUT_PATH}/{file_name}/{file_name}_Sv.zarr"
    assert sv_zarr_path == expected_zarr
    assert os.path.exists(expected_zarr), f"Expected zarr output at {expected_zarr}"

    # Verify DB interactions
    mock_db_not_processed.is_file_processed.assert_called_once_with(file_name)
    mock_db_not_processed.insert_file_record.assert_called_once()
    mock_db_not_processed.mark_file_processed.assert_called_once()


# ---------------------------------------------------------------------------
# Test: process_raw_file with multiple files
# ---------------------------------------------------------------------------
@patch('saildrone.store.save_zarr_store')
@pytest.mark.parametrize("raw_file", TEST_FILES[:3], ids=[f.stem for f in TEST_FILES[:3]])
def test_process_multiple_files(mock_save_zarr, raw_file, mock_db_not_processed, mock_dask):
    """Run process_raw_file on multiple files and verify each produces valid output."""
    file_name = raw_file.stem

    sv_dataset, zarr_store, sv_zarr_path = process_raw_file(
        file_path=raw_file,
        survey_id='SD_TPOS2023_v03',
        sonar_model='EK80',
        calibration_file=CALIBRATION_FILE,
        output_path=OUTPUT_PATH,
    )

    assert sv_dataset is not None, f"process_raw_file returned None for {file_name}"
    assert 'Sv' in sv_dataset.data_vars

    # Check Sv values are within a plausible range (dB)
    sv_min = float(sv_dataset['Sv'].min().values)
    sv_max = float(sv_dataset['Sv'].max().values)
    assert sv_min > -999, f"Sv min ({sv_min}) seems invalid"
    assert sv_max < 100, f"Sv max ({sv_max}) seems invalid"

    # Plot echograms
    echogram_dir = Path(OUTPUT_PATH) / file_name
    echogram_dir.mkdir(parents=True, exist_ok=True)
    echogram_files = plot_sv_data(sv_dataset, file_name, output_path=str(echogram_dir))
    assert len(echogram_files) > 0, f"No echograms generated for {file_name}"
    for f in echogram_files:
        assert Path(f).exists(), f"Echogram not found: {f}"
