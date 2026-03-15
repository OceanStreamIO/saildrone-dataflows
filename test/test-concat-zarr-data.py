import os

import numpy as np
import xarray as xr

from dotenv import load_dotenv
from echopype.commongrid import compute_NASC
from echopype.convert.api import open_raw
from saildrone.process import plot_sv_data
from saildrone.process.workflow import compute_sv

load_dotenv()

TEST_DATA_FOLDER = "./test/data"
OUTPUT_FOLDER = "./test/combined"
SONAR_MODEL = "EK80"


def _ensure_zarr(filename):
    """Convert raw to zarr if the zarr store doesn't already exist."""
    zarr_path = f'{OUTPUT_FOLDER}/{filename}.zarr'
    if not os.path.exists(zarr_path):
        raw_path = f'{TEST_DATA_FOLDER}/{filename}.raw'
        echodata = open_raw(raw_path, sonar_model=SONAR_MODEL)
        sv = compute_sv(echodata)
        sv.to_zarr(store=zarr_path, mode='w', consolidated=True)
    return zarr_path


def test_concat_data():
    filenames = [
        'SD_TPOS2023_v03-Phase0-D20230601-T005958-0',
        'SD_TPOS2023_v03-Phase0-D20230601-T015958-0',
        'SD_TPOS2023_v03-Phase0-D20230601-T025958-0'
    ]

    files = [_ensure_zarr(fn) for fn in filenames]
    chunks = {'ping_time': 2000, 'range_sample': -1}

    for file in files:
        ds_sv = xr.open_zarr(file, chunks=chunks)
        plot_sv_data(ds_sv, file.split('/')[-1], output_path=f'{OUTPUT_FOLDER}/single/')

    datasets = []
    for f in files:
        ds = xr.open_zarr(f, chunks=chunks)
        # Drop vars that may differ across files
        for v in ['source_filenames', 'filenames']:
            if v in ds:
                ds = ds.drop_vars(v)
        datasets.append(ds)

    ds = xr.concat(datasets, dim='ping_time', data_vars='all',
                   coords='minimal', compat='override', join='outer')
    ds = ds.chunk({'ping_time': 2000, 'range_sample': -1})

    os.makedirs(f'{OUTPUT_FOLDER}/single/', exist_ok=True)
    os.makedirs(f'{OUTPUT_FOLDER}/export/', exist_ok=True)

    output_path = f'{OUTPUT_FOLDER}/export/combined.zarr'
    ds.to_zarr(store=output_path, mode='w', consolidated=True, safe_chunks=False)

    ds_combined = xr.open_zarr(output_path, chunks={'ping_time': 2000, 'range_sample': -1})
    plot_sv_data(ds_combined, 'combined', output_path=f'{OUTPUT_FOLDER}/export/')

    # Verify the combined dataset
    assert 'Sv' in ds_combined.data_vars
    assert ds_combined.sizes['ping_time'] > 0
    assert ds_combined.sizes['channel'] > 0
