from pathlib import Path
from typing import Optional
import xarray as xr

from saildrone.store import open_zarr_store, NASCPointService, PostgresDB

__all__ = [
    'get_nasc_zarr_path',
    'load_nasc_dataset',
    'insert_nasc_points',
]


def get_nasc_zarr_path(file_name: str, cruise_id: str) -> str:
    """Return the relative Zarr path for NASC data associated with a file."""
    return f"{cruise_id}/{file_name}/{file_name}_nasc.zarr"


def load_nasc_dataset(zarr_path: str, container_name: Optional[str] = None, chunks=None) -> xr.Dataset:
    """Load a NASC dataset from blob storage or a local path."""
    if container_name:
        return open_zarr_store(zarr_path, container_name=container_name, chunks=chunks)
    return xr.open_dataset(Path(zarr_path), engine='zarr', chunks=chunks)


def insert_nasc_points(file_id: int, survey_db_id: int, ds_nasc: xr.Dataset) -> None:
    """Insert NASC values into the database."""
    with PostgresDB() as db:
        service = NASCPointService(db)
        service.insert_nasc_points(file_id, survey_db_id, ds_nasc, average=False, clearTables=True)
        service.insert_nasc_points(file_id, survey_db_id, ds_nasc, average=True)
