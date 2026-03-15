from pathlib import Path
from datetime import datetime
from typing import Optional, List, Tuple

from dask import delayed
from prefect import task
from prefect.futures import as_completed
from prefect.states import Completed
from prefect_dask import get_dask_client

from saildrone.utils import load_local_files
from saildrone.store import (
    FileSegmentService,
    PostgresDB,
    SurveyService,
    open_zarr_store,
    save_zarr_store,
    ensure_container_exists,
    list_zarr_files,
    ExportService,
    get_container_base_url,
    generate_container_name,
)
from saildrone.process.concat import concatenate_and_rechunk, merge_location_data


__all__ = [
    "prepare_file_list",
    "process_files",
    "task_concatenate_processed_zarr",
    "task_plot_combined_echograms",
    "register_export",
]


def prepare_file_list(
    source_directory: str,
    cruise_id: str,
    load_from_blobstorage: bool,
    source_container: str,
    get_list_from_db: bool,
    start_datetime: Optional[datetime],
    end_datetime: Optional[datetime],
    reprocess: bool,
) -> Tuple[List[Path], Optional[List[dict]]]:
    """Fetch the list of files to be processed."""
    files = None

    with PostgresDB() as db_connection:
        survey_service = SurveyService(db_connection)
        survey_id = survey_service.get_survey_by_cruise_id(cruise_id)

        if not survey_id:
            survey_id = survey_service.insert_survey(cruise_id)

        if get_list_from_db:
            file_service = FileSegmentService(db_connection)
            condition = "" if reprocess else "AND processed IS NOT True"
            if start_datetime and end_datetime:
                condition += (
                    f" AND file_start_time > '{start_datetime}' "
                    f"AND file_end_time < '{end_datetime}'"
                )
            files = file_service.get_files_by_survey_id(survey_id, condition)
            if files:
                for f in files:
                    f["survey_db_id"] = survey_id

    if load_from_blobstorage:
        file_names = [f["file_name"] for f in files] if files else None
        zarr_paths = list_zarr_files(
            source_container,
            cruise_id=cruise_id,
            file_names=file_names,
        )
    elif files:
        zarr_paths = [Path(source_directory) / f"{f['file_name']}.zarr" for f in files]
    else:
        zarr_paths = load_local_files(source_directory, source_directory, "*.zarr")

    return zarr_paths, files


def process_files(
    files_list: List[Path],
    files_data: Optional[List[dict]],
    batch_size: int,
    chunks_echodata: dict,
    chunks_sv_data: dict,
    process_single_file_task,
    task_save_to_netcdf,
    task_plot_echograms_normal,
    task_plot_echograms_denoised,
    task_plot_echograms_seabed,
    **kwargs,
) -> Tuple[List[dict], dict, List[Tuple[str, any]]]:
    """Schedule processing tasks for a list of files."""
    in_flight = []
    side_tasks = []
    netcdf_outputs = []
    file_results = []
    nc_result_map = {}

    for idx, src in enumerate(files_list):
        file_data = files_data[idx] if files_data else None
        file_name = src.stem if isinstance(src, Path) else src
        future = process_single_file_task.submit(src, file_data=file_data, chunks_echodata=chunks_echodata, **kwargs)

        if kwargs.get("save_to_netcdf"):
            future_nc_task = task_save_to_netcdf.submit(
                future,
                file_name,
                kwargs["output_container"],
                chunks_sv_data,
            )
            side_tasks.append(future_nc_task)
            netcdf_outputs.append((file_name, future_nc_task))

        if kwargs.get("plot_echograms"):
            future_plot_task = task_plot_echograms_normal.submit(
                future,
                file_name,
                kwargs["output_container"],
                kwargs["echograms_container"],
                chunks_sv_data,
                kwargs.get("colormap", "ocean_r"),
            )
            side_tasks.append(future_plot_task)

            future_plot_denoised = task_plot_echograms_denoised.submit(
                future,
                file_name,
                kwargs["output_container"],
                kwargs["echograms_container"],
                chunks_sv_data,
                kwargs.get("colormap", "ocean_r"),
            )
            side_tasks.append(future_plot_denoised)

            if kwargs.get("apply_seabed_mask"):
                future_plot_seabed = task_plot_echograms_seabed.submit(
                    future,
                    file_name,
                    kwargs["output_container"],
                    kwargs["echograms_container"],
                    chunks_sv_data,
                    kwargs.get("colormap", "ocean_r"),
                )
                side_tasks.append(future_plot_seabed)

        in_flight.append(future)

        if len(in_flight) >= batch_size:
            finished = next(as_completed(in_flight))
            res = finished.result()
            if isinstance(res, dict):
                file_results.append(res)
            in_flight.remove(finished)

    for fut in in_flight:
        res = fut.result()
        if isinstance(res, dict):
            file_results.append(res)

    for fut in side_tasks:
        res = fut.result()
        if fut in [ft for _, ft in netcdf_outputs]:
            nc_result_map[[n for n, ft in netcdf_outputs if ft == fut][0]] = res

    return file_results, nc_result_map, netcdf_outputs


def _get_write_mode(key: str, write_mode_dict: dict) -> str:
    mode = write_mode_dict.setdefault(key, "w")
    write_mode_dict[key] = "a"
    return mode


@delayed
def _concat_single_file(file, source_container_name, cruise_id, chunks, temp_container_name, batch_index, file_index, export_name):
    zarr_path = f"{file['file_name']}/{file['file_name']}.zarr"
    ds = open_zarr_store(zarr_path, cruise_id=cruise_id, container_name=source_container_name, chunks=chunks)
    ds = merge_location_data(ds, file['location_data'])
    temp_path = f"{export_name}_{batch_index}_{file_index}.zarr"
    return save_zarr_store(ds, container_name=temp_container_name, zarr_path=temp_path)


def _concat_batch(batch_files, source_container_name, cruise_id, chunks, temp_container_name, batch_index, export_name):
    delayed_results = [
        _concat_single_file(file, source_container_name, cruise_id, chunks, temp_container_name, batch_index, idx, export_name)
        for idx, file in enumerate(batch_files)
    ]
    with get_dask_client() as dask_client:
        futures = dask_client.compute(delayed_results)
        return dask_client.gather(futures)


def _concatenate_zarr_files(files, source_container_name, output_container, cruise_id, export_name, chunks, batch_size):
    temp_container_name = generate_container_name(export_name)
    ensure_container_exists(temp_container_name)
    write_mode = {}
    batch_index = 0

    for i in range(0, len(files), batch_size):
        batch = files[i:i + batch_size]
        paths = _concat_batch(batch, source_container_name, cruise_id, chunks, temp_container_name, batch_index, export_name)
        valid_paths = [p for p in paths if p]
        if not valid_paths:
            batch_index += 1
            continue

        combined_ds = concatenate_and_rechunk(valid_paths, container_name=temp_container_name, chunks=chunks)
        zarr_path = f"{cruise_id}/{export_name}.zarr"
        mode = _get_write_mode("combined", write_mode)
        save_zarr_store(combined_ds, container_name=output_container, zarr_path=zarr_path, mode=mode, append_dim="ping_time")
        batch_index += 1

    return f"{cruise_id}/{export_name}.zarr"


@task(log_prints=True)
def task_concatenate_processed_zarr(cruise_id: str, container_name: str, export_name: str,
                                    start_datetime: Optional[datetime], end_datetime: Optional[datetime],
                                    chunks: dict, batch_size: int):
    with PostgresDB() as db_connection:
        survey_service = SurveyService(db_connection)
        survey_id = survey_service.get_survey_by_cruise_id(cruise_id)
        if not survey_id:
            return None
        file_service = FileSegmentService(db_connection)
        condition = ""
        if start_datetime and end_datetime:
            condition += f" AND file_start_time > '{start_datetime}' AND file_end_time < '{end_datetime}'"
        files = file_service.get_files_by_survey_id(survey_id, condition=condition)

    if not files:
        return None

    return _concatenate_zarr_files(files, container_name, container_name, cruise_id, export_name, chunks, batch_size)


@task(log_prints=True)
def task_plot_combined_echograms(zarr_path, cruise_id, export_name, container_name, echograms_container, chunks=None, cmap="ocean_r"):
    if zarr_path is None:
        return Completed(message="no combined zarr")

    ds = open_zarr_store(zarr_path, container_name=container_name, chunks=chunks, rechunk_after=True)
    upload_path = f"{cruise_id}/{export_name}"
    from .plot import plot_and_upload_echograms

    plot_and_upload_echograms(ds,
                              file_base_name=export_name,
                              save_to_blobstorage=True,
                              depth_var="depth",
                              upload_path=upload_path,
                              cmap=cmap,
                              container_name=echograms_container)
    return Completed(message="plot_combined_echograms completed")


def register_export(
    export_key: str,
    output_container: str,
    start_run: datetime,
    end_run: datetime,
    file_results: List[dict],
    nc_result_map: dict,
    denoise_params: dict,
    combined_zip_path: Optional[str],
    combined_zip_size: Optional[int],
) -> None:
    """Store export details and processed file references in the DB."""
    base_url = get_container_base_url(output_container)

    with PostgresDB() as db_connection:
        export_service = ExportService(db_connection)
        export_id, _ = export_service.insert_export(
            container_name=output_container,
            base_url=base_url,
            start_date=start_run,
            end_date=end_run,
            num_files=len(file_results),
            denoise_params=denoise_params,
            combined_netcdf_path=combined_zip_path,
            combined_netcdf_size=combined_zip_size,
            export_key=export_key,
        )

        for res in file_results:
            fid = res.get("file_id")
            if fid is None:
                continue

            nc_info = nc_result_map.get(res["file_name"], [])
            nc_entry = nc_info[0] if nc_info else None
            export_service.add_file(
                export_id,
                fid,
                res.get("echogram_files"),
                sv_zarr_path=res.get("location"),
                denoised_zarr_path=(
                    f"{res['cruise_id']}/{res['file_name']}/{res['file_name']}_denoised.zarr"
                    if res.get("denoised")
                    else None
                ),
                netcdf_path=nc_entry["path"] if nc_entry else None,
                netcdf_size=nc_entry["size"] if nc_entry else None,
            )
