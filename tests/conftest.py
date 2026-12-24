from pathlib import Path

import numpy as np
import pytest
import xarray as xr


@pytest.fixture(autouse=True)
def local_copernicusmarine(monkeypatch):
    fixture_dir = Path(__file__).parent / "test_data" / "cmems"

    def open_local_dataset(**kwargs):
        dataset_id = kwargs["dataset_id"]
        if "phy-cur" in dataset_id or "phy-wcur" in dataset_id or "phy-thetao" in dataset_id or "phy-so" in dataset_id:
            path = fixture_dir / "ocean.nc"
        elif "synthetic-mixing" in dataset_id:
            path = fixture_dir / "ocean.nc"
        elif "phy_anfc" in dataset_id:
            path = fixture_dir / "bathymetry.nc"
        elif "bgc-bio" in dataset_id or "bgc-pft" in dataset_id or "bgc-plankton" in dataset_id:
            path = fixture_dir / "bgc.nc"
        elif "wav_anfc" in dataset_id:
            path = fixture_dir / "waves.nc"
        elif "wind_glo" in dataset_id:
            path = fixture_dir / "wind.nc"
        else:
            raise AssertionError(f"Unexpected Copernicus dataset_id: {dataset_id}")

        ds = xr.open_dataset(path)
        requested = kwargs["variables"]
        ds = ds[requested]

        if "longitude" in ds.coords:
            ds["longitude"].attrs.update({"units": "degrees_east", "axis": "X"})
        if "latitude" in ds.coords:
            ds["latitude"].attrs.update({"units": "degrees_north", "axis": "Y"})
        if "depth" in ds.coords:
            ds["depth"].attrs.update({"units": "m", "positive": "down", "axis": "Z"})
        if "time" in ds.coords:
            ds["time"].attrs.update({"standard_name": "time", "axis": "T"})

        lon = slice(kwargs["minimum_longitude"], kwargs["maximum_longitude"])
        lat = slice(kwargs["minimum_latitude"], kwargs["maximum_latitude"])
        ds = ds.sel(longitude=lon, latitude=lat)

        if "time" in ds.coords:
            ds = ds.sel(time=slice(kwargs["start_datetime"], kwargs["end_datetime"]))
        if "depth" in ds.coords:
            ds = ds.sel(depth=slice(kwargs["minimum_depth"], kwargs["maximum_depth"]))

        return ds.load()

    monkeypatch.setattr("plasticparcels.constructors.copernicusmarine.open_dataset", open_local_dataset)


@pytest.fixture(scope="session")
def unbeaching_file(tmp_path_factory):
    mesh_path = Path(__file__).parent / "test_data" / "test_ocean_mesh_hgr.nc"
    with xr.open_dataset(mesh_path) as mesh:
        lon = mesh["nav_lon"].values
        lat = mesh["nav_lat"].values

    currents = xr.Dataset(
        {
            "land_current_u": (("y", "x"), np.zeros_like(lon)),
            "land_current_v": (("y", "x"), np.zeros_like(lat)),
        },
        coords={"lon": (("y", "x"), lon), "lat": (("y", "x"), lat)},
    )
    path = tmp_path_factory.mktemp("unbeaching") / "land_current.nc"
    currents.to_netcdf(path, engine="h5netcdf")
    return str(path)
