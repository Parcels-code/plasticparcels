from pathlib import Path

import numpy as np
import pytest
import xarray as xr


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
