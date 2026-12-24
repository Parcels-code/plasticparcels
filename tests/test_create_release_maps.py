from pathlib import Path
import runpy
from types import SimpleNamespace
from unittest.mock import MagicMock
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from plasticparcels.scripts import create_release_maps


@pytest.fixture
def kaandorp_dataset():
    return xr.Dataset(
        {
            "concentration_beach_mass_log10": (("time", "xy_beach", "size_nominal"), np.array([[[1.0]]])),
            "concentration_mass_log10": (
                ("time", "depth", "lat", "lon", "size_nominal"),
                np.array([0.0, 1.0, np.nan, 3.0]).reshape(1, 1, 2, 2, 1),
            ),
        },
        coords={
            "time": [2020], "xy_beach": [0], "size_nominal": ["all"], "depth": ["0 - <5"],
            "lat": [0.0, 1.0], "lon": [0.0, 1.0],
            "lat_beach": ("xy_beach", [0.0]), "lon_beach": ("xy_beach", [0.0]),
        },
    )


@pytest.mark.parametrize(("delta_lat", "delta_lon"), [(1.0 / 12.0, 1.0 / 12.0), (0.25, 0.5)])
@pytest.mark.parametrize("waste_rate", [2.0, np.nan])
def test_coastal_mpw_copernicus_coordinates(tmp_path, monkeypatch, capsys, delta_lat, delta_lon, waste_rate):
    mask = xr.DataArray(
        np.zeros((3, 3)),
        dims=("latitude", "longitude"),
        coords={"latitude": [2 * delta_lat, delta_lat, 0.0], "longitude": [0.0, delta_lon, 2 * delta_lon]},
    )
    actual_lat_spacing, actual_lon_spacing = create_release_maps._grid_spacing(mask)
    assert actual_lat_spacing == pytest.approx(delta_lat)
    assert actual_lon_spacing == pytest.approx(delta_lon)

    gpw_name = "Population Density, v4.11 (2000, 2005, 2010, 2015, 2020): 1 degree"
    gpw = xr.Dataset(
        {gpw_name: (("raster", "latitude", "longitude"), np.arange(1, 10).reshape(1, 3, 3))},
        coords={"raster": [4], "latitude": [1.0, 0.0, -1.0], "longitude": [-1.0, 0.0, 1.0]},
    )
    gpw_path = tmp_path / "gpw.nc"
    gpw.to_netcdf(gpw_path)

    country = SimpleNamespace(
        attributes={"CONTINENT": "Europe", "REGION_UN": "Europe", "SUBREGION": "Test", "NAME_LONG": "Testland"},
        geometry=object(),
    )
    distant_country = SimpleNamespace(
        attributes={"CONTINENT": "Europe", "REGION_UN": "Europe", "SUBREGION": "Test", "NAME_LONG": "Farland"},
        geometry=object(),
    )
    reader = MagicMock()
    reader.__len__.return_value = 2
    reader.records.return_value = iter([country, distant_country])
    monkeypatch.setattr(create_release_maps.shpreader, "natural_earth", lambda **kwargs: "countries")
    monkeypatch.setattr(create_release_maps.shpreader, "Reader", lambda path: reader)
    monkeypatch.setattr(
        create_release_maps, "get_coords_from_polygon",
        lambda geometry: np.array([[0.0, 0.0]]) if geometry is country.geometry else np.array([[90.0, 45.0]]),
    )
    def read_excel(*args):
        warnings.warn_explicit(
            "Unknown extension is not supported and will be removed",
            UserWarning, "openpyxl/worksheet/_reader.py", 329,
            module="openpyxl.worksheet._reader",
        )
        warnings.warn("Unrelated spreadsheet warning", UserWarning, stacklevel=2)
        return pd.DataFrame({
            "Country": ["Testland", None, ""],
            "Economic status1": ["Test", None, None],
            "Mismanaged plastic waste [kg/person/day]7": [waste_rate, np.nan, np.nan],
            "Other numeric data": [1.0, np.nan, np.nan],
        })

    monkeypatch.setattr(create_release_maps.pd, "read_excel", read_excel)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = create_release_maps.create_coastal_mpw_jambeck_release_map(
            [0.0, delta_lat], [delta_lon, 0.0], gpw_path, actual_lat_spacing, actual_lon_spacing,
            distance_threshhold=200.0,
            grid_range=1.0, gpw_column_name=gpw_name, jambeck_filepath="unused.xlsx"
        ).sort_values("Latitude")

    assert [str(warning.message) for warning in caught] == ["Unrelated spreadsheet warning"]

    progress = capsys.readouterr().err
    assert "Countries" in progress and "100%" in progress and "2/2" in progress
    assert "Testland" not in progress and "Farland" not in progress
    np.testing.assert_array_equal(result["Latitude"], [0.0, delta_lat])
    np.testing.assert_array_equal(result["Longitude"], [delta_lon, 0.0])
    np.testing.assert_array_equal(result["PopulationDensity"], [9.0, 6.0])
    latitudes = np.deg2rad([0.0, delta_lat])
    half_cell = np.deg2rad(delta_lat / 2.0)
    areas = 6371.0**2 * np.deg2rad(delta_lon) * (
        np.sin(latitudes + half_cell) - np.sin(latitudes - half_cell)
    )
    np.testing.assert_allclose(result["Area[km2]"], areas)
    np.testing.assert_allclose(result["MPW_Cell"], areas * [9.0, 6.0] * waste_rate)


@pytest.mark.parametrize(("grid_range", "expected"), [(None, 7.0), (0.1, 1.0)])
def test_coastal_population_search_uses_grid_spacing(tmp_path, monkeypatch, grid_range, expected):
    values = np.zeros((1, 3, 3))
    values[0, 1, 1] = 1.0
    values[0, 1, 2] = 7.0
    values[0, 0, 1] = 99.0
    gpw = xr.Dataset(
        {"density": (("raster", "latitude", "longitude"), values)},
        coords={"raster": [4], "latitude": [0.4, 0.0, -0.4], "longitude": [-0.4, 0.0, 0.4]},
    )
    gpw_path = tmp_path / "gpw.nc"
    gpw.to_netcdf(gpw_path)

    country = SimpleNamespace(
        attributes={"CONTINENT": "Europe", "REGION_UN": "Europe", "SUBREGION": "Test", "NAME_LONG": "Testland"},
        geometry=object(),
    )
    reader = MagicMock()
    reader.__len__.return_value = 1
    reader.records.return_value = iter([country])
    monkeypatch.setattr(create_release_maps.shpreader, "natural_earth", lambda **kwargs: "countries")
    monkeypatch.setattr(create_release_maps.shpreader, "Reader", lambda path: reader)
    monkeypatch.setattr(create_release_maps, "get_coords_from_polygon", lambda geometry: np.array([[0.0, 0.0]]))
    monkeypatch.setattr(create_release_maps.pd, "read_excel", lambda *args: pd.DataFrame({
        "Country": ["Testland"],
        "Economic status1": ["Test"],
        "Mismanaged plastic waste [kg/person/day]7": [1.0],
    }))

    result = create_release_maps.create_coastal_mpw_jambeck_release_map(
        [0.0], [0.0], gpw_path, 0.25, 0.5, "unused.xlsx",
        grid_range=grid_range, gpw_column_name="density",
    )

    assert result["PopulationDensity"].tolist() == [expected]


@pytest.mark.parametrize(
    ("lats", "lons"),
    [([0.0], [0.0, 1.0]), ([[0.0]], [0.0])],
)
def test_coastal_mpw_rejects_mismatched_coordinates(lats, lons):
    with pytest.raises(ValueError, match="one-dimensional arrays of equal length"):
        create_release_maps.create_coastal_mpw_jambeck_release_map(lats, lons, "unused.nc", 0.25, 0.5, "unused.xlsx")


@pytest.mark.parametrize(("delta_lat", "delta_lon"), [(0.0, 0.5), (0.25, np.nan)])
def test_coastal_mpw_rejects_invalid_spacing(delta_lat, delta_lon):
    with pytest.raises(ValueError, match="grid spacings must be finite and positive"):
        create_release_maps.create_coastal_mpw_jambeck_release_map([0.0], [0.0], "unused.nc", delta_lat, delta_lon, "unused.xlsx")


def test_grid_spacing_requires_two_coordinates():
    mask = xr.DataArray(
        np.zeros((1, 2)), dims=("latitude", "longitude"),
        coords={"latitude": [0.0], "longitude": [0.0, 0.5]},
    )
    with pytest.raises(ValueError, match=r"latitude.*at least two values"):
        create_release_maps._grid_spacing(mask)


def test_river_release_map_uses_coastal_coordinates(tmp_path, monkeypatch, capsys):
    rivers = gpd.GeoDataFrame(
        {"dots_exten": [10.0, 2.5]},
        geometry=gpd.points_from_xy([0.1, 1.9], [0.1, 1.1]),
        crs="EPSG:4326",
    )
    river_path = tmp_path / "rivers.shp"
    rivers.to_file(river_path)
    countries = [
        SimpleNamespace(
            attributes={"CONTINENT": "A", "REGION_UN": "A", "SUBREGION": "A", "NAME_LONG": "First"},
            geometry=object(),
        ),
        SimpleNamespace(
            attributes={"CONTINENT": "B", "REGION_UN": "B", "SUBREGION": "B", "NAME_LONG": "Second"},
            geometry=object(),
        ),
    ]
    reader = MagicMock()
    reader.__len__.return_value = len(countries)
    reader.records.return_value = iter(countries)
    monkeypatch.setattr(create_release_maps.shpreader, "natural_earth", lambda **kwargs: "countries")
    monkeypatch.setattr(
        create_release_maps.shpreader, "Reader",
        lambda path: reader,
    )
    monkeypatch.setattr(
        create_release_maps, "get_coords_from_polygon",
        lambda geometry: np.array([[0.0, 0.0]]) if geometry is countries[0].geometry else np.array([[2.0, 1.0]]),
    )

    result = create_release_maps.create_rivers_meijer_release_map(
        [0.0, 1.0], [0.0, 2.0], river_dirpath=river_path
    )

    progress = capsys.readouterr().err
    assert "Rivers" in progress and "100%" in progress and "2/2" in progress
    assert "Countries" not in progress
    assert result["Country"].tolist() == ["First", "Second"]
    np.testing.assert_array_equal(result["Latitude"], [0.0, 1.0])
    np.testing.assert_array_equal(result["Longitude"], [0.0, 2.0])
    np.testing.assert_array_equal(result["Emissions"], [10.0, 2.5])


@pytest.mark.parametrize(
    ("lats", "lons", "message"),
    [([0.0], [0.0, 1.0], "one-dimensional arrays of equal length"),
     ([[0.0]], [0.0], "one-dimensional arrays of equal length"),
     ([], [], "at least one coastal cell")],
)
def test_river_release_map_rejects_invalid_coordinates(lats, lons, message):
    with pytest.raises(ValueError, match=message):
        create_release_maps.create_rivers_meijer_release_map(lats, lons, river_dirpath="unused.shp")


def test_fisheries_release_map_uses_ocean_coordinates(tmp_path, monkeypatch):
    fleet = tmp_path / "fleet-daily-2020"
    fleet.mkdir()
    pd.DataFrame([
        [0.1, 0.1, "TST", "trawlers", "2020-01-01", 3.0],
        [0.2, 0.3, "TST", "trawlers", "2020-01-01", 2.0],
        [1.1, 1.9, "TST", "trawlers", "2020-01-01", 4.0],
        [8.1, 9.1, "TST", "trawlers", "2020-01-01", 9.0],
        [0.0, 0.0, "TST", "trawlers", "2020-01-01", 0.0],
    ], columns=["cell_ll_lat", "cell_ll_lon", "flag", "geartype", "date", "fishing_hours"]).to_csv(
        fleet / "day1.csv", index=False
    )
    pd.DataFrame([
        [0.1, 0.1, "TST", "trawlers", "2020-01-02", 1.0],
        [0.1, 0.1, "TST", "trawlers", "2020-02-01", 7.0],
    ], columns=["cell_ll_lat", "cell_ll_lon", "flag", "geartype", "date", "fishing_hours"]).to_csv(
        fleet / "day2.csv", index=False
    )
    country = SimpleNamespace(attributes={
        "CONTINENT": "Europe", "REGION_UN": "Europe", "SUBREGION": "Test",
        "NAME_LONG": "Testland", "ISO_A3": "-99", "SU_A3": "TST",
    })
    reader = MagicMock()
    reader.__len__.return_value = 1
    reader.records.return_value = iter([country])
    monkeypatch.setattr(create_release_maps.shpreader, "natural_earth", lambda **kwargs: "countries")
    monkeypatch.setattr(
        create_release_maps.shpreader, "Reader",
        lambda path: reader,
    )

    result = create_release_maps.create_fisheries_gfwv2_release_map(
        [0.0, 1.0, 8.0], [0.0, 2.0, 9.0], fisheries_dirpath=tmp_path
    ).sort_values(["Month", "Latitude"])

    np.testing.assert_array_equal(result["Latitude"], [0.0, 1.0, 8.0, 0.0])
    np.testing.assert_array_equal(result["Longitude"], [0.0, 2.0, 9.0, 0.0])
    np.testing.assert_array_equal(result["fishing_hours"], [6.0, 4.0, 9.0, 7.0])
    assert result["Country"].tolist() == ["Testland"] * 4
    assert result["Month"].dt.strftime("%Y-%m").tolist() == ["2020-01"] * 3 + ["2020-02"]


@pytest.mark.parametrize(
    ("lats", "lons", "message"),
    [([0.0], [0.0, 1.0], "one-dimensional arrays of equal length"),
     ([[0.0]], [0.0], "one-dimensional arrays of equal length"),
     ([], [], "at least one ocean cell")],
)
def test_fisheries_release_map_rejects_invalid_coordinates(lats, lons, message):
    with pytest.raises(ValueError, match=message):
        create_release_maps.create_fisheries_gfwv2_release_map(lats, lons, fisheries_dirpath="unused")


@pytest.mark.parametrize(("threshold", "expected_beach_count"), [(50.0, 1), (120.0, 2)])
def test_concentration_map_uses_supplied_coordinates(tmp_path, monkeypatch, kaandorp_dataset, threshold, expected_beach_count):
    dataset_path = tmp_path / "kaandorp.nc"
    kaandorp_dataset.to_netcdf(dataset_path)
    country = SimpleNamespace(
        attributes={"CONTINENT": "A", "REGION_UN": "B", "SUBREGION": "C", "NAME_LONG": "Testland"},
        geometry=object(),
    )
    monkeypatch.setattr(create_release_maps.shpreader, "natural_earth", lambda **kwargs: "countries")
    monkeypatch.setattr(
        create_release_maps.shpreader, "Reader",
        lambda path: SimpleNamespace(records=lambda: iter([country])),
    )
    monkeypatch.setattr(create_release_maps, "get_coords_from_polygon", lambda geometry: np.array([[0.0, 0.0]]))

    result = create_release_maps.create_global_concentrations_kaandorp_release_map(
        [0.0, 0.0], [0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0],
        dataset_path, distance_thresshold=threshold,
    )

    beach = result[result["ConcentrationType"] == "Beach"]
    ocean = result[result["ConcentrationType"] == "Ocean"]
    assert len(beach) == expected_beach_count
    assert beach["Country"].tolist() == ["Testland"] * expected_beach_count
    np.testing.assert_array_equal(beach["Longitude"], [0.0, 1.0][:expected_beach_count])
    np.testing.assert_allclose(beach["Concentration"], [10.0] * expected_beach_count)
    np.testing.assert_array_equal(ocean["Latitude"], [0.0, 1.0])
    np.testing.assert_array_equal(ocean["Longitude"], [0.0, 1.0])
    np.testing.assert_allclose(ocean["Concentration"], [1.0, 1000.0])


@pytest.mark.parametrize(
    ("coast_lat", "coast_lon", "ocean_lat", "ocean_lon", "threshold", "message"),
    [
        ([0.0], [], [], [], 50.0, "coastal.*equal length"),
        ([], [], [0.0], [np.nan], 50.0, "ocean.*finite"),
        ([], [], [], [], -1.0, "distance_thresshold"),
    ],
)
def test_concentration_map_rejects_invalid_coordinates(coast_lat, coast_lon, ocean_lat, ocean_lon, threshold, message):
    with pytest.raises(ValueError, match=message):
        create_release_maps.create_global_concentrations_kaandorp_release_map(
            coast_lat, coast_lon, ocean_lat, ocean_lon, "unused.nc", distance_thresshold=threshold
        )


def test_concentration_script_uses_all_ocean_cells(tmp_path, monkeypatch, kaandorp_dataset):
    project = tmp_path / "project"
    script = project / "plasticparcels" / "scripts" / "create_release_maps.py"
    script.parent.mkdir(parents=True)
    script.write_text(Path(create_release_maps.__file__).read_text())
    settings = project / "docs" / "examples" / "cmems_mod_glo_phy_anfc_0.083deg.json"
    settings.parent.mkdir(parents=True)
    source_settings = Path(create_release_maps.__file__).resolve().parents[2] / "docs" / "examples" / "cmems_mod_glo_phy_anfc_0.083deg.json"
    settings.write_text(source_settings.read_text())
    deptho = np.ones((3, 3))
    deptho[0, 0] = np.nan
    dataset = xr.Dataset(
        {"deptho": (("latitude", "longitude"), deptho)},
        coords={"latitude": [0.0, 1.0, 2.0], "longitude": [0.0, 1.0, 2.0]},
    )
    gpw_name = "Population Density, v4.11 (2000, 2005, 2010, 2015, 2020): 2.5 arc-minutes"
    gpw_dataset = xr.Dataset(
        {gpw_name: (("raster", "latitude", "longitude"), np.ones((1, 3, 3)))},
        coords={"raster": [4], "latitude": [2.0, 1.0, 0.0], "longitude": [0.0, 1.0, 2.0]},
    )
    fisheries = pd.DataFrame(
        [[1.0, 1.0, "TST", "trawlers", "2020-01-01", 3.0]],
        columns=["cell_ll_lat", "cell_ll_lon", "flag", "geartype", "date", "fishing_hours"],
    )
    rivers = gpd.GeoDataFrame(
        {"dots_exten": [1.0]}, geometry=gpd.points_from_xy([1.0], [0.0]), crs="EPSG:4326"
    )
    mpw = pd.DataFrame({
        "Country": ["Testland"],
        "Economic status1": ["Test"],
        "Mismanaged plastic waste [kg/person/day]7": [2.0],
    })
    country = SimpleNamespace(attributes={
        "CONTINENT": "Europe", "REGION_UN": "Europe", "SUBREGION": "Test",
        "NAME_LONG": "Testland", "ISO_A3": "TST", "SU_A3": "TST",
    }, geometry=object())
    reader = MagicMock()
    reader.__len__.return_value = 1
    reader.records.side_effect = lambda: iter([country])
    real_read_csv = pd.read_csv

    def open_dataset(path):
        if "gpw_v4_population_density" in str(path):
            return gpw_dataset
        if "Kaandorp" in str(path):
            return kaandorp_dataset
        raise AssertionError(f"Unexpected dataset: {path}")

    def read_csv(path, *args, **kwargs):
        if str(path) == "fleet.csv":
            return fisheries.copy()
        return real_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(create_release_maps.copernicusmarine, "open_dataset", lambda **kwargs: dataset)
    monkeypatch.setattr(create_release_maps.xr, "open_dataset", open_dataset)
    monkeypatch.setattr(create_release_maps.pd, "read_excel", lambda *args: mpw.copy())
    monkeypatch.setattr(create_release_maps.gpd, "read_file", lambda path: rivers.copy())
    monkeypatch.setattr(create_release_maps.glob, "glob", lambda pattern: ["fleet.csv"])
    monkeypatch.setattr(create_release_maps.pd, "read_csv", read_csv)
    monkeypatch.setattr(create_release_maps.shpreader, "natural_earth", lambda **kwargs: "countries")
    monkeypatch.setattr(
        "plasticparcels.utils.get_coords_from_polygon",
        lambda geometry: np.array([[1.0, 0.0], [0.0, 1.0]]),
    )
    monkeypatch.setattr(
        create_release_maps.shpreader, "Reader",
        lambda path: reader,
    )

    runpy.run_path(str(script), run_name="__main__")

    output = project / "input_data" / "cmems_mod_glo_phy_anfc_0.083deg" / "global_concentrations_cmems_mod_glo_phy_anfc_0.083deg.csv"
    result = pd.read_csv(output)
    result = result[result["ConcentrationType"] == "Ocean"]
    assert ((result["Latitude"] == 1.0) & (result["Longitude"] == 1.0)).any()
    assert not ((result["Latitude"] == 0.0) & (result["Longitude"] == 0.0)).any()
    assert result.loc[(result["Latitude"] == 1.0) & (result["Longitude"] == 1.0), "Concentration"].iloc[0] == pytest.approx(1000.0)


def test_output_directory_is_relative_to_project_root(tmp_path, monkeypatch):
    project = tmp_path / "project"
    script = project / "plasticparcels" / "scripts" / "create_release_maps.py"
    script.parent.mkdir(parents=True)
    script.write_text(Path(create_release_maps.__file__).read_text())
    settings = project / "docs" / "examples" / "cmems_mod_glo_phy_anfc_0.083deg.json"
    settings.parent.mkdir(parents=True)
    source_settings = Path(create_release_maps.__file__).resolve().parents[2] / "docs" / "examples" / "cmems_mod_glo_phy_anfc_0.083deg.json"
    settings.write_text(source_settings.read_text())
    working_directory = tmp_path / "elsewhere"
    working_directory.mkdir()
    monkeypatch.chdir(working_directory)
    monkeypatch.setattr(
        create_release_maps.copernicusmarine, "open_dataset",
        MagicMock(side_effect=RuntimeError("stop after creating output directory")),
    )

    for _ in range(2):
        with pytest.raises(RuntimeError, match="stop after creating output directory"):
            runpy.run_path(str(script), run_name="__main__")

    assert (project / "input_data" / "cmems_mod_glo_phy_anfc_0.083deg").is_dir()
    assert not (working_directory / "input_data").exists()
