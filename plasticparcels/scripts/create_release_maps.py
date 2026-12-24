# Functions to create the particle release maps
# @author Michael Denes


# Library imports
import os
from pathlib import Path
import warnings
import xarray as xr
import numpy as np
import pandas as pd
import copernicusmarine
import urllib.request as urlr
import cartopy.io.shapereader as shpreader
import geopandas as gpd
import glob
from scipy import spatial
from scipy.interpolate import RegularGridInterpolator
from tqdm.auto import tqdm

from plasticparcels.utils import distance, get_coords_from_polygon
from plasticparcels import load_settings


# Function definitions
def _grid_spacing(mask_coast):
    spacing = []
    for name in ('latitude', 'longitude'):
        coordinates = np.asarray(mask_coast[name].values, dtype=np.float64)
        if coordinates.ndim != 1 or coordinates.size < 2:
            raise ValueError(f"{name} must be a one-dimensional coordinate with at least two values")
        delta = abs((coordinates[-1] - coordinates[0]) / (coordinates.size - 1))
        if not np.isfinite(delta) or delta <= 0:
            raise ValueError(f"{name} grid spacing must be finite and positive")
        spacing.append(delta)
    return tuple(spacing)


def create_coastal_mpw_jambeck_release_map(
    lats_coast,
    lons_coast,
    gpw_filepath,
    delta_lat,
    delta_lon,
    jambeck_filepath,
    distance_threshhold=50.,
    grid_range=None,
    gpw_column_name='Population Density, v4.11 (2000, 2005, 2010, 2015, 2020): 2.5 arc-minutes',
    gpw_raster_number=4,
):
    """
    Description
    ----------

    A function to create a particle release map based on the Mismanaged Plastice Waste data from Jambeck et al. (2015).
    We first load the Natural Earth coastline vector dataset. For each vertex in the vector dataset, we identify any
    associated coastal cell within distance_threshhold km. We then assign a population density from the GPW dataset,
    computed as the maximum population density within the grid spacing or an explicit grid_range. We then left-join the Jambeck mismanaged
    plastic waste data to compute the total mismanaged plastic waste in kg/day per coastal grid cell.


    Parameters
    ----------
    lats_coast, lons_coast : array-like
        Paired one-dimensional latitude and longitude coordinates of coastal cells
        on a regular latitude/longitude grid.
    gpw_filepath : str
        File path to the 'Gridded Population of the World (GPW)' dataset. Can be downloaded from doi.org/10.7927/H49C6VHW
    delta_lat, delta_lon : float
        Latitude and longitude grid spacing in degrees, respectively.
    distance_threshhold : float, optional
        The threshhold distance used to find coastal grid cells associated to Natural Earth vector vertices, by default 50
    grid_range : float, optional
        Search radius in degrees in both directions. By default, use delta_lat
        and delta_lon for the latitude and longitude search radii respectively.
    gpw_column_name : str, optional
        The GPW population-density variable name, by default the 2.5-arc-minute
        GPW v4.11 population-density variable.
    gpw_raster_number : int, optional
        The raster number of the dataset to use. When using the GPW v4.11 data, raster = 4 provides the 2020 population density.
    jambeck_filepath : str
        The filepath to the Jambeck Excel dataset.

    Returns
    -------
    coastal_density_mpw_df
        A pandas dataframe containing the coastal grid cells, associated countries, and associated mismanaged plastic waste in kg/day.
    """
    lats_coast = np.asarray(lats_coast)
    lons_coast = np.asarray(lons_coast)
    if lats_coast.ndim != 1 or lons_coast.ndim != 1 or lats_coast.shape != lons_coast.shape:
        raise ValueError("lats_coast and lons_coast must be one-dimensional arrays of equal length")
    if not np.isfinite(delta_lat) or not np.isfinite(delta_lon) or delta_lat <= 0 or delta_lon <= 0:
        raise ValueError("grid spacings must be finite and positive")

    lat_range = delta_lat if grid_range is None else grid_range
    lon_range = delta_lon if grid_range is None else grid_range

    # Open the Natural Earth coastline vector dataset
    shpfilename = shpreader.natural_earth(resolution='50m',
                                          category='cultural',
                                          name='admin_0_countries')

    reader = shpreader.Reader(shpfilename)
    countries = reader.records()

    # Open the GPW dataset, and set NaNs to zeros (i.e. zero population density in the ocean)
    gpw = xr.open_dataset(gpw_filepath)
    gpw = gpw.fillna(0.)
    gpw_density = gpw[gpw_column_name].sel(raster=gpw_raster_number)

    # Approximate the area of each latitude/longitude grid cell in km².
    earth_radius_km = 6371.
    latitudes_rad = np.deg2rad(lats_coast)
    coastal_cell_areas = (
        earth_radius_km**2
        * np.deg2rad(delta_lon)
        * (
            np.sin(latitudes_rad + np.deg2rad(delta_lat / 2))
            - np.sin(latitudes_rad - np.deg2rad(delta_lat / 2))
        )
    )

    # Loop through all countries from Natural Earth dataset
    coastal_density_list = []
    for country in tqdm(countries, total=len(reader), desc="Countries", unit="country"):
        # Country information
        continent = country.attributes['CONTINENT']
        region_un = country.attributes['REGION_UN']
        subregion = country.attributes['SUBREGION']
        country_name = country.attributes['NAME_LONG']

        # Extract longitude and latitude of the coastal point
        country_coords = get_coords_from_polygon(country.geometry)
        country_lons, country_lats = country_coords[:, 0], country_coords[:, 1]

        # Loop through country points to find coastal points within distance_threshhold km
        all_coastal_indices = []
        for i in range(len(country_lons)):
            distances = distance(np.repeat(country_lons[i], len(lons_coast)), np.repeat(country_lats[i], len(lats_coast)), lons_coast, lats_coast)
            coastal_indices = np.where(distances <= distance_threshhold)[0]  # Coastal indices are those that are within the thresshold distance
            all_coastal_indices.append(coastal_indices)

        # Concatenate into one list and identify the unique coastal cells
        coastal_indices = [indices for indices in all_coastal_indices if indices.size]
        all_coastal_indices = (
            np.unique(np.hstack(coastal_indices))
            if coastal_indices
            else np.array([], dtype=int)
        )

        # For all coastal points assigned to the country, find the maximum population density around that point
        country_coastal_density_list = []
        for i in range(len(all_coastal_indices)):
            coastal_id = all_coastal_indices[i]
            coastal_point = [lons_coast[coastal_id], lats_coast[coastal_id]]
            coastal_cell_area = coastal_cell_areas[coastal_id]

            # GPW longitude is ascending and latitude is descending.
            population_density = gpw_density.sel(
                longitude=slice(coastal_point[0] - lon_range, coastal_point[0] + lon_range),
                latitude=slice(coastal_point[1] + lat_range, coastal_point[1] - lat_range),
            ).max()
            population_density = np.float32(population_density.item())

            country_coastal_density_list.append({'Continent': continent,
                                                 'Region': region_un,
                                                 'Subregion': subregion,
                                                 'Country': country_name,
                                                 'Longitude': coastal_point[0],
                                                 'Latitude': coastal_point[1],
                                                 'Area[km2]': coastal_cell_area,
                                                 'PopulationDensity': population_density})

        country_coastal_density_df = pd.DataFrame.from_records(country_coastal_density_list)
        coastal_density_list.append(country_coastal_density_df)

    # Concatenate all the information into one dataframe
    coastal_density_df = pd.concat(coastal_density_list)

    # The unsupported workbook extension is irrelevant when reading without saving.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore',
            message='^Unknown extension is not supported and will be removed$',
            category=UserWarning,
            module=r'^openpyxl\.worksheet\._reader$',
        )
        MPW = pd.read_excel(jambeck_filepath, 'Jambeck et al. (2014)')

    # Perform some data cleaning steps
    # 1. Rename the columns to make it easier to work with
    MPW = MPW.rename(columns={'Economic status1': 'Economic status',
                              'Mismanaged plastic waste [kg/person/day]7': 'Mismanaged plastic waste [kg/person/day]'})

    # 2. Keep rows with country names and retain missing numeric values as NaN.
    MPW = MPW[MPW['Country'].notna() & (MPW['Country'] != '')].copy()
    MPW['Economic status'] = MPW['Economic status'].astype(object).fillna('')

    # 3. Remove all sub/superscripts and standardise the 'and' and ampersands.
    MPW['Country'] = MPW['Country'].replace(regex='[0-9]', value='').str.replace('&', 'and')

    # 4. Manually rename some countries to match the Natural Earth Dataset
    MPW['Country'] = MPW['Country'].replace('Brunei', 'Brunei Darussalam')
    MPW['Country'] = MPW['Country'].replace('Curacao', 'Curaçao')
    MPW['Country'] = MPW['Country'].replace('Congo, Dem rep. of', 'Democratic Republic of the Congo')
    MPW['Country'] = MPW['Country'].replace('Korea, North', 'Dem. Rep. Korea')
    MPW['Country'] = MPW['Country'].replace('Korea, South (Republic of Korea)', 'Republic of Korea')
    MPW['Country'] = MPW['Country'].replace('Burma/Myanmar', 'Myanmar')
    MPW['Country'] = MPW['Country'].replace('Micronesia', 'Federated States of Micronesia')
    MPW['Country'] = MPW['Country'].replace('Faroe Islands', 'Faeroe Islands')
    MPW['Country'] = MPW['Country'].replace('Falkland Islands', 'Falkland Islands / Malvinas')
    MPW['Country'] = MPW['Country'].replace('Cote d\'Ivoire', 'Côte d\'Ivoire')
    MPW['Country'] = MPW['Country'].replace('East Timor', 'Timor-Leste')
    MPW['Country'] = MPW['Country'].replace('Russia', 'Russian Federation')
    MPW['Country'] = MPW['Country'].replace('Saint Pierre', 'Saint Pierre and Miquelon')
    MPW['Country'] = MPW['Country'].replace('Congo Rep of', 'Republic of the Congo')
    MPW['Country'] = MPW['Country'].replace('Palestine (Gaza Strip is only part on the coast)', 'Palestine')
    MPW['Country'] = MPW['Country'].replace('Saint Maarten, DWI', 'Sint Maarten')
    MPW['Country'] = MPW['Country'].replace('USVI', 'United States Virgin Islands')
    MPW['Country'] = MPW['Country'].replace('Sao Tome and Principe', 'São Tomé and Principe')

    # TODO: Sort out these countries...
    # Below commented out because it obviously doubles up rows when left-joining.
    # MPW['Country'] = MPW['Country'].replace('Northern Cyprus', 'Cyprus') # Combines the two sets
    # MPW['Country'] = MPW['Country'].replace('Gibraltar', 'United Kingdom') # Add to UK
    # MPW['Country'] = MPW['Country'].replace('French Guiana', 'France')
    # MPW['Country'] = MPW['Country'].replace('Guadeloupe', 'France')
    # MPW['Country'] = MPW['Country'].replace('Martinique', 'France')
    # MPW['Country'] = MPW['Country'].replace('Christmas Island', 'Australia')
    # MPW['Country'] = MPW['Country'].replace('Reunion', 'France')
    # MPW['Country'] = MPW['Country'].replace('Netherlands Antilles', 'Netherlands')

    # Combine the coastal cell density data with the mismanaged plastic waste data, performing a left-join on the country column
    coastal_density_mpw_df = pd.merge(coastal_density_df, MPW[['Country', 'Economic status', 'Mismanaged plastic waste [kg/person/day]']], on="Country", how="left")

    # Compute the mismanaged plastic waste in units of kg/day
    coastal_density_mpw_df['MPW_Cell'] = coastal_density_mpw_df['Area[km2]']*coastal_density_mpw_df['PopulationDensity']*coastal_density_mpw_df['Mismanaged plastic waste [kg/person/day]']

    return coastal_density_mpw_df


def create_rivers_meijer_release_map(
    lats_coast,
    lons_coast,
    river_dirpath
):
    """
    Description
    ----------

    A function to create a particle release map based on the rivers mismanaged plastic waste data from Meijer et al. (2021).
    TODO: More description


    Parameters
    ----------
    lats_coast, lons_coast : array-like
        Paired one-dimensional latitude and longitude coordinates of coastal cells.
    river_dirpath : str
        Directory path to the Meijer et al. (2021) dataset. This dataset can be downloaded here: https://figshare.com/articles/dataset/Supplementary_data_for_More_than_1000_rivers_account_for_80_of_global_riverine_plsatic_emissions_into_the_ocean_/14515590

    Returns
    -------
    river_emissions_df
        A dataset containing the coastal cells associated with plastic emissions from rivers.
    """
    lats_coast = np.asarray(lats_coast)
    lons_coast = np.asarray(lons_coast)
    if lats_coast.ndim != 1 or lons_coast.ndim != 1 or lats_coast.shape != lons_coast.shape:
        raise ValueError("lats_coast and lons_coast must be one-dimensional arrays of equal length")
    if not lats_coast.size:
        raise ValueError("at least one coastal cell is required")

    # Load Meijer Data
    data = gpd.read_file(river_dirpath)

    lon_river = data.geometry.x
    lat_river = data.geometry.y
    output_river = data['dots_exten'].values  # in tonnes per year

    # Load Natural Earth dataset for attaching country information to river source
    shpfilename = shpreader.natural_earth(resolution='50m',
                                          category='cultural',
                                          name='admin_0_countries')
    reader = shpreader.Reader(shpfilename)
    countries = reader.records()

    countries_list = []
    for country in countries:
        continent = country.attributes['CONTINENT']
        region_un = country.attributes['REGION_UN']
        subregion = country.attributes['SUBREGION']
        country_name = country.attributes['NAME_LONG']

        country_coords = get_coords_from_polygon(country.geometry)
        country_lons, country_lats = country_coords[:, 0], country_coords[:, 1]

        country_df = pd.DataFrame({'Continent': np.repeat(continent, len(country_lons)),
                                   'Region': np.repeat(region_un, len(country_lons)),
                                   'Subregion': np.repeat(subregion, len(country_lons)),
                                   'Country': np.repeat(country_name, len(country_lons)),
                                   'Longitude': country_lons,
                                   'Latitude': country_lats})
        countries_list.append(country_df)
    coastal_df = pd.concat(countries_list)

    # Create river emissions dataset
    river_emissions_list = []

    for lon, lat, output in tqdm(zip(lon_river, lat_river, output_river),
                                 total=len(lon_river), desc="Rivers", unit="river"):
        # Find closest coastal cell
        distances = distance(np.repeat(lon, len(lons_coast)), np.repeat(lat, len(lats_coast)), lons_coast, lats_coast)
        closest_coast_id = np.argmin(distances)

        # Find closest country point to river point to assign country information
        distances_country = distance(np.repeat(lon, len(coastal_df['Longitude'])),
                                     np.repeat(lat, len(coastal_df['Latitude'])),
                                     coastal_df['Longitude'],
                                     coastal_df['Latitude'])
        closest_country_id = np.argmin(distances_country)

        river_emissions_list.append({'Continent': coastal_df['Continent'].iloc[closest_country_id],
                                     'Region': coastal_df['Region'].iloc[closest_country_id],
                                     'Subregion': coastal_df['Subregion'].iloc[closest_country_id],
                                     'Country': coastal_df['Country'].iloc[closest_country_id],
                                     'Longitude': lons_coast[closest_coast_id],
                                     'Latitude': lats_coast[closest_coast_id],
                                     'Emissions': output})
    river_emissions_df = pd.DataFrame.from_records(river_emissions_list)

    return river_emissions_df


def create_fisheries_gfwv2_release_map(lats_ocean, lons_ocean, fisheries_dirpath):
    """
    Description
    ----------

    Create a particle release map from Global Fishing Watch data, mapping each
    fishing location to the nearest supplied ocean grid cell.


    Parameters
    ----------
    lats_ocean, lons_ocean : array-like
        Paired one-dimensional latitude and longitude coordinates of ocean cells.
    fisheries_dirpath : str or path-like
        Directory containing the Global Fishing Watch v2 fleet files.

    Returns
    -------
    model_agg_data_fisheries_info
        A dataframe of fishing hours aggregated at ocean grid cells.

    """
    lats_ocean = np.asarray(lats_ocean)
    lons_ocean = np.asarray(lons_ocean)
    if lats_ocean.ndim != 1 or lons_ocean.ndim != 1 or lats_ocean.shape != lons_ocean.shape:
        raise ValueError("lats_ocean and lons_ocean must be one-dimensional arrays of equal length")
    if not lats_ocean.size:
        raise ValueError("at least one ocean cell is required")

    # Sort all the fisheries files
    fisheries_files = sorted(glob.glob(os.path.join(fisheries_dirpath, 'fleet*2020', '*')))

    # Load Global Fishing Watch data and concatenate into one
    data_fisheries = []
    for file_ in fisheries_files:
        data_fisheries_day = pd.read_csv(file_)
        data_fisheries_day = data_fisheries_day[data_fisheries_day['fishing_hours'] > 0]
        data_fisheries.append(data_fisheries_day)

    data_fisheries = pd.concat(data_fisheries, axis=0, ignore_index=True)

    # Aggregate by location, flag, geartype, and date
    agg_data_fisheries = data_fisheries.groupby(['cell_ll_lat', 'cell_ll_lon', 'flag', 'geartype', 'date'])['fishing_hours'].agg('sum').reset_index()

    # Aggregate by location, flag, geartype, and month
    agg_data_fisheries['date'] = pd.to_datetime(agg_data_fisheries['date'])
    agg_data_fisheries['month'] = agg_data_fisheries['date'].values.astype('datetime64[M]')
    agg_data_fisheries = agg_data_fisheries.groupby(['cell_ll_lat', 'cell_ll_lon', 'flag', 'geartype', 'month'])['fishing_hours'].agg('sum').reset_index()

    # Load in the Natural Earth vector dataset
    shpfilename = shpreader.natural_earth(resolution='50m',
                                          category='cultural',
                                          name='admin_0_countries')
    reader = shpreader.Reader(shpfilename)
    countries = reader.records()

    countries_list = []
    for country in countries:
        continent = country.attributes['CONTINENT']
        region_un = country.attributes['REGION_UN']
        subregion = country.attributes['SUBREGION']
        country_name = country.attributes['NAME_LONG']
        country_flag = country.attributes['ISO_A3']

        # Where the Natural Earth dataset doesn't match the ISO standard (e.g. France), use the SU_A3 column
        if country_flag == '-99':
            country_flag = country.attributes['SU_A3']

        countries_list.append({'Continent': continent,
                               'Region': region_un,
                               'Subregion': subregion,
                               'Country': country_name,
                               'flag': country_flag})
    countries_df = pd.DataFrame.from_records(countries_list)

    # Match flag to country attributes from the Natural Earth dataset, and cleanup column names
    agg_data_fisheries_info = pd.merge(agg_data_fisheries, countries_df, on='flag', how='left')
    agg_data_fisheries_info = agg_data_fisheries_info.rename(
        columns={
            'cell_ll_lat': 'Latitude',
            'cell_ll_lon': 'Longitude',
            'flag': 'Flag',
            'geartype': 'Geartype',
            'month': "Month"
        }
    )

    # Create a smaller dataset where the fishing hours are matched to the model grid
    model_agg_data_fisheries_info = agg_data_fisheries_info.copy(deep=True)
    # A list of ocean grid points
    ocean_points = np.column_stack((lons_ocean, lats_ocean))

    # Find the closest ocean cell to the fisheries data
    fishing_points = np.array(model_agg_data_fisheries_info[['Longitude', 'Latitude']])
    _, indices = spatial.KDTree(ocean_points).query(fishing_points)

    mapped_ocean_points = ocean_points[indices]

    # Add these mapped points to the fisheries data as extra columns
    model_agg_data_fisheries_info.insert(0, "ModelLongitude", mapped_ocean_points[:, 0])
    model_agg_data_fisheries_info.insert(1, "ModelLatitude", mapped_ocean_points[:, 1])

    # Create a data set where longitude and latitude are from the model
    model_agg_data_fisheries_info = model_agg_data_fisheries_info.groupby(['ModelLongitude', 'ModelLatitude', 'Flag', 'Geartype', 'Month', 'Continent', 'Region', 'Subregion', 'Country'])['fishing_hours'].agg('sum').reset_index()
    model_agg_data_fisheries_info = model_agg_data_fisheries_info.rename(columns={'ModelLatitude': 'Latitude', 'ModelLongitude': 'Longitude'})

    # Return model datasets
    return model_agg_data_fisheries_info


def create_global_concentrations_kaandorp_release_map(lats_coast, lons_coast, lats_ocean, lons_ocean,
                                                      kaandorp_filepath, distance_thresshold=50.):
    """
    Description
    ----------

    A function to create a particle release map based on the global concentrations data produced by [@Kaandorp2023].
    We match this data to the model coastal and ocean cells for a better coverage release.
    We use only the 2020 data for all plastic class sizes, and for the ocean cells we only use the surface 0-5m depth.

    Parameters
    ----------
    lats_coast, lons_coast : array-like
        Paired one-dimensional latitude and longitude coordinates of coastal cells.
    lats_ocean, lons_ocean : array-like
        Paired one-dimensional latitude and longitude coordinates of ocean cells.
    kaandorp_filepath : str or path-like
        File path to the Kaandorp concentration dataset. Can be downloaded from https://data.up.ethz.ch/shared/AtlantECO/MAPS/Global_plastic_mass_budget_Kaandorp_et_al_2023/
    distance_thresshold : float, optional
        Maximum distance in kilometres from a coastal cell to a beach observation.

    Returns
    -------
    concentration_df : pandas.DataFrame
        Beach and ocean concentrations mapped to the supplied grid coordinates.
    """
    lats_coast, lons_coast = np.asarray(lats_coast), np.asarray(lons_coast)
    lats_ocean, lons_ocean = np.asarray(lats_ocean), np.asarray(lons_ocean)
    for label, lats, lons in (('coastal', lats_coast, lons_coast), ('ocean', lats_ocean, lons_ocean)):
        if lats.ndim != 1 or lons.ndim != 1 or lats.shape != lons.shape:
            raise ValueError(f"{label} latitude and longitude arrays must be one-dimensional and of equal length")
        if not np.isfinite(lats).all() or not np.isfinite(lons).all():
            raise ValueError(f"{label} latitude and longitude coordinates must be finite")
    if not np.isfinite(distance_thresshold) or distance_thresshold < 0:
        raise ValueError("distance_thresshold must be finite and non-negative")

    # Load in the data and select year 2020, all plastic sizes, and for ocean concentrations take the surface layer
    ds = xr.open_dataset(kaandorp_filepath)
    beach = ds['concentration_beach_mass_log10'].sel({'size_nominal': 'all', 'time': 2020})
    ocean = ds['concentration_mass_log10'].sel({'size_nominal': 'all', 'time': 2020, 'depth': '0 - <5'})

    # Tackle the beach concentrations first:
    # Create a list of lons, lats, concentration values
    lon_beach = beach.lon_beach.values
    lat_beach = beach.lat_beach.values
    conc_beach = np.power(10, beach.values)  # beach.values are in log10 form

    # Load Natural Earth dataset for attaching country information to beach source
    shpfilename = shpreader.natural_earth(resolution='50m',
                                          category='cultural',
                                          name='admin_0_countries')
    reader = shpreader.Reader(shpfilename)
    countries = reader.records()

    countries_list = []
    for country in countries:
        continent = country.attributes['CONTINENT']
        region_un = country.attributes['REGION_UN']
        subregion = country.attributes['SUBREGION']
        country_name = country.attributes['NAME_LONG']

        country_coords = get_coords_from_polygon(country.geometry)
        country_lons, country_lats = country_coords[:, 0], country_coords[:, 1]

        country_df = pd.DataFrame({'Continent': np.repeat(continent, len(country_lons)),
                                   'Region': np.repeat(region_un, len(country_lons)),
                                   'Subregion': np.repeat(subregion, len(country_lons)),
                                   'Country': np.repeat(country_name, len(country_lons)),
                                   'Longitude': country_lons,
                                   'Latitude': country_lats})
        countries_list.append(country_df)
    coastal_df = pd.concat(countries_list)

    # Create coastal concentrations dataset
    coast_concentration_list = []
    for i, (lon, lat) in enumerate(zip(lons_coast, lats_coast)):
        # Find the closest beach concentration
        distances = distance(np.repeat(lon, len(lon_beach)), np.repeat(lat, len(lat_beach)), lon_beach, lat_beach)
        closest_beach_id = np.argmin(distances)
        if distances[closest_beach_id] > distance_thresshold:  # skip coastal grid cells not within a threshhold from a littered beach
            continue
        else:
            # Find the closest country point to the coastal cell to assign country information
            distances_country = distance(np.repeat(lon, len(coastal_df['Longitude'])),
                                         np.repeat(lat, len(coastal_df['Latitude'])),
                                         coastal_df['Longitude'],
                                         coastal_df['Latitude'])
            closest_country_id = np.argmin(distances_country)

            coast_concentration_list.append({'Continent': coastal_df['Continent'].iloc[closest_country_id],
                                             'Region': coastal_df['Region'].iloc[closest_country_id],
                                             'Subregion': coastal_df['Subregion'].iloc[closest_country_id],
                                             'Country': coastal_df['Country'].iloc[closest_country_id],
                                             'Longitude': lon,
                                             'Latitude': lat,
                                             'Concentration': conc_beach[closest_beach_id],
                                             'ConcentrationType': 'Beach'})

    columns = ['Continent', 'Region', 'Subregion', 'Country', 'Longitude', 'Latitude', 'Concentration', 'ConcentrationType']
    coast_concentration_df = pd.DataFrame.from_records(coast_concentration_list, columns=columns)

    # Now tackle the surface ocean concentrations:
    conc_ocean = np.power(10, ocean.values)  # Values are in log10 space

    # Function to interpolate the ocean concentrations
    f_interp_conc_ocean = RegularGridInterpolator((ocean.lon, ocean.lat), conc_ocean.T, method='nearest', bounds_error=False, fill_value=None)

    # Interpolate the ocean concentrations to the model grid cells
    interp_conc_ocean = f_interp_conc_ocean((lons_ocean, lats_ocean))

    # Create ocean concentration dataset where values are non-NaN
    non_nan_id = ~np.isnan(interp_conc_ocean)
    ocean_concentration_list = []
    for i in np.where(non_nan_id)[0]:
        ocean_concentration_list.append({'Continent': 'N/A',
                                         'Region': 'N/A',
                                         'Subregion': 'N/A',
                                         'Country': 'N/A',
                                         'Longitude': lons_ocean[i],
                                         'Latitude': lats_ocean[i],
                                         'Concentration': interp_conc_ocean[i],
                                         'ConcentrationType': 'Ocean'})
    ocean_concentration_df = pd.DataFrame.from_records(ocean_concentration_list, columns=columns)

    # Combine the two beach and ocean datasets
    concentration_df = pd.concat([ocean_concentration_df, coast_concentration_df])

    return concentration_df


if __name__ == "__main__":
    # dataset_id = "cmems_mod_arc_phy_anfc_6km_detided"
    dataset_id = "cmems_mod_glo_phy_anfc_0.083deg"
    print("Using Copernicus marine dataset:", dataset_id)

    settings = load_settings(f"/Users/erik/Codes/plasticparcels/docs/examples/{dataset_id}.json")

    INPUTDIR = "/Users/erik/Downloads/"
    gpw_filepath = INPUTDIR + "gpw-v4-population-density-rev11_totpop_2pt5_min_nc/gpw_v4_population_density_rev11_2pt5_min.nc"
    jambeck_filepath = INPUTDIR + "1260352_supportingfile_suppl._excel_seq1_v1.xlsx"
    river_dirpath = INPUTDIR + 'Meijer2021_midpoint_emissions/'
    fisheries_dirpath = INPUTDIR + 'globalfishingwatsch_fleet-monthly-csvs-10-v3/'
    kaandorp_file = INPUTDIR + "AtlantECO-MAPS_Global_plastic_mass_budget_Kaandorp_etal_2023.nc"

    OUTPUT_DIR = Path(__file__).resolve().parents[2] / "input_data" / dataset_id
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    varname = settings['ocean']['bathymetry_variables']['bathymetry']
    ds = copernicusmarine.open_dataset(
        dataset_id=settings['ocean']['dataset_id']['bathymetry'],
        variables=[varname],
    )

    # Determine the ocean grid cell coordinates
    mask_land = ~ ds[varname].notnull()
    ocean_lat_indices, ocean_lon_indices = np.where(~mask_land.values)
    lats_ocean = mask_land['latitude'].data[ocean_lat_indices]
    lons_ocean = mask_land['longitude'].data[ocean_lon_indices]


    # Determine the coastal grid cell coordinates
    mask_coast = ~mask_land & (
        mask_land.shift(latitude=1, fill_value=False)
        | mask_land.shift(latitude=-1, fill_value=False)
        | mask_land.roll(longitude=1, roll_coords=False)
        | mask_land.roll(longitude=-1, roll_coords=False)
    )

    coastal_lat_indices, coastal_lon_indices = np.where(mask_coast.values)
    lats_coast = mask_coast['latitude'].data[coastal_lat_indices]
    lons_coast = mask_coast['longitude'].data[coastal_lon_indices]
    delta_lat, delta_lon = _grid_spacing(mask_coast)

    # Create the coastal MPW release map using the Jambeck dataset and GPW population density data
    coastal_density_mpw_df = create_coastal_mpw_jambeck_release_map(
        lats_coast, lons_coast, gpw_filepath, delta_lat, delta_lon,
        jambeck_filepath=jambeck_filepath,
        distance_threshhold=50.,
        gpw_column_name='Population Density, v4.11 (2000, 2005, 2010, 2015, 2020): 2.5 arc-minutes',
        gpw_raster_number=4,
    )
    coastal_density_mpw_df.to_parquet(OUTPUT_DIR / f"coastal_population_MPW_{dataset_id}.parquet")

    # Create the river MPW release map using the Meijer dataset and GPW population density data
    river_emissions_df = create_rivers_meijer_release_map(lats_coast, lons_coast, river_dirpath=river_dirpath)
    river_emissions_df.to_parquet(OUTPUT_DIR / f"river_emissions_{dataset_id}.parquet")

    # Create the global fishing watch release map using the GFW v3 dataset
    model_agg_data_fisheries_info = create_fisheries_gfwv2_release_map(lats_ocean, lons_ocean, fisheries_dirpath=fisheries_dirpath)
    model_agg_data_fisheries_info.to_parquet(OUTPUT_DIR / f"fisheries_{dataset_id}.parquet")

    # Create the global concentrations release map using the Kaandorp dataset
    concentration_dataset = create_global_concentrations_kaandorp_release_map(
        lats_coast, lons_coast, lats_ocean, lons_ocean, kaandorp_file, distance_thresshold=50.
    )
    concentration_dataset.to_parquet(OUTPUT_DIR / f"global_concentrations_{dataset_id}.parquet")
