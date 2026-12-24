from plasticparcels.constructors import *  # noqa
from plasticparcels.particlefile import *  # noqa
from plasticparcels.utils import *  # noqa
import logging
import warnings

# Suppress copernicusmarine logging messages
logging.getLogger("copernicusmarine").setLevel(logging.ERROR)

# Suppress specific warnings from shapely creation functions
warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in create_collection",
    category=RuntimeWarning,
    module=r"shapely\.creation",
)
try:
    from plasticparcels._version_setup import __version__  # noqa
except ModuleNotFoundError:
    __version__ = "unknown"
