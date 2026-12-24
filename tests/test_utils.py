import numpy as np

from plasticparcels.utils import distance


def test_distance_mixed_precision_near_antipodes():
    lon1 = np.array([-132.11624265655084, 0.0, 0.0])
    lat1 = np.array([-12.466053811766596, 0.0, 0.0])
    lon2 = np.array([47.88376, 0.0, 90.0], dtype=np.float32)
    lat2 = np.array([12.466054, 0.0, 0.0], dtype=np.float32)

    with np.errstate(invalid="raise"):
        distances = distance(lon1, lat1, lon2, lat2)

    np.testing.assert_allclose(distances, [np.pi * 6371, 0.0, np.pi * 6371 / 2], rtol=1e-6)
