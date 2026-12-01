"""Offline, approximate locality lookup for image coordinates."""

import math
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _offline_geocoder():
    try:
        import reverse_geocode
    except ImportError as exc:
        raise RuntimeError(
            "Offline geocoding requires the AI dependencies; install them with "
            "poetry install --extras ai"
        ) from exc

    class OfflineGeocodeData(reverse_geocode.GeocodeData):
        def _extract(self, local_filename, min_population):
            if not Path(local_filename).is_file():
                raise RuntimeError(
                    "The offline GeoNames dataset is missing; reinstall the AI dependencies."
                )
            return super()._extract(local_filename, min_population)

        def _download_geocode(self):
            raise RuntimeError(
                "The offline GeoNames dataset is missing; reinstall the AI dependencies."
            )

    return OfflineGeocodeData()


def nearest_locality(coordinates):
    latitude, longitude = coordinates
    result = _offline_geocoder().query([coordinates])[0]
    city = result.get("city")
    country = result.get("country")
    if not isinstance(city, str) or not city.strip() or not isinstance(country, str) or not country.strip():
        raise ValueError("Offline geocoder returned an incomplete locality")
    region = result.get("state")
    if region is not None and not isinstance(region, str):
        raise ValueError("Offline geocoder returned an invalid region")
    try:
        place_latitude = float(result["latitude"])
        place_longitude = float(result["longitude"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Offline geocoder returned invalid locality coordinates") from exc
    if (not math.isfinite(place_latitude) or not math.isfinite(place_longitude)
            or not -90 <= place_latitude <= 90 or not -180 <= place_longitude <= 180):
        raise ValueError("Offline geocoder returned invalid locality coordinates")
    lat1, lat2 = math.radians(latitude), math.radians(place_latitude)
    delta_lat = lat2 - lat1
    delta_lon = math.radians(place_longitude - longitude)
    haversine = math.sin(delta_lat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2) ** 2
    distance = 6371.0 * 2 * math.asin(math.sqrt(min(1.0, haversine)))
    parts = []
    for part in (city, region, country):
        if part and part.strip() and part.strip().casefold() not in {p.casefold() for p in parts}:
            parts.append(part.strip())
    return f"{', '.join(parts)} (approximately {distance:.1f} km from the GPS coordinates)"
