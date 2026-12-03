# Milky Way One forecast data

Builds the cloud forecast used by Milky Way One Astro Weather, four times a day, and publishes it on GitHub Pages at
`https://davidmagro.github.io/milky-way-one-weather/wx/`.

- `wx/<model>/<lat>/<lon>.json`: GFS and ECMWF AIFS low, mid and high cloud for Australia (scripts/build_tiles.py)
- `wx/map/`: the Australia and New Zealand cloud map, in 3-hourly chunks (scripts/build_map.py)

Sources, both free and open for commercial use:
- GFS, NOAA, public domain (noaa-gfs-bdp-pds on AWS)
- ECMWF AIFS, ECMWF open data, CC BY 4.0 (ecmwf-forecasts on AWS)

This repository is public so GitHub Actions runs at no cost. It holds no keys or secrets.
