"""
Script to download NYC TLC Yellow Taxi data.

Downloads parquet files from the official TLC data repository
for the years needed: 2011, 2012 (training) and 2013 (validation).

Data source:
    https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

Usage:
    python data/download.py

TODO:
    - implement download for each month of 2011, 2012, 2013
    - concatenate monthly files into yearly parquet files
    - save to data/raw/
"""

import os
import requests

RAW_DIR = "data/raw"
BASE_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data"

YEARS_MONTHS = {
    2011: range(1, 13),
    2012: range(1, 13),
    2013: range(1, 13),
}


def download_month(year: int, month: int, output_dir: str):
    """Download a single month of Yellow Taxi data."""
    filename = f"yellow_tripdata_{year}-{month:02d}.parquet"
    url = f"{BASE_URL}/{filename}"
    output_path = os.path.join(output_dir, filename)

    if os.path.exists(output_path):
        print(f"Already downloaded: {filename}")
        return

    print(f"Downloading: {filename} ...")
    # TODO: implement download logic
    # response = requests.get(url, stream=True)
    # with open(output_path, "wb") as f:
    #     for chunk in response.iter_content(chunk_size=8192):
    #         f.write(chunk)
    print(f"Done: {filename}")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    for year, months in YEARS_MONTHS.items():
        for month in months:
            download_month(year, month, RAW_DIR)


if __name__ == "__main__":
    main()
