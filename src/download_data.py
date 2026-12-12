"""Step 0: download the UCI household power dataset into the data/ folder.

Run:  python src/download_data.py
"""
import urllib.request
import zipfile
from pathlib import Path

# Public dataset from the UCI Machine Learning Repository (id 235)
URL = ("https://archive.ics.uci.edu/static/public/235/"
       "individual+household+electric+power+consumption.zip")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
ZIP_PATH = DATA_DIR / "household_power.zip"
TXT_PATH = DATA_DIR / "household_power_consumption.txt"


def main():
    DATA_DIR.mkdir(exist_ok=True)

    # Skip the download if we already have the text file
    if TXT_PATH.exists():
        print(f"Already downloaded: {TXT_PATH}")
        return

    print("Downloading (about 20 MB)...")
    urllib.request.urlretrieve(URL, ZIP_PATH)

    # The zip contains one file: household_power_consumption.txt
    with zipfile.ZipFile(ZIP_PATH) as z:
        z.extractall(DATA_DIR)

    print(f"Saved: {TXT_PATH}")


if __name__ == "__main__":
    main()
