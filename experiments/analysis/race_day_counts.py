"""Check the three Saturday observations used in the Lab 1 report."""

import argparse
import csv
from datetime import date, datetime
import hashlib
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
import unicodedata
from urllib.request import Request, urlopen


DATA_URL = (
    "https://admin.opendata.az/dataset/66051a52-1172-4c59-8ea2-1062562c991f/"
    "resource/01d12a6f-c4d9-4bb3-a0e2-01b244ca9c00/download/passenger-2026.csv"
)
RAW_PATH = Path(__file__).resolve().parents[2] / "data/raw/passenger-2026.csv"
DAYS = (date(2026, 9, 12), date(2026, 9, 19), date(2026, 9, 26))
STATIONS = ("Sahil", "İçərişəhər")


def station_key(name: str) -> str:
    letters = unicodedata.normalize("NFKD", name.casefold())
    return "".join(letter for letter in letters if letter.isalpha())


def read_counts(payload: bytes) -> dict[tuple[str, date], int]:
    source = StringIO(payload.decode("utf-8-sig"), newline="")
    delimiter = csv.Sniffer().sniff(source.read(4096), delimiters=",;\t").delimiter
    source.seek(0)
    rows = csv.reader(source, delimiter=delimiter)
    header = next(rows, [])
    if len(header) < 3 or tuple(value.strip() for value in header[1:3]) != (
        "Stansiya", "Gündəlik gediş sayı"
    ):
        raise ValueError("Unexpected column names in the source CSV")

    stations = {station_key(name): name for name in STATIONS}
    stations["icherisheher"] = "İçərişəhər"
    counts = {}
    for row in rows:
        if len(row) < 3:
            continue
        station = stations.get(station_key(row[1]))
        if station is None:
            continue
        raw_day = row[0].strip().partition(" ")[0]
        if "." in raw_day:
            day = datetime.strptime(raw_day, "%d.%m.%Y").date()
        else:
            day = date.fromisoformat(raw_day)
        if day not in DAYS:
            continue
        key = station, day
        count = int(row[2])
        if key in counts or count < 0:
            raise ValueError(f"Duplicate or invalid count for {key[0]} on {day}")
        counts[key] = count

    missing = [(station, day) for station in STATIONS for day in DAYS if (station, day) not in counts]
    if missing:
        raise ValueError(f"Missing station-day rows: {missing}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch the CSV if absent")
    args = parser.parse_args()

    try:
        needs_download = args.download and not RAW_PATH.exists()
        if needs_download:
            request = Request(DATA_URL, headers={"User-Agent": "Baku-RaceFlow-course-project/1.0"})
            with urlopen(request, timeout=30) as response:
                payload = response.read()
        else:
            payload = RAW_PATH.read_bytes()
        counts = read_counts(payload)
        if needs_download:
            RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=RAW_PATH.parent, delete=False) as destination:
                staged = Path(destination.name)
            try:
                staged.write_bytes(payload)
                if RAW_PATH.exists():
                    payload = RAW_PATH.read_bytes()
                    counts = read_counts(payload)
                else:
                    staged.replace(RAW_PATH)
            finally:
                staged.unlink(missing_ok=True)
    except FileNotFoundError:
        parser.exit(1, "CSV missing. Run with --download or place the original CSV in data/raw/.\n")
    except (OSError, csv.Error, ValueError) as error:
        parser.exit(1, f"Cannot read the metro observations: {error}\n")

    print(f"Source: {DATA_URL}")
    print(f"Raw SHA-256: {hashlib.sha256(payload).hexdigest()}")
    print("Station | 2026-09-12 | 2026-09-19 | 2026-09-26 (race) | vs prior Saturday mean")
    for station in STATIONS:
        first, second, race = (counts[station, day] for day in DAYS)
        baseline = (first + second) / 2
        change = f"{(race / baseline - 1):+.1%}" if baseline else "undefined"
        print(f"{station} | {first} | {second} | {race} | {change}")
    print("Units: station entries per calendar day. Comparison is descriptive.")


if __name__ == "__main__":
    main()
