"""Extract the Lab 6 analysis tables from unchanged public-source snapshots."""

from collections import defaultdict
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw/lw6"
CLEAN = ROOT / "data/clean/lw6"
PERIODS = {f"({hh:02}:{mm:02}:00)": offset for (hh, mm), offset in
           zip(((15, 30), (16, 0), (16, 30), (17, 0), (17, 30)), range(-30, 120, 30), strict=True)}
STOPS = {"place-coecl": "Copley", "place-armnl": "Arlington"}
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def clean_entries(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("exceededTransferLimit") or not data.get("features"):
        raise ValueError("the provider response is incomplete or empty")
    blocks = defaultdict(list)
    for feature in data["features"]:
        row = feature["attributes"]
        if (STOPS.get(row["stop_id"]) != row["station_name"]
                or row["route_or_line"] != "Green Line" or row["time_period"] not in PERIODS):
            raise ValueError(f"row outside the public query: {row}")
        midnight = datetime.fromtimestamp(row["service_date"] / 1000, timezone.utc)
        # A Boston service date is encoded at its local midnight, 04:00 or
        # 05:00 UTC, both on the same calendar date as the local service day.
        if midnight.weekday() != 5 or midnight.hour not in (4, 5) or midnight.minute or midnight.second:
            raise ValueError(f"not a Boston Saturday service date: {midnight}")
        count = int(row["gated_entries"])
        if count < 0:
            raise ValueError("negative faregate count")
        key = (midnight.date().isoformat(), row["station_name"], PERIODS[row["time_period"]])
        blocks[key].append(count)

    by_day = defaultdict(dict)
    exact_duplicates = 0
    conflict_count = 0
    for (day, station, offset), counts in blocks.items():
        if len(set(counts)) != 1:
            by_day[day][station, offset] = None
            conflict_count += 1
        else:
            by_day[day][station, offset] = counts[0]
            exact_duplicates += len(counts) - 1
    expected = {(station, offset) for station in STOPS.values() for offset in PERIODS.values()}
    accepted = []
    rejected = []
    for day, cells in sorted(by_day.items()):
        if set(cells) != expected or None in cells.values():
            rejected.append(day)
        else:
            accepted.extend((day, station, offset, offset + 30, value)
                            for (station, offset), value in sorted(cells.items()))
    if len(accepted) < 20:
        raise ValueError("fewer than two complete paired observation days")
    print(f"MBTA raw={len(data['features'])}, clean={len(accepted)}, conflict_cells={conflict_count}, "
          f"identical_duplicate_rows={exact_duplicates}, excluded_days={','.join(rejected) or 'none'}")
    print("MBTA zero and overnight time gaps: unavailable from aggregated counts; no gaps were reconstructed")
    return accepted


def clean_service(path):
    with ZipFile(path) as document:
        root = ElementTree.fromstring(document.read("word/document.xml"))
    table = root.find(f".//{W}tbl")
    if table is None:
        raise ValueError("Wang supplement table 1 was not found")
    rows = [
        ["".join(part.text or "" for part in cell.iter(f"{W}t")).strip()
         for cell in row.findall(f"{W}tc")]
        for row in table.findall(f"{W}tr")
    ]
    if len(rows[1]) != 9 or rows[1][-2:] != ["Card", "Code"]:
        raise ValueError("unexpected supplement table columns")
    values = []
    ellipses = 0
    for row in rows[2:]:
        if len(row) != 9:
            raise ValueError(f"invalid fare-method row: {row}")
        number = row[6]
        if number in ("…", "..."):
            ellipses += 1
            continue
        if not number.isdecimal() or int(number) != len(values) // 2 + 1:
            raise ValueError(f"invalid fare-method row: {row}")
        for method, raw in zip(("card", "code"), row[7:9], strict=True):
            seconds = float(raw)
            if not 0 < seconds < float("inf"):
                raise ValueError("service time must be positive and finite")
            values.append((int(number), method, raw))
    print(f"Wang S1 faregate records={len(values)}; card={len(values)//2}; code={len(values)//2}; "
          f"ellipsis_rows={ellipses}; security and demographic columns excluded")
    return values


def save_csv(name, header, rows):
    path = CLEAN / name
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    counts_path = RAW / "mbta_entries.json"
    service_path = RAW / "wang_2024_s1.docx"
    counts = clean_entries(counts_path)
    service = clean_service(service_path)
    CLEAN.mkdir(parents=True, exist_ok=True)
    save_csv("background_30min.csv", ("date", "source_station", "start_min", "end_min", "entries"), counts)
    save_csv("gate_seconds.csv", ("source_number", "payment", "seconds"), service)
    for path in (counts_path, service_path):
        print(f"{path.name} sha256={sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
