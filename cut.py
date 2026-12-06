"""Count directed flows crossing the parts of a structural decomposition."""

import argparse
import csv
from collections import Counter
from pathlib import Path


FLOW_KINDS = {"material", "information", "control", "resource"}


def read_rows(path: Path, columns: tuple[str, ...]) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(columns):
            raise ValueError(f"{path}: expected columns {', '.join(columns)}")
        rows = []
        for row in reader:
            if None in row or any(not value or not value.strip() for value in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: invalid or empty field")
            rows.append({key: value.strip() for key, value in row.items()})
    if not rows:
        raise ValueError(f"{path}: input is empty")
    return rows


def read_partition(path: Path) -> dict[str, str]:
    parts = {}
    for row in read_rows(path, ("element", "part")):
        element = row["element"]
        if element in parts:
            raise ValueError(f"{path}: element {element} assigned more than once")
        parts[element] = row["part"]
    return parts


def read_flows(path: Path) -> list[dict[str, str]]:
    rows = read_rows(path, ("from", "to", "what", "kind"))
    seen = set()
    for row in rows:
        record = tuple(row.values())
        if row["kind"] not in FLOW_KINDS or record in seen:
            raise ValueError(f"{path}: duplicate flow or invalid kind: {record}")
        seen.add(record)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flows", type=Path)
    parser.add_argument("partition", type=Path)
    args = parser.parse_args()

    try:
        links = read_flows(args.flows)
        parts = read_partition(args.partition)
        endpoints = {link[key] for link in links for key in ("from", "to")}
        missing = endpoints - parts.keys()
        if missing:
            raise ValueError("unassigned flow endpoints: " + ", ".join(sorted(missing)))
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"ERROR: {error}\n")

    inside = Counter()
    crossing = []
    for link in links:
        source_part = parts[link["from"]]
        target_part = parts[link["to"]]
        if source_part == target_part:
            inside[source_part] += 1
        else:
            crossing.append((source_part, target_part, link))

    print(f"elements  {len(parts)}")
    print(f"parts     {len(set(parts.values()))}")
    print(f"links     {len(links)}")
    print(f"cut       {len(crossing)} ({len(crossing) / len(links):.1%})")
    print(f"resource links crossing  {sum(link['kind'] == 'resource' for _, _, link in crossing)}")
    print("\ninternal links per part")
    for part in sorted(set(parts.values())):
        print(f"  {part}: {inside[part]}")
    print("\ncrossing links")
    for source_part, target_part, link in crossing:
        print(
            f"  {source_part} → {target_part}  "
            f"({link['from']} → {link['to']})  {link['what']} [{link['kind']}]"
        )


if __name__ == "__main__":
    main()
