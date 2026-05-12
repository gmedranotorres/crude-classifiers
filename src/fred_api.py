"""
FRED API for the features.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen


BASE_URL = "https://api.stlouisfed.org/fred"
DEFAULT_LOOKBACK_DAYS = 365
DEFAULT_OUTPUT_DIR = Path("data/fred")


@dataclass(frozen=True)
class FredFeature:
    feature_name: str
    label: str
    series_id: str
    units: str


FRED_FEATURES: list[FredFeature] = [
    FredFeature(
        feature_name="w_1",
        label="Brent crude price",
        series_id="DCOILBRENTEU",
        units="Dollars per Barrel",
    ),
    FredFeature(
        feature_name="w_2",
        label="OVX oil volatility index",
        series_id="OVXCLS",
        units="Index",
    ),
    FredFeature(
        feature_name="w_3",
        label="VIX market volatility index",
        series_id="VIXCLS",
        units="Index",
    ),
    FredFeature(
        feature_name="w_4",
        label="S&P 500 index",
        series_id="SP500",
        units="Index",
    ),
    FredFeature(
        feature_name="w_5",
        label="Broad U.S. dollar index",
        series_id="DTWEXBGS",
        units="Index Jan 2006=100",
    ),
    FredFeature(
        feature_name="w_6",
        label="10-year Treasury yield",
        series_id="DGS10",
        units="Percent",
    ),
]

WTI_SERIES = FredFeature(
    feature_name="wti",
    label="WTI crude price",
    series_id="DCOILWTICO",
    units="Dollars per Barrel",
)

NON_FRED_FEATURES = {
    "sentiment": (
        "Sentiment/news coverage average is not a native FRED series in this template. "
        "It should come from your news pipeline, such as GDELT or another sentiment source."
    )
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download project features from FRED.")
    parser.add_argument(
        "--api-key",
        default=os.getenv("FRED_API_KEY"),
        help="FRED API key. Defaults to FRED_API_KEY env var.",
    )
    parser.add_argument(
        "--start-date",
        help="Start date in YYYY-MM-DD format. Overrides --lookback-days.",
    )
    parser.add_argument(
        "--end-date",
        help="End date in YYYY-MM-DD format. Defaults to today.",
    )
    parser.add_argument(
        "--lookback-days",
        type=int,
        default=DEFAULT_LOOKBACK_DAYS,
        help=f"Number of days to pull when --start-date is not provided. Default: {DEFAULT_LOOKBACK_DAYS}.",
    )
    parser.add_argument(
        "--format",
        choices=("json", "csv", "both"),
        default="both",
        help="Output file format. Default: both.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory for saved files. Default: {DEFAULT_OUTPUT_DIR}",
    )
    return parser.parse_args()


def resolve_date_range(args: argparse.Namespace) -> tuple[date, date]:
    end_date = date.fromisoformat(args.end_date) if args.end_date else date.today()
    if args.start_date:
        start_date = date.fromisoformat(args.start_date)
    else:
        start_date = end_date - timedelta(days=args.lookback_days)

    if start_date > end_date:
        raise ValueError("start date must be on or before end date")

    return start_date, end_date


def build_fred_url(endpoint: str, **params: Any) -> str:
    query = urlencode(params)
    return f"{BASE_URL}/{endpoint}?{query}"


def fetch_json(url: str) -> dict[str, Any]:
    with urlopen(url) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_observations(
    series_id: str,
    api_key: str,
    start_date: date,
    end_date: date,
) -> dict[str, Any]:
    url = build_fred_url(
        "series/observations",
        series_id=series_id,
        api_key=api_key,
        file_type="json",
        observation_start=start_date.isoformat(),
        observation_end=end_date.isoformat(),
        sort_order="asc",
    )
    return fetch_json(url)


def clean_value(raw_value: str) -> float | None:
    if raw_value == ".":
        return None
    return float(raw_value)


def normalize_observations(
    feature_key: str,
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in payload.get("observations", []):
        rows.append(
            {
                "date": item["date"],
                feature_key: clean_value(item["value"]),
            }
        )
    return rows


def merge_series(series_rows: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    merged_by_date: dict[str, dict[str, Any]] = {}

    for rows in series_rows.values():
        for row in rows:
            merged_row = merged_by_date.setdefault(row["date"], {"date": row["date"]})
            merged_row.update(row)

    merged_rows = [merged_by_date[day] for day in sorted(merged_by_date)]

    for row in merged_rows:
        wti = row.get("wti")
        brent = row.get("w_1")
        row["w_10"] = None if wti is None or brent is None else wti - brent

    return merged_rows


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_raw_feature_files(
    output_dir: Path,
    feature: FredFeature,
    payload: dict[str, Any],
    output_format: str,
) -> None:
    base_name = f"{feature.feature_name}_{feature.series_id.lower()}"
    if output_format in ("json", "both"):
        write_json(output_dir / f"{base_name}.json", payload)

    if output_format in ("csv", "both"):
        rows = normalize_observations(feature.feature_name, payload)
        write_csv(
            output_dir / f"{base_name}.csv",
            rows,
            fieldnames=["date", feature.feature_name],
        )


def save_merged_feature_files(
    output_dir: Path,
    rows: list[dict[str, Any]],
    output_format: str,
) -> None:
    fieldnames = ["date", "w_1", "w_2", "w_3", "w_4", "w_5", "w_6", "w_10"]
    export_rows = [{field: row.get(field) for field in fieldnames} for row in rows]

    if output_format in ("json", "both"):
        write_json(output_dir / "fred_features.json", export_rows)

    if output_format in ("csv", "both"):
        write_csv(output_dir / "fred_features.csv", export_rows, fieldnames=fieldnames)


def print_summary(start_date: date, end_date: date, output_dir: Path) -> None:
    print("\nFRED series mapped in this template:")
    for feature in FRED_FEATURES:
        print(f"  {feature.feature_name}: {feature.label} -> {feature.series_id}")
    print(f"  w_10: WTI-Brent spread -> {WTI_SERIES.series_id} - DCOILBRENTEU")

    print("\nNon-FRED placeholder:")
    for key, message in NON_FRED_FEATURES.items():
        print(f"  {key}: {message}")

    print("\nDate range:")
    print(f"  start_date={start_date.isoformat()}")
    print(f"  end_date={end_date.isoformat()}")

    print("\nSaved files in:")
    print(f"  {output_dir.resolve()}")


def main() -> None:
    args = parse_args()

    if not args.api_key:
        raise ValueError("Missing FRED API key. Set FRED_API_KEY or pass --api-key.")

    start_date, end_date = resolve_date_range(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    series_rows: dict[str, list[dict[str, Any]]] = {}

    for feature in FRED_FEATURES:
        payload = fetch_observations(feature.series_id, args.api_key, start_date, end_date)
        save_raw_feature_files(output_dir, feature, payload, args.format)
        series_rows[feature.feature_name] = normalize_observations(feature.feature_name, payload)
        print(f"Downloaded {feature.feature_name} ({feature.series_id})")

    wti_payload = fetch_observations(WTI_SERIES.series_id, args.api_key, start_date, end_date)
    save_raw_feature_files(output_dir, WTI_SERIES, wti_payload, args.format)
    series_rows[WTI_SERIES.feature_name] = normalize_observations(WTI_SERIES.feature_name, wti_payload)
    print(f"Downloaded derived-input series ({WTI_SERIES.series_id}) for w_10")

    merged_rows = merge_series(series_rows)
    save_merged_feature_files(output_dir, merged_rows, args.format)
    print_summary(start_date, end_date, output_dir)


if __name__ == "__main__":
    main()
