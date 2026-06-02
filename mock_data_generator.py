import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

CAMPAIGNS = ["search", "display", "social", "email", "video"]
CHANNELS = ["organic", "paid", "affiliate", "referral"]
DEVICE_TYPES = ["desktop", "mobile", "tablet"]
CONVERSION_TYPES = ["purchase", "lead", "signup"]

DEFAULT_CLICK_ROWS = 5_000_000
DEFAULT_CONVERSION_ROWS = 5_000_000
DEFAULT_USERS = 1_000_000
DEFAULT_CHUNK_SIZE = 1_000_000
DEFAULT_FORMAT = "csv"


def build_clicks(num_rows: int, num_users: int, start_time: datetime, span_days: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed=42)
    user_ids = rng.integers(1, num_users + 1, size=num_rows, dtype=np.int32)
    event_offsets = rng.integers(0, span_days * 86_400, size=num_rows, dtype=np.int64)
    event_times = np.datetime64(start_time) + event_offsets.astype("timedelta64[s]")

    click_df = pl.DataFrame(
        {
            "click_id": np.arange(1, num_rows + 1, dtype=np.int64),
            "user_id": user_ids,
            "event_timestamp": event_times,
            "campaign": rng.choice(CAMPAIGNS, size=num_rows),
            "channel": rng.choice(CHANNELS, size=num_rows),
            "device_type": rng.choice(DEVICE_TYPES, size=num_rows),
            "cost": rng.exponential(scale=1.75, size=num_rows).round(2),
        }
    )
    return click_df.with_columns(pl.col("event_timestamp").cast(pl.Datetime))


def build_clicks_chunk(chunk_index: int, start_id: int, num_rows: int, num_users: int, start_time: datetime, span_days: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed=42 + chunk_index)
    user_ids = rng.integers(1, num_users + 1, size=num_rows, dtype=np.int32)
    event_offsets = rng.integers(0, span_days * 86_400, size=num_rows, dtype=np.int64)
    event_times = np.datetime64(start_time) + event_offsets.astype("timedelta64[s]")

    click_df = pl.DataFrame(
        {
            "click_id": np.arange(start_id, start_id + num_rows, dtype=np.int64),
            "user_id": user_ids,
            "event_timestamp": event_times,
            "campaign": rng.choice(CAMPAIGNS, size=num_rows),
            "channel": rng.choice(CHANNELS, size=num_rows),
            "device_type": rng.choice(DEVICE_TYPES, size=num_rows),
            "cost": rng.exponential(scale=1.75, size=num_rows).round(2),
        }
    )
    return click_df.with_columns(pl.col("event_timestamp").cast(pl.Datetime))


def build_conversions(num_rows: int, num_users: int, start_time: datetime, span_days: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed=2357)
    user_ids = rng.integers(1, num_users + 1, size=num_rows, dtype=np.int32)
    event_offsets = rng.integers(0, span_days * 86_400, size=num_rows, dtype=np.int64)
    event_times = np.datetime64(start_time) + event_offsets.astype("timedelta64[s]")

    conv_df = pl.DataFrame(
        {
            "conversion_id": np.arange(1, num_rows + 1, dtype=np.int64),
            "user_id": user_ids,
            "conversion_timestamp": event_times,
            "revenue": np.round(rng.exponential(scale=70.0, size=num_rows), 2),
            "conversion_type": rng.choice(CONVERSION_TYPES, size=num_rows),
        }
    )
    return conv_df.with_columns(pl.col("conversion_timestamp").cast(pl.Datetime))


def build_conversions_chunk(chunk_index: int, start_id: int, num_rows: int, num_users: int, start_time: datetime, span_days: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed=2357 + chunk_index)
    user_ids = rng.integers(1, num_users + 1, size=num_rows, dtype=np.int32)
    event_offsets = rng.integers(0, span_days * 86_400, size=num_rows, dtype=np.int64)
    event_times = np.datetime64(start_time) + event_offsets.astype("timedelta64[s]")

    conv_df = pl.DataFrame(
        {
            "conversion_id": np.arange(start_id, start_id + num_rows, dtype=np.int64),
            "user_id": user_ids,
            "conversion_timestamp": event_times,
            "revenue": np.round(rng.exponential(scale=70.0, size=num_rows), 2),
            "conversion_type": rng.choice(CONVERSION_TYPES, size=num_rows),
        }
    )
    return conv_df.with_columns(pl.col("conversion_timestamp").cast(pl.Datetime))


def write_dataset(df: pl.DataFrame, path: Path, append: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        if append:
            raise ValueError("Parquet output does not support append mode in this generator.")
        df.write_parquet(path)
    elif suffix in {".ndjson", ".jsonl"}:
        mode = "a" if append else "w"
        with path.open(mode, encoding="utf8", newline="") as handle:
            df.write_ndjson(handle)
    elif suffix == ".csv":
        mode = "a" if append else "w"
        with path.open(mode, encoding="utf8", newline="") as handle:
            df.write_csv(handle, include_header=not append)
    else:
        raise ValueError(f"Unsupported output format: {path.suffix}. Only .parquet, .ndjson, and .csv are supported.")


def generate_dataset(
    build_chunk,
    total_rows: int,
    chunk_size: int,
    path: Path,
    num_users: int,
    start_time: datetime,
    span_days: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()

    if path.suffix.lower() in {".ndjson", ".jsonl", ".csv"} and total_rows > chunk_size:
        rows_written = 0
        chunk_index = 0
        while rows_written < total_rows:
            rows_to_write = min(chunk_size, total_rows - rows_written)
            df = build_chunk(
                chunk_index,
                rows_written + 1,
                rows_to_write,
                num_users,
                start_time,
                span_days,
            )
            write_dataset(df, path, append=rows_written > 0)
            rows_written += rows_to_write
            chunk_index += 1
            print(f"  wrote chunk {chunk_index} ({rows_written:,}/{total_rows:,})")
    else:
        df = build_chunk(0, 1, total_rows, num_users, start_time, span_days)
        write_dataset(df, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic click and conversion datasets for a Polars MTA engine."
    )
    parser.add_argument("--click-rows", type=int, default=DEFAULT_CLICK_ROWS, help="Number of synthetic click rows to generate.")
    parser.add_argument("--conversion-rows", type=int, default=DEFAULT_CONVERSION_ROWS, help="Number of synthetic conversion rows to generate.")
    parser.add_argument("--users", type=int, default=DEFAULT_USERS, help="Number of unique users in the synthetic dataset.")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="Chunk size for large output generation.")
    parser.add_argument("--output-dir", type=Path, default=Path("data"), help="Output directory for generated datasets.")
    parser.add_argument("--format", choices=["parquet", "ndjson", "csv"], default=DEFAULT_FORMAT, help="File format for output datasets.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start_time = datetime.utcnow() - timedelta(days=45)
    span_days = 45

    print(f"Generating {args.click_rows:,} click rows and {args.conversion_rows:,} conversion rows in {args.format.upper()} format...")

    output_dir = args.output_dir
    click_path = output_dir / f"clicks.{args.format}"
    conversion_path = output_dir / f"conversions.{args.format}"

    print(f"Writing clicks to {click_path}")
    generate_dataset(build_clicks_chunk, args.click_rows, args.chunk_size, click_path, args.users, start_time, span_days)
    print(f"Writing conversions to {conversion_path}")
    generate_dataset(build_conversions_chunk, args.conversion_rows, args.chunk_size, conversion_path, args.users, start_time + timedelta(days=7), span_days)
    print("Synthetic dataset generation complete.")


if __name__ == "__main__":
    main()
