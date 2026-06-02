import argparse
import time
from pathlib import Path

import polars as pl

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

WINDOW_DAYS = 7


def load_lazy(path: Path) -> pl.LazyFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pl.scan_parquet(path)
    if suffix == ".csv":
        return pl.scan_csv(path)
    if suffix in {".ndjson", ".jsonl"}:
        return pl.scan_ndjson(path)
    raise ValueError(f"Unsupported dataset format: {path.suffix}. Only .parquet, .ndjson, and .csv are supported.")


def build_attribution_lazy(clicks_path: Path, conversions_path: Path) -> pl.LazyFrame:
    clicks = (
        load_lazy(clicks_path)
        .with_columns(
            [
                pl.col("event_timestamp").cast(pl.Datetime).alias("event_timestamp"),
                pl.col("cost").cast(pl.Float64).alias("cost"),
            ]
        )
    )

    conversions = (
        load_lazy(conversions_path)
        .with_columns(
            [
                pl.col("conversion_timestamp").cast(pl.Datetime).alias("conversion_timestamp"),
                pl.col("revenue").cast(pl.Float64).alias("revenue"),
            ]
        )
    )

    window_start = pl.col("conversion_timestamp") - pl.duration(days=WINDOW_DAYS)
    touchpoint = pl.concat_str([pl.col("campaign"), pl.lit(":"), pl.col("channel")], separator="")
    matched = (
        clicks.join(conversions, on="user_id", how="inner")
        .filter(
            (pl.col("event_timestamp") >= window_start)
            & (pl.col("event_timestamp") <= pl.col("conversion_timestamp"))
        )
        .with_columns(
            [
                pl.col("campaign").str.to_lowercase().alias("campaign_norm"),
                pl.col("channel").str.to_lowercase().alias("channel_norm"),
                pl.when(pl.col("campaign").is_in(["search", "social"]))
                    .then(pl.lit("search_social"))
                    .when(pl.col("campaign").is_in(["display", "video", "email"]))
                    .then(pl.lit("display_email"))
                    .otherwise(pl.lit("other"))
                    .alias("campaign_group"),
                touchpoint.alias("touchpoint"),
            ]
        )
        .with_columns(
            [
                pl.col("event_timestamp").min().over("conversion_id").alias("first_touch_ts"),
                pl.col("event_timestamp").max().over("conversion_id").alias("last_touch_ts"),
                pl.len().over("conversion_id").alias("touch_count"),
                pl.concat_str(
                    [pl.col("touchpoint").sort_by(pl.col("event_timestamp"))],
                    separator=" > ",
                ).over("conversion_id").alias("touch_path"),
            ]
        )
        .with_columns(
            [
                (pl.col("event_timestamp") == pl.col("first_touch_ts")).alias("is_first_touch"),
                (pl.col("event_timestamp") == pl.col("last_touch_ts")).alias("is_last_touch"),
            ]
        )
        .with_columns(
            [
                pl.when(pl.col("is_first_touch")).then(pl.col("revenue")).otherwise(0.0).alias("first_touch_credit"),
                pl.when(pl.col("is_last_touch")).then(pl.col("revenue")).otherwise(0.0).alias("last_touch_credit"),
                (pl.col("revenue") / pl.col("touch_count")).alias("linear_credit"),
            ]
        )
    )

    return matched


def aggregate_attribution(matched: pl.LazyFrame) -> pl.LazyFrame:
    return (
        matched
        .group_by(["campaign", "channel"])
        .agg(
            [
                pl.sum("first_touch_credit").alias("first_touch_revenue"),
                pl.sum("last_touch_credit").alias("last_touch_revenue"),
                pl.sum("linear_credit").alias("linear_revenue"),
                pl.sum("cost").alias("total_cost"),
                pl.mean("touch_count").alias("avg_touch_count"),
                pl.len().alias("touch_events"),
            ]
        )
        .sort(["first_touch_revenue", "last_touch_revenue"], descending=True)
    )


def measure_memory() -> int | None:
    if psutil is None:
        return None
    process = psutil.Process()
    return int(process.memory_info().rss)


def collect_and_benchmark(lazy: pl.LazyFrame, streaming: bool) -> tuple[pl.DataFrame, float, int | None]:
    before_mem = measure_memory()
    start = time.perf_counter()
    if streaming:
        if tuple(map(int, pl.__version__.split(".")[:2])) >= (1, 25):
            collected = lazy.collect(engine="streaming")
        else:
            collected = lazy.collect(streaming=True)
    else:
        collected = lazy.collect()
    elapsed = time.perf_counter() - start
    after_mem = measure_memory()
    peak_memory = None
    if before_mem is not None and after_mem is not None:
        peak_memory = max(before_mem, after_mem)
    return collected, elapsed, peak_memory


def format_bytes(value: int | None) -> str:
    if value is None:
        return "unknown"
    for unit in ["B", "KB", "MB", "GB"]:
        if value < 1024:
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Polars MTA engine using lazy execution and 7-day lookback attribution.")
    parser.add_argument("--clicks", type=Path, default=Path("data/clicks.csv"), help="Path to click dataset.")
    parser.add_argument("--conversions", type=Path, default=Path("data/conversions.csv"), help="Path to conversion dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("output"), help="Output directory for attribution results.")
    parser.add_argument("--mode", choices=["standard", "streaming", "both"], default="both", help="Execution mode for collect().")
    parser.add_argument("--write-results", action="store_true", help="Write aggregated attribution results to disk.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    attribution_lazy = build_attribution_lazy(args.clicks, args.conversions)
    channel_aggregation = aggregate_attribution(attribution_lazy)

    modes = ["standard", "streaming"] if args.mode == "both" else [args.mode]
    for mode in modes:
        streaming_flag = mode == "streaming"
        print(f"Running attribution in {mode} mode...")
        result, elapsed, peak_memory = collect_and_benchmark(channel_aggregation, streaming=streaming_flag)
        print(f"Mode: {mode}")
        print(f"  Rows: {result.height:,}")
        print(f"  Elapsed: {elapsed:.3f}s")
        print(f"  Peak memory: {format_bytes(peak_memory)}")
        if args.write_results:
            path = args.output_dir / f"attribution_{mode}.csv"
            result.write_csv(path)
            print(f"  Saved results to {path}")
        print("" if mode == modes[-1] else "---")

    print("MTA processing complete.")


if __name__ == "__main__":
    main()
