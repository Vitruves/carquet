"""Arrow Rust Parquet via arro3.io. PyArrow only builds the input before timing."""

import os
import time

import arro3.core as core
import arro3.io as io

from bench_common import (
    WARMUP_ITERATIONS, get_benchmark_zstd_level, get_iterations, get_temp_dir,
    is_nullable_dataset, purge_file_cache, trimmed_median,
)
from benchmark_pyarrow import generate_data


def signature(table):
    return [(name, col.null_count, col[0].as_py(), col[-1].as_py())
            for name, col in zip(table.column_names, table.columns)]


def measure(operation, iterations):
    samples = []
    for i in range(WARMUP_ITERATIONS + iterations):
        start = time.perf_counter()
        operation()
        if i >= WARMUP_ITERATIONS:
            samples.append((time.perf_counter() - start) * 1000)
    return trimmed_median(samples)


def run_benchmark(name, num_rows, compression_name):
    path = os.path.join(get_temp_dir(), f"benchmark_{name}_{compression_name}_arro3.parquet")
    nullable = is_nullable_dataset(name)
    source = core.Table.from_arrow(generate_data(num_rows, nullable))
    expected = signature(source)
    rg = num_rows // 10 if num_rows > 1_000_000 else 100_000
    codecs = {"none": "uncompressed", "lz4": "lz4_raw", "snappy": "snappy",
              "zstd": f"zstd({get_benchmark_zstd_level()})"}
    options = dict(compression=codecs[compression_name], max_row_group_size=rg,
                   data_page_row_count_limit=rg, data_page_size_limit=1 << 20,
                   column_dictionary_enabled={"id": not nullable, "value": False,
                                              "category": True})
    if compression_name != "none":
        options["column_encoding"] = {"value": "byte_stream_split"}

    def write():
        io.write_parquet(source, path, **options)

    def read():
        table = io.read_parquet(path, batch_size=262144).read_all()
        if table.num_rows != num_rows or signature(table) != expected:
            raise ValueError("Arrow Rust round-trip mismatch")

    iterations = get_iterations(name)
    try:
        write_ms = measure(write, iterations)
        size = os.path.getsize(path)
        purge_file_cache(path)
        read_ms = measure(read, iterations)
        print(f"CSV:arro3,{name},{compression_name},{num_rows},"
              f"{write_ms:.2f},{read_ms:.2f},{size}")
    finally:
        if os.path.exists(path):
            os.remove(path)
