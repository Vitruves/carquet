<h1 align="center">
  <img src="res/img/carquet_banner.png" alt="Carquet" width="840" />
</h1>

<p align="center">
  A fast, pure C library for reading and writing Apache Parquet files.
</p>

<p align="center">
  <a href="https://vitruves.github.io/carquet/"><img src="https://img.shields.io/badge/Website-vitruves.github.io%2Fcarquet-2a78d6?style=for-the-badge" alt="Website" /></a>
</p>

<p align="center">
  <a href="https://github.com/Vitruves/carquet/actions/workflows/cpp.yml"><img src="https://github.com/Vitruves/carquet/actions/workflows/cpp.yml/badge.svg" alt="Build" /></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-blue" alt="Platform" />
  <img src="https://img.shields.io/badge/C-C11-blue" alt="C Standard" />
  <a href="https://github.com/Vitruves/carquet/releases"><img src="https://img.shields.io/github/v/release/Vitruves/carquet?color=blue" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License" /></a>
  <a href="https://github.com/Vitruves/carquet/graphs/traffic"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Vitruves/carquet/traffic/clones.json" alt="Clones" /></a>
  <br/>
  <a href="https://pypi.org/project/carquet/"><img src="https://img.shields.io/pypi/v/carquet?color=blue&label=pypi" alt="PyPI" /></a>
  <a href="https://pypi.org/project/carquet/"><img src="https://img.shields.io/pypi/pyversions/carquet" alt="Python versions" /></a>
  <a href="https://pepy.tech/projects/carquet"><img src="https://img.shields.io/pepy/dt/carquet?color=blue&label=pypi%20downloads" alt="PyPI downloads" /></a>
  <img src="https://img.shields.io/badge/SIMD-SSE4.2%20%C2%B7%20AVX2%20%C2%B7%20AVX--512%20%C2%B7%20NEON%20%C2%B7%20SVE-eb6834" alt="SIMD" />
</p>

<p align="center">
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#build-configurations">Build configurations</a> &nbsp;·&nbsp;
  <a href="#c-api">C API</a> &nbsp;·&nbsp;
  <a href="#python-api">Python API</a> &nbsp;·&nbsp;
  <a href="#cli-tool">CLI</a> &nbsp;·&nbsp;
  <a href="#parquet-feature-support">Features</a> &nbsp;·&nbsp;
  <a href="docs/README.md">Manual</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <b>English</b> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;·&nbsp;
  <a href="README.ko.md">한국어</a> &nbsp;·&nbsp;
  <a href="README.de.md">Deutsch</a> &nbsp;·&nbsp;
  <a href="README.fr.md">Français</a> &nbsp;·&nbsp;
  <a href="README.pt-BR.md">Português (Brasil)</a>
</p>

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### Highlights

<div align="center">

| | |
|---|---|
| <img src="res/img/icons/fast.svg" width="22" height="22" align="absmiddle" alt="" />&nbsp; **Fast** | Writes **2.4–11.2x faster** than Arrow C++ and reads compressed data **1.7–2.6x faster** from the very same file (Apple M3, 10M rows); with a codec, reads are also **3.8–5.5x faster** than polars and **3.7–5.3x faster** than DuckDB. Uncompressed reads are served straight from the mmap in **0.25 ms**. |
| <img src="res/img/icons/simd.svg" width="22" height="22" align="absmiddle" alt="" />&nbsp; **SIMD** | 30+ hand-written vector kernels for **SSE4.2, AVX, AVX2, AVX-512, NEON and SVE**: bit-unpacking and RLE levels, dictionary gathers, byte-stream split, min/max statistics, null bitmaps, Snappy / LZ4 match copies. One portable binary picks the widest kernel at runtime, with a scalar fallback. |
| <img src="res/img/icons/small.svg" width="22" height="22" align="absmiddle" alt="" />&nbsp; **Small** | Pure C11, a **~500 KB** library (Arrow C++: 50 MB+). Four compression dependencies (zstd, zlib, lz4, brotli), fetched automatically when missing. Builds in under a minute with a single `make` or `xmake`. |
| <img src="res/img/icons/complete.svg" width="22" height="22" align="absmiddle" alt="" />&nbsp; **Complete** | All physical types and encodings, Snappy / GZIP / LZ4 / ZSTD / Brotli, V1 + V2 pages, nested schemas at any depth, bloom filters, page indexes, statistics-based pruning, append. [Full matrix ↓](#parquet-feature-support) |
| <img src="res/img/icons/interop.svg" width="22" height="22" align="absmiddle" alt="" />&nbsp; **Interoperable** | Files read by PyArrow, DuckDB and Spark out of the box. Zero-dependency [Arrow C Data Interface](docs/reading.md#export-to-arrow-c-data-interface) bridge (struct / list / map at any depth) and a full [Python API](#python-api) with no dependencies. |
| <img src="res/img/icons/tooling.svg" width="22" height="22" align="absmiddle" alt="" />&nbsp; **Tooling** | `carquet` CLI to inspect, filter, export and validate files, plus `codegen` to emit a ready-to-compile C reader. A ready-made [agent skill](#ai-coding-agents) for Claude Code and Codex. |

</div>

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="res/img/bench_10m_m3_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="res/img/bench_10m_m3_light.png">
    <img src="res/img/bench_10m_m3_light.png" alt="Write and read time for 10 million rows on Apple M3: carquet vs Arrow C++, PyArrow, fastparquet, polars and DuckDB, per codec" width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="res/img/bench_10m_linux_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="res/img/bench_10m_linux_light.png">
    <img src="res/img/bench_10m_linux_light.png" alt="Write and read time for 10 million rows on Linux (AMD EPYC 8124P): carquet vs Arrow C++, PyArrow, fastparquet, polars and DuckDB, per codec" width="900">
  </picture>
</p>

<p align="center"><b><a href="https://vitruves.github.io/carquet/">Explore the interactive benchmark on the website →</a></b><br/><sub>switch between read and write, and between 100K, 1M and 10M rows</sub></p>

Speed-up of carquet over Arrow C++ at 10M rows (higher = carquet faster):

<div align="center">

| | ARM · Apple M3 | | x86 · Windows (Haswell, MSVC) | | x86 · Linux (EPYC 8124P) | |
|---|---:|---:|---:|---:|---:|---:|
| **Codec** | **Write** | **Read** | **Write** | **Read** | **Write** | **Read** |
| snappy | **8.37x** | **3.25x** | **3.39x** | **1.17x** | **8.70x** | **3.68x** |
| zstd | **11.4x** | **3.65x** | **3.83x** | **1.13x** | **13.7x** | **2.80x** |
| lz4 | **8.56x** | **2.49x** | **2.96x** | **1.05x** | **8.91x** | **1.91x** |
| none | **2.57x** | **55.5x**\* | **2.10x** | **62.0x**\* | **5.16x** | **20.3x**\* |

</div>

<sub>\* mmap zero-copy path. Apple M3: carquet 0.9.1 vs Arrow C++ 26.0.1 (2026-12-12). Linux: carquet 0.9.1 vs Arrow C++ 26.0.1 (2026-12-10, files on tmpfs). Windows: carquet 0.7.3 vs Arrow C++ 24.0.0 (2026-11-02), not re-measured since. With a codec carquet dictionary-encodes the two integer columns on its own, which Arrow C++ is asked not to do here (see the methodology).</sub>

Compressed reads decode every value, and on Linux and macOS both libraries link the same system lz4 / zstd, so codec speed is identical. The fairest comparison is the **same-file cross-read** (both libraries read the exact same file): carquet is **1.7–2.6x faster** than Arrow C++ on M3 (2.3–4.7x faster than polars), 1.6–3.2x on Linux (1.1–4.5x faster than polars) and 1.04–1.30x on the Windows VM, whose cold reads are bound by the virtual disk.

<details>
<summary><b>Benchmark methodology</b></summary>

<br/>

All benchmarks use identical data (deterministic LCG PRNG), the same row groups, zstd level and page size, trimmed median of 11–51 iterations, with the OS page cache purged between write and read phases and a cooldown between configurations. Schema: 3 columns (INT64, DOUBLE, INT32). Compared against the Arrow C++ low-level Parquet reader (bypassing Arrow Table materialization), PyArrow, fastparquet, polars' native (Rust) reader and writer and DuckDB's native (C++) ones.

Encodings: carquet writes with its defaults, which are PLAIN without a codec and, with one, BYTE_STREAM_SPLIT for the DOUBLE column and a dictionary on an integer column when a sample of the chunk says it pays (both integer columns here); page checksums are on. Arrow C++, PyArrow and fastparquet are run without dictionary (BYTE_STREAM_SPLIT for the doubles where they can write it), as in earlier versions of this benchmark, so their compressed files are larger than carquet's; polars and DuckDB choose their encodings themselves and dictionary-encode the two integer columns with or without a codec, which is why their uncompressed files are 45% smaller than carquet's PLAIN ones. The file sizes are in the tables.

The page cache is purged per file: `posix_fadvise(DONTNEED)` on Linux; on macOS and Windows the file is copied without caching (`F_NOCACHE`, `FILE_FLAG_NO_BUFFERING`) and the copy replaces it (`benchmark/bench_purge_win32.h`). On Windows, carquet links the zstd / lz4 it builds itself and Arrow C++ the conda-forge ones, so codec speed can differ slightly between the two.

The **same-file cross-read** benchmark is the fairest comparison: both libraries read the exact same Parquet file (written by one, read by both). This eliminates differences in page sizes, encoding choices, and row group layout.

**Uncompressed reads** marked with \* use Carquet's **mmap zero-copy path**: for PLAIN-encoded, uncompressed, fixed-size, required columns, the batch reader returns pointers directly into the memory-mapped file with no memcpy. Arrow always materializes into its own buffers. **The compressed read numbers are the most representative measure of end-to-end read throughput.**

</details>

<details>
<summary><b>Full x86 results</b> (AMD EPYC 8124P, Linux)</summary>

<br/>

*Carquet 0.9.1, AMD EPYC 8124P (16 cores / 32 threads @ 3.0GHz, Zen 4c, AVX-512), 128GB RAM, Ubuntu 26.04, GCC 15.2, Arrow C++ 26.0.1, PyArrow 26.0.1, fastparquet 2026.11.0, polars 2.2.0, DuckDB 2.0.1, ZSTD level 1, files on tmpfs, measured on 2026-12-10.*

##### 10M rows vs Arrow C++

<div align="center">

| Codec | Carquet Write | Arrow C++ Write | W ratio | Carquet Read | Arrow C++ Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 244ms | **5.16x** | **1.57ms** | 31.8ms | **20.3x**\* | 190.7MB |
| snappy | **45.3ms** | 394ms | **8.70x** | **14.2ms** | 52.3ms | **3.68x** | 94.9MB |
| zstd | **45.2ms** | 619ms | **13.7x** | **15.1ms** | 42.4ms | **2.80x** | 91.2MB |
| lz4 | **43.3ms** | 386ms | **8.91x** | **16.8ms** | 32.0ms | **1.91x** | 95.0MB |

</div>

<br/>

##### 1M rows vs Arrow C++

<div align="center">

| Codec | Carquet Write | Arrow C++ Write | W ratio | Carquet Read | Arrow C++ Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 24.1ms | **2.60x** | **0.22ms** | 3.25ms | **14.8x**\* | 19.1MB |
| snappy | **9.07ms** | 39.8ms | **4.39x** | **2.70ms** | 5.30ms | **1.96x** | 10.6MB |
| zstd | **10.2ms** | 61.8ms | **6.06x** | **2.93ms** | 4.36ms | **1.49x** | 9.74MB |
| lz4 | **8.88ms** | 39.0ms | **4.39x** | **2.79ms** | 4.13ms | **1.48x** | 10.6MB |

</div>

<br/>

##### 100K rows vs Arrow C++

<div align="center">

| Codec | Carquet Write | Arrow C++ Write | W ratio | Carquet Read | Arrow C++ Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.34ms | **2.21x** | **0.04ms** | 1.54ms | **38.5x**\* | 1.91MB |
| snappy | **2.21ms** | 3.93ms | **1.78x** | **0.53ms** | 4.21ms | **7.94x** | 1.06MB |
| zstd | **2.62ms** | 6.13ms | **2.34x** | **0.53ms** | 2.86ms | **5.40x** | 0.97MB |
| lz4 | **2.27ms** | 3.83ms | **1.69x** | **0.90ms** | 1.94ms | **2.16x** | 1.06MB |

</div>

<br/>

##### 10M rows vs PyArrow

<div align="center">

| Codec | Carquet Write | PyArrow Write | W ratio | Carquet Read | PyArrow Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 276ms | **5.84x** | **1.57ms** | 39.7ms | **25.3x**\* | 190.7MB |
| snappy | **45.3ms** | 426ms | **9.42x** | **14.2ms** | 135ms | **9.50x** | 94.9MB |
| zstd | **45.2ms** | 649ms | **14.4x** | **15.1ms** | 129ms | **8.56x** | 91.2MB |
| lz4 | **43.3ms** | 415ms | **9.59x** | **16.8ms** | 54.8ms | **3.26x** | 95.0MB |

</div>

<br/>

##### 1M rows vs PyArrow

<div align="center">

| Codec | Carquet Write | PyArrow Write | W ratio | Carquet Read | PyArrow Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 28.2ms | **3.04x** | **0.22ms** | 4.28ms | **19.5x**\* | 19.1MB |
| snappy | **9.07ms** | 43.1ms | **4.75x** | **2.70ms** | 8.52ms | **3.16x** | 10.6MB |
| zstd | **10.2ms** | 65.4ms | **6.41x** | **2.93ms** | 7.24ms | **2.47x** | 9.74MB |
| lz4 | **8.88ms** | 41.9ms | **4.71x** | **2.79ms** | 5.03ms | **1.80x** | 10.6MB |

</div>

<br/>

##### 100K rows vs PyArrow

<div align="center">

| Codec | Carquet Write | PyArrow Write | W ratio | Carquet Read | PyArrow Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.73ms | **2.58x** | **0.04ms** | 1.17ms | **29.2x**\* | 1.91MB |
| snappy | **2.21ms** | 4.24ms | **1.92x** | **0.53ms** | 2.35ms | **4.43x** | 1.06MB |
| zstd | **2.62ms** | 6.55ms | **2.50x** | **0.53ms** | 2.89ms | **5.45x** | 0.97MB |
| lz4 | **2.27ms** | 4.16ms | **1.83x** | **0.90ms** | 1.26ms | **1.40x** | 1.06MB |

</div>

<br/>

##### 10M rows vs fastparquet

<div align="center">

| Codec | Carquet Write | fastparquet Write | W ratio | Carquet Read | fastparquet Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 197ms | **4.16x** | **1.57ms** | 85.6ms | **54.5x**\* | 190.7MB |
| snappy | **45.3ms** | 393ms | **8.68x** | **14.2ms** | 167ms | **11.8x** | 94.9MB |
| zstd | **45.2ms** | 652ms | **14.4x** | **15.1ms** | 281ms | **18.6x** | 91.2MB |
| lz4 | **43.3ms** | 371ms | **8.58x** | **16.8ms** | 107ms | **6.37x** | 95.0MB |

</div>

<br/>

##### 1M rows vs fastparquet

<div align="center">

| Codec | Carquet Write | fastparquet Write | W ratio | Carquet Read | fastparquet Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 23.1ms | **2.49x** | **0.22ms** | 7.61ms | **34.6x**\* | 19.1MB |
| snappy | **9.07ms** | 42.6ms | **4.70x** | **2.70ms** | 17.1ms | **6.35x** | 10.6MB |
| zstd | **10.2ms** | 67.1ms | **6.58x** | **2.93ms** | 27.5ms | **9.39x** | 9.74MB |
| lz4 | **8.88ms** | 40.3ms | **4.54x** | **2.79ms** | 9.96ms | **3.57x** | 10.6MB |

</div>

<br/>

##### 100K rows vs fastparquet

<div align="center">

| Codec | Carquet Write | fastparquet Write | W ratio | Carquet Read | fastparquet Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.46ms | **2.32x** | **0.04ms** | 1.22ms | **30.5x**\* | 1.91MB |
| snappy | **2.21ms** | 4.51ms | **2.04x** | **0.53ms** | 2.26ms | **4.26x** | 1.06MB |
| zstd | **2.62ms** | 7.03ms | **2.68x** | **0.53ms** | 3.17ms | **5.98x** | 0.97MB |
| lz4 | **2.27ms** | 4.57ms | **2.01x** | **0.90ms** | 1.59ms | **1.77x** | 1.06MB |

</div>

<br/>

##### 10M rows vs polars

<div align="center">

| Codec | Carquet Write | polars Write | W ratio | Carquet Read | polars Read | R ratio | Carquet Size | polars Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **47.2ms** | 79.0ms | **1.67x** | **1.57ms** | 48.0ms | **30.6x**\* | 190.7MB | 105.1MB |
| snappy | **45.3ms** | 77.6ms | **1.71x** | **14.2ms** | 45.2ms | **3.18x** | 94.9MB | 103.8MB |
| zstd | **45.2ms** | 83.6ms | **1.85x** | **15.1ms** | 63.2ms | **4.18x** | 91.2MB | 98.1MB |
| lz4 | **43.3ms** | 82.5ms | **1.91x** | **16.8ms** | 45.1ms | **2.69x** | 95.0MB | 104.2MB |

</div>

<br/>

##### 1M rows vs polars

<div align="center">

| Codec | Carquet Write | polars Write | W ratio | Carquet Read | polars Read | R ratio | Carquet Size | polars Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **9.27ms** | 10.1ms | **1.09x** | **0.22ms** | 6.17ms | **28.0x**\* | 19.1MB | 12.6MB |
| snappy | **9.07ms** | 10.2ms | **1.12x** | **2.70ms** | 6.62ms | **2.45x** | 10.6MB | 11.5MB |
| zstd | **10.2ms** | 10.8ms | **1.06x** | **2.93ms** | 8.44ms | **2.88x** | 9.74MB | 10.1MB |
| lz4 | **8.88ms** | 10.5ms | **1.18x** | **2.79ms** | 6.92ms | **2.48x** | 10.6MB | 11.5MB |

</div>

<br/>

##### 100K rows vs polars

<div align="center">

| Codec | Carquet Write | polars Write | W ratio | Carquet Read | polars Read | R ratio | Carquet Size | polars Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.06ms** | 3.35ms | **3.16x** | **0.04ms** | 2.19ms | **54.8x**\* | 1.91MB | 1.26MB |
| snappy | **2.21ms** | 3.69ms | **1.67x** | **0.53ms** | 2.97ms | **5.60x** | 1.06MB | 1.15MB |
| zstd | **2.62ms** | 4.68ms | **1.79x** | **0.53ms** | 4.55ms | **8.58x** | 0.97MB | 1.01MB |
| lz4 | **2.27ms** | 3.72ms | **1.64x** | **0.90ms** | 3.00ms | **3.33x** | 1.06MB | 1.15MB |

</div>

<br/>

##### 10M rows vs DuckDB

<div align="center">

| Codec | Carquet Write | DuckDB Write | W ratio | Carquet Read | DuckDB Read | R ratio | Carquet Size | DuckDB Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **47.2ms** | 340ms | **7.21x** | **1.57ms** | 38.3ms | **24.4x**\* | 190.7MB | 105.7MB |
| snappy | **45.3ms** | 302ms | **6.67x** | **14.2ms** | 44.2ms | **3.11x** | 94.9MB | 104.5MB |
| zstd | **45.2ms** | 320ms | **7.09x** | **15.1ms** | 51.2ms | **3.39x** | 91.2MB | 99.1MB |
| lz4 | **43.3ms** | 321ms | **7.41x** | **16.8ms** | 40.1ms | **2.39x** | 95.0MB | 104.9MB |

</div>

<br/>

##### 1M rows vs DuckDB

<div align="center">

| Codec | Carquet Write | DuckDB Write | W ratio | Carquet Read | DuckDB Read | R ratio | Carquet Size | DuckDB Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **9.27ms** | 39.0ms | **4.21x** | **0.22ms** | 7.33ms | **33.3x**\* | 19.1MB | 16.1MB |
| snappy | **9.07ms** | 37.2ms | **4.10x** | **2.70ms** | 7.31ms | **2.71x** | 10.6MB | 12.4MB |
| zstd | **10.2ms** | 41.9ms | **4.11x** | **2.93ms** | 10.9ms | **3.73x** | 9.74MB | 9.92MB |
| lz4 | **8.88ms** | 40.5ms | **4.56x** | **2.79ms** | 8.07ms | **2.89x** | 10.6MB | 12.3MB |

</div>

<br/>

##### 100K rows vs DuckDB

<div align="center">

| Codec | Carquet Write | DuckDB Write | W ratio | Carquet Read | DuckDB Read | R ratio | Carquet Size | DuckDB Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.06ms** | 3.91ms | **3.69x** | **0.04ms** | 4.62ms | **115.5x**\* | 1.91MB | 1.61MB |
| snappy | **2.21ms** | 5.39ms | **2.44x** | **0.53ms** | 7.46ms | **14.1x** | 1.06MB | 1.23MB |
| zstd | **2.62ms** | 6.78ms | **2.59x** | **0.53ms** | 8.72ms | **16.5x** | 0.97MB | 0.99MB |
| lz4 | **2.27ms** | 5.43ms | **2.39x** | **0.90ms** | 6.44ms | **7.16x** | 1.06MB | 1.23MB |

</div>

<br/>

##### Same-file cross-read (10M rows)

Both libraries read the **same** Parquet file, the fairest apples-to-apples comparison.

<div align="center">

| Codec | Writer | Carquet Read | Arrow C++ Read | Ratio |
|-------|--------|-------------|----------------|-------|
| none | Carquet | **1.54ms** | 35.2ms | **22.9x**\* |
| none | Arrow | **8.86ms** | 30.8ms | **3.48x**\* |
| snappy | Carquet | **17.8ms** | 30.5ms | **1.72x** |
| snappy | Arrow | **15.9ms** | 51.3ms | **3.22x** |
| zstd | Carquet | **19.4ms** | 31.3ms | **1.61x** |
| zstd | Arrow | **15.7ms** | 41.7ms | **2.66x** |
| lz4 | Carquet | **14.3ms** | 30.9ms | **2.15x** |
| lz4 | Arrow | **15.4ms** | 32.0ms | **2.08x** |

</div>

<br/>

##### Same-file cross-read vs polars (10M rows)

Each library reads the file carquet's benchmark writes and the file polars writes with its own settings.

<div align="center">

| Codec | Writer | Carquet Read | polars Read | Ratio | File |
|-------|--------|-------------|-------------|-------|------|
| none | Carquet | **1.55ms** | 38.0ms | **24.5x**\* | 190.7MB |
| none | polars | **27.7ms** | 38.6ms | **1.39x** | 105.1MB |
| snappy | Carquet | **14.6ms** | 65.7ms | **4.52x** | 94.9MB |
| snappy | polars | **30.6ms** | 34.5ms | **1.13x** | 103.8MB |
| zstd | Carquet | **18.0ms** | 72.3ms | **4.02x** | 91.2MB |
| zstd | polars | **32.9ms** | 53.6ms | **1.63x** | 98.1MB |
| lz4 | Carquet | **16.7ms** | 69.3ms | **4.14x** | 95.0MB |
| lz4 | polars | **29.7ms** | 36.2ms | **1.22x** | 104.2MB |

</div>

\* Zero-copy mmap path. fastparquet reads through pandas and cannot write BYTE_STREAM_SPLIT or page checksums, so its rows are less directly comparable.

polars uses its own Rust Parquet reader and writer (`use_pyarrow=False`, its default) and DuckDB its own C++ ones (`COPY ... TO` from an in-memory table, `read_parquet` fetched as an Arrow table), with the same data, row group size, zstd level and LZ4_RAW for `lz4`. polars cannot write BYTE_STREAM_SPLIT or page checksums; both pick their encodings themselves and dictionary-encode `id` and `category`, with or without a codec. Without a codec carquet keeps PLAIN, so that such a file is read straight from the mmap: it then writes 190.7 MB where polars and DuckDB write 105 MB, and the time of an uncompressed write follows the bytes put through the file system. Reads are compared fairly by the same-file table.

</details>

<details>
<summary><b>Full ARM results</b> (Apple M3, macOS)</summary>

<br/>

*Carquet 0.9.1, MacBook Air M3, 16GB RAM, macOS 26.5, Arrow C++ 26.0.1, PyArrow 26.0.1, fastparquet 2026.9.0, polars 2.1.0, DuckDB 2.0.0, Arrow Rust 60.2.0, parquet-go 0.33.1, Parquet Java 1.17.1, Parquet.Net 6.1.0, ZSTD level 1, measured on 2026-12-12. Raw report: [`site/bench.json`](site/bench.json).*

##### 10M rows vs Arrow C++

<div align="center">

| Codec | Carquet Write | Arrow C++ Write | W ratio | Carquet Read | Arrow C++ Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 114ms | **2.57x** | **0.25ms** | 13.9ms | **55.5x**\* | 190.7MB |
| snappy | **27.7ms** | 232ms | **8.37x** | **6.77ms** | 22.0ms | **3.25x** | 94.9MB |
| zstd | **28.7ms** | 328ms | **11.4x** | **7.13ms** | 26.0ms | **3.65x** | 91.2MB |
| lz4 | **28.3ms** | 242ms | **8.56x** | **6.91ms** | 17.2ms | **2.49x** | 95.0MB |

</div>

<br/>

##### 1M rows vs Arrow C++

<div align="center">

| Codec | Carquet Write | Arrow C++ Write | W ratio | Carquet Read | Arrow C++ Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 12.0ms | **2.25x** | **0.05ms** | 1.47ms | **29.4x**\* | 19.1MB |
| snappy | **3.98ms** | 24.4ms | **6.14x** | **0.85ms** | 2.31ms | **2.72x** | 9.77MB |
| zstd | **4.12ms** | 33.5ms | **8.12x** | **1.08ms** | 2.55ms | **2.36x** | 9.18MB |
| lz4 | **3.66ms** | 25.5ms | **6.96x** | **0.86ms** | 1.71ms | **1.99x** | 9.52MB |

</div>

<br/>

##### 100K rows vs Arrow C++

<div align="center">

| Codec | Carquet Write | Arrow C++ Write | W ratio | Carquet Read | Arrow C++ Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 1.61ms | **2.27x** | **0.02ms** | 0.22ms | **11.0x**\* | 1.91MB |
| snappy | **0.44ms** | 2.60ms | **5.91x** | **0.15ms** | 0.90ms | **6.00x** | 0.98MB |
| zstd | **0.62ms** | 3.61ms | **5.82x** | **0.23ms** | 1.05ms | **4.57x** | 0.92MB |
| lz4 | **0.38ms** | 2.77ms | **7.29x** | **0.13ms** | 0.63ms | **4.85x** | 0.95MB |

</div>

<br/>

##### 10M rows vs PyArrow

<div align="center">

| Codec | Carquet Write | PyArrow Write | W ratio | Carquet Read | PyArrow Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 165ms | **3.71x** | **0.25ms** | 24.2ms | **96.8x**\* | 190.7MB |
| snappy | **27.7ms** | 269ms | **9.71x** | **6.77ms** | 36.2ms | **5.35x** | 94.9MB |
| zstd | **28.7ms** | 382ms | **13.3x** | **7.13ms** | 38.6ms | **5.42x** | 91.2MB |
| lz4 | **28.3ms** | 288ms | **10.2x** | **6.91ms** | 27.1ms | **3.92x** | 95.0MB |

</div>

<br/>

##### 1M rows vs PyArrow

<div align="center">

| Codec | Carquet Write | PyArrow Write | W ratio | Carquet Read | PyArrow Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 17.1ms | **3.21x** | **0.05ms** | 2.59ms | **51.8x**\* | 19.1MB |
| snappy | **3.98ms** | 28.0ms | **7.03x** | **0.85ms** | 3.47ms | **4.08x** | 9.77MB |
| zstd | **4.12ms** | 38.9ms | **9.43x** | **1.08ms** | 3.88ms | **3.59x** | 9.18MB |
| lz4 | **3.66ms** | 29.4ms | **8.04x** | **0.86ms** | 2.84ms | **3.30x** | 9.52MB |

</div>

<br/>

##### 100K rows vs PyArrow

<div align="center">

| Codec | Carquet Write | PyArrow Write | W ratio | Carquet Read | PyArrow Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 2.04ms | **2.87x** | **0.02ms** | 0.25ms | **12.5x**\* | 1.91MB |
| snappy | **0.44ms** | 2.87ms | **6.52x** | **0.15ms** | 0.66ms | **4.40x** | 0.98MB |
| zstd | **0.62ms** | 4.09ms | **6.60x** | **0.23ms** | 0.72ms | **3.13x** | 0.92MB |
| lz4 | **0.38ms** | 3.08ms | **8.11x** | **0.13ms** | 0.43ms | **3.31x** | 0.95MB |

</div>

<br/>

##### 10M rows vs fastparquet

<div align="center">

| Codec | Carquet Write | fastparquet Write | W ratio | Carquet Read | fastparquet Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 64.3ms | **1.45x** | **0.25ms** | 44.9ms | **180x**\* | 190.7MB |
| snappy | **27.7ms** | 199ms | **7.18x** | **6.77ms** | 101ms | **14.8x** | 94.9MB |
| zstd | **28.7ms** | 318ms | **11.1x** | **7.13ms** | 186ms | **26.0x** | 91.2MB |
| lz4 | **28.3ms** | 237ms | **8.38x** | **6.91ms** | 53.0ms | **7.66x** | 95.0MB |

</div>

<br/>

##### 1M rows vs fastparquet

<div align="center">

| Codec | Carquet Write | fastparquet Write | W ratio | Carquet Read | fastparquet Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 7.64ms | **1.43x** | **0.05ms** | 2.93ms | **58.6x**\* | 19.1MB |
| snappy | **3.98ms** | 22.1ms | **5.57x** | **0.85ms** | 10.1ms | **11.8x** | 9.77MB |
| zstd | **4.12ms** | 33.6ms | **8.17x** | **1.08ms** | 18.1ms | **16.7x** | 9.18MB |
| lz4 | **3.66ms** | 21.7ms | **5.94x** | **0.86ms** | 5.08ms | **5.91x** | 9.52MB |

</div>

<br/>

##### 100K rows vs fastparquet

<div align="center">

| Codec | Carquet Write | fastparquet Write | W ratio | Carquet Read | fastparquet Read | R ratio | Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 1.04ms | **1.46x** | **0.02ms** | 0.54ms | **27.0x**\* | 1.91MB |
| snappy | **0.44ms** | 2.38ms | **5.41x** | **0.15ms** | 1.21ms | **8.07x** | 0.98MB |
| zstd | **0.62ms** | 3.47ms | **5.60x** | **0.23ms** | 2.08ms | **9.04x** | 0.92MB |
| lz4 | **0.38ms** | 2.30ms | **6.05x** | **0.13ms** | 0.73ms | **5.62x** | 0.95MB |

</div>

<br/>

##### 10M rows vs polars

<div align="center">

| Codec | Carquet Write | polars Write | W ratio | Carquet Read | polars Read | R ratio | Carquet Size | polars Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 44.3ms | **36.1ms** | 0.82x | **0.25ms** | 23.5ms | **94.0x**\* | 190.7MB | 105.1MB |
| snappy | **27.7ms** | 36.0ms | **1.30x** | **6.77ms** | 26.7ms | **3.95x** | 94.9MB | 103.8MB |
| zstd | **28.7ms** | 45.6ms | **1.59x** | **7.13ms** | 37.5ms | **5.26x** | 91.2MB | 98.1MB |
| lz4 | **28.3ms** | 38.1ms | **1.35x** | **6.91ms** | 27.1ms | **3.92x** | 95.0MB | 104.2MB |

</div>

<br/>

##### 1M rows vs polars

<div align="center">

| Codec | Carquet Write | polars Write | W ratio | Carquet Read | polars Read | R ratio | Carquet Size | polars Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 5.33ms | **4.45ms** | 0.83x | **0.05ms** | 2.67ms | **53.4x**\* | 19.1MB | 12.6MB |
| snappy | **3.98ms** | 4.21ms | **1.06x** | **0.85ms** | 2.80ms | **3.29x** | 9.77MB | 11.5MB |
| zstd | **4.12ms** | 5.38ms | **1.31x** | **1.08ms** | 3.84ms | **3.56x** | 9.18MB | 10.1MB |
| lz4 | **3.66ms** | 4.42ms | **1.21x** | **0.86ms** | 2.80ms | **3.26x** | 9.52MB | 11.5MB |

</div>

<br/>

##### 100K rows vs polars

<div align="center">

| Codec | Carquet Write | polars Write | W ratio | Carquet Read | polars Read | R ratio | Carquet Size | polars Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 0.71ms | **0.68ms** | 0.96x | **0.02ms** | 0.32ms | **16.0x**\* | 1.91MB | 1.26MB |
| snappy | **0.44ms** | 0.88ms | **2.00x** | **0.15ms** | 0.44ms | **2.93x** | 0.98MB | 1.15MB |
| zstd | **0.62ms** | 1.03ms | **1.66x** | **0.23ms** | 1.07ms | **4.65x** | 0.92MB | 1.01MB |
| lz4 | **0.38ms** | 0.95ms | **2.50x** | **0.13ms** | 0.43ms | **3.31x** | 0.95MB | 1.15MB |

</div>

<br/>

##### 10M rows vs DuckDB

<div align="center">

| Codec | Carquet Write | DuckDB Write | W ratio | Carquet Read | DuckDB Read | R ratio | Carquet Size | DuckDB Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 112ms | **2.52x** | **0.25ms** | 23.3ms | **93.2x**\* | 190.7MB | 105.7MB |
| snappy | **27.7ms** | 112ms | **4.02x** | **6.77ms** | 25.3ms | **3.74x** | 94.9MB | 104.5MB |
| zstd | **28.7ms** | 127ms | **4.41x** | **7.13ms** | 36.6ms | **5.14x** | 91.2MB | 99.1MB |
| lz4 | **28.3ms** | 116ms | **4.09x** | **6.91ms** | 25.4ms | **3.67x** | 95.0MB | 104.9MB |

</div>

<br/>

##### 1M rows vs DuckDB

<div align="center">

| Codec | Carquet Write | DuckDB Write | W ratio | Carquet Read | DuckDB Read | R ratio | Carquet Size | DuckDB Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 9.92ms | **1.86x** | **0.05ms** | 2.90ms | **58.0x**\* | 19.1MB | 16.1MB |
| snappy | **3.98ms** | 10.2ms | **2.55x** | **0.85ms** | 3.58ms | **4.21x** | 9.77MB | 12.3MB |
| zstd | **4.12ms** | 11.4ms | **2.77x** | **1.08ms** | 5.19ms | **4.81x** | 9.18MB | 9.92MB |
| lz4 | **3.66ms** | 10.7ms | **2.93x** | **0.86ms** | 3.11ms | **3.62x** | 9.52MB | 12.3MB |

</div>

<br/>

##### 100K rows vs DuckDB

<div align="center">

| Codec | Carquet Write | DuckDB Write | W ratio | Carquet Read | DuckDB Read | R ratio | Carquet Size | DuckDB Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 1.84ms | **2.59x** | **0.02ms** | 0.58ms | **29.0x**\* | 1.91MB | 1.61MB |
| snappy | **0.44ms** | 2.50ms | **5.68x** | **0.15ms** | 0.98ms | **6.53x** | 0.98MB | 1.23MB |
| zstd | **0.62ms** | 3.59ms | **5.79x** | **0.23ms** | 1.65ms | **7.17x** | 0.92MB | 0.99MB |
| lz4 | **0.38ms** | 2.83ms | **7.45x** | **0.13ms** | 0.72ms | **5.54x** | 0.95MB | 1.23MB |

</div>

<br/>

##### 10M rows vs Arrow Rust

<div align="center">

| Codec | Carquet Write | Arrow Rust Write | W ratio | Carquet Read | Arrow Rust Read | R ratio | Carquet Size | Arrow Rust Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 134ms | **3.03x** | **0.25ms** | 21.8ms | **87.1x**\* | 190.7MB | 105.1MB |
| snappy | **27.7ms** | 148ms | **5.32x** | **6.77ms** | 26.1ms | **3.86x** | 94.9MB | 94.9MB |
| zstd | **28.7ms** | 167ms | **5.80x** | **7.13ms** | 30.4ms | **4.27x** | 91.2MB | 91.2MB |
| lz4 | **28.3ms** | 148ms | **5.22x** | **6.91ms** | 27.8ms | **4.03x** | 95.0MB | 94.9MB |

</div>

<br/>

##### 1M rows vs Arrow Rust

<div align="center">

| Codec | Carquet Write | Arrow Rust Write | W ratio | Carquet Read | Arrow Rust Read | R ratio | Carquet Size | Arrow Rust Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 19.3ms | **3.62x** | **0.05ms** | 1.80ms | **36.0x**\* | 19.1MB | 12.6MB |
| snappy | **3.98ms** | 22.5ms | **5.66x** | **0.85ms** | 3.76ms | **4.42x** | 9.77MB | 10.6MB |
| zstd | **4.12ms** | 27.1ms | **6.58x** | **1.08ms** | 4.63ms | **4.29x** | 9.18MB | 9.74MB |
| lz4 | **3.66ms** | 22.9ms | **6.26x** | **0.86ms** | 3.16ms | **3.67x** | 9.52MB | 10.6MB |

</div>

<br/>

##### 100K rows vs Arrow Rust

<div align="center">

| Codec | Carquet Write | Arrow Rust Write | W ratio | Carquet Read | Arrow Rust Read | R ratio | Carquet Size | Arrow Rust Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 2.18ms | **3.07x** | **0.02ms** | 0.18ms | **9.00x**\* | 1.91MB | 1.27MB |
| snappy | **0.44ms** | 2.50ms | **5.68x** | **0.15ms** | 0.38ms | **2.53x** | 0.98MB | 1.06MB |
| zstd | **0.62ms** | 2.80ms | **4.52x** | **0.23ms** | 0.47ms | **2.04x** | 0.92MB | 0.97MB |
| lz4 | **0.38ms** | 2.64ms | **6.95x** | **0.13ms** | 0.32ms | **2.46x** | 0.95MB | 1.06MB |

</div>

<br/>

##### 10M rows vs parquet-go

<div align="center">

| Codec | Carquet Write | parquet-go Write | W ratio | Carquet Read | parquet-go Read | R ratio | Carquet Size | parquet-go Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 118ms | **2.66x** | **0.25ms** | 780ms | **3121x**\* | 190.7MB | 190.8MB |
| snappy | **27.7ms** | 363ms | **13.1x** | **6.77ms** | 835ms | **123x** | 94.9MB | 133.1MB |
| zstd | **28.7ms** | 374ms | **13.0x** | **7.13ms** | 844ms | **118x** | 91.2MB | 107.1MB |
| lz4 | **28.3ms** | 334ms | **11.8x** | **6.91ms** | 797ms | **115x** | 95.0MB | 129.4MB |

</div>

<br/>

##### 1M rows vs parquet-go

<div align="center">

| Codec | Carquet Write | parquet-go Write | W ratio | Carquet Read | parquet-go Read | R ratio | Carquet Size | parquet-go Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 11.3ms | **2.12x** | **0.05ms** | 81.4ms | **1627x**\* | 19.1MB | 19.1MB |
| snappy | **3.98ms** | 36.6ms | **9.19x** | **0.85ms** | 87.0ms | **102x** | 9.77MB | 13.3MB |
| zstd | **4.12ms** | 37.2ms | **9.02x** | **1.08ms** | 87.3ms | **80.8x** | 9.18MB | 10.7MB |
| lz4 | **3.66ms** | 33.0ms | **9.02x** | **0.86ms** | 83.3ms | **96.9x** | 9.52MB | 13.0MB |

</div>

<br/>

##### 100K rows vs parquet-go

<div align="center">

| Codec | Carquet Write | parquet-go Write | W ratio | Carquet Read | parquet-go Read | R ratio | Carquet Size | parquet-go Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 1.50ms | **2.11x** | **0.02ms** | 11.2ms | **560x**\* | 1.91MB | 1.91MB |
| snappy | **0.44ms** | 3.80ms | **8.64x** | **0.15ms** | 11.7ms | **77.9x** | 0.98MB | 1.33MB |
| zstd | **0.62ms** | 3.95ms | **6.37x** | **0.23ms** | 11.9ms | **51.8x** | 0.92MB | 1.07MB |
| lz4 | **0.38ms** | 3.46ms | **9.11x** | **0.13ms** | 11.6ms | **88.9x** | 0.95MB | 1.30MB |

</div>

<br/>

##### 10M rows vs Parquet Java

<div align="center">

| Codec | Carquet Write | Parquet Java Write | W ratio | Carquet Read | Parquet Java Read | R ratio | Carquet Size | Parquet Java Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 914ms | **20.6x** | **0.25ms** | 612ms | **2449x**\* | 190.7MB | 104.1MB |
| snappy | **27.7ms** | 1107ms | **40.0x** | **6.77ms** | 624ms | **92.2x** | 94.9MB | 94.5MB |
| zstd | **28.7ms** | 1150ms | **40.1x** | **7.13ms** | 623ms | **87.4x** | 91.2MB | 92.4MB |
| lz4 | **28.3ms** | 1094ms | **38.6x** | **6.91ms** | 628ms | **90.8x** | 95.0MB | 94.4MB |

</div>

<br/>

##### 1M rows vs Parquet Java

<div align="center">

| Codec | Carquet Write | Parquet Java Write | W ratio | Carquet Read | Parquet Java Read | R ratio | Carquet Size | Parquet Java Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 112ms | **21.0x** | **0.05ms** | 61.6ms | **1231x**\* | 19.1MB | 11.7MB |
| snappy | **3.98ms** | 126ms | **31.8x** | **0.85ms** | 69.4ms | **81.6x** | 9.77MB | 10.1MB |
| zstd | **4.12ms** | 127ms | **30.9x** | **1.08ms** | 68.7ms | **63.6x** | 9.18MB | 9.56MB |
| lz4 | **3.66ms** | 121ms | **33.2x** | **0.86ms** | 66.8ms | **77.6x** | 9.52MB | 10.1MB |

</div>

<br/>

##### 100K rows vs Parquet Java

<div align="center">

| Codec | Carquet Write | Parquet Java Write | W ratio | Carquet Read | Parquet Java Read | R ratio | Carquet Size | Parquet Java Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 12.4ms | **17.4x** | **0.02ms** | 7.68ms | **384x**\* | 1.91MB | 1.26MB |
| snappy | **0.44ms** | 15.8ms | **36.0x** | **0.15ms** | 9.18ms | **61.2x** | 0.98MB | 1.06MB |
| zstd | **0.62ms** | 14.8ms | **23.8x** | **0.23ms** | 9.76ms | **42.4x** | 0.92MB | 0.98MB |
| lz4 | **0.38ms** | 14.2ms | **37.5x** | **0.13ms** | 10.7ms | **82.1x** | 0.95MB | 1.06MB |

</div>

<br/>

##### 10M rows vs Parquet.Net

<div align="center">

| Codec | Carquet Write | Parquet.Net Write | W ratio | Carquet Read | Parquet.Net Read | R ratio | Carquet Size | Parquet.Net Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 57.1ms | **1.29x** | **0.25ms** | 25.0ms | **100.0x**\* | 190.7MB | 190.7MB |
| snappy | **27.7ms** | 192ms | **6.93x** | **6.77ms** | 101ms | **14.9x** | 94.9MB | 134.2MB |
| zstd | **28.7ms** | 328ms | **11.4x** | **7.13ms** | 179ms | **25.1x** | 91.2MB | 102.5MB |
| lz4 | **28.3ms** | 227ms | **8.01x** | **6.91ms** | 69.5ms | **10.1x** | 95.0MB | 132.2MB |

</div>

<br/>

##### 1M rows vs Parquet.Net

<div align="center">

| Codec | Carquet Write | Parquet.Net Write | W ratio | Carquet Read | Parquet.Net Read | R ratio | Carquet Size | Parquet.Net Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 6.38ms | **1.20x** | **0.05ms** | 2.11ms | **42.2x**\* | 19.1MB | 19.1MB |
| snappy | **3.98ms** | 23.9ms | **5.99x** | **0.85ms** | 10.7ms | **12.6x** | 9.77MB | 13.4MB |
| zstd | **4.12ms** | 34.3ms | **8.32x** | **1.08ms** | 26.2ms | **24.3x** | 9.18MB | 10.3MB |
| lz4 | **3.66ms** | 22.8ms | **6.22x** | **0.86ms** | 7.35ms | **8.55x** | 9.52MB | 13.2MB |

</div>

<br/>

##### 100K rows vs Parquet.Net

<div align="center">

| Codec | Carquet Write | Parquet.Net Write | W ratio | Carquet Read | Parquet.Net Read | R ratio | Carquet Size | Parquet.Net Size |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 0.87ms | **1.23x** | **0.02ms** | 0.34ms | **17.0x**\* | 1.91MB | 1.91MB |
| snappy | **0.44ms** | 2.55ms | **5.80x** | **0.15ms** | 1.56ms | **10.4x** | 0.98MB | 1.34MB |
| zstd | **0.62ms** | 6.44ms | **10.4x** | **0.23ms** | 3.01ms | **13.1x** | 0.92MB | 1.03MB |
| lz4 | **0.38ms** | 2.46ms | **6.47x** | **0.13ms** | 1.01ms | **7.77x** | 0.95MB | 1.32MB |

</div>

<br/>

##### Same-file cross-read (10M rows)

Both libraries read the **same** Parquet file, the fairest apples-to-apples comparison.

<div align="center">

| Codec | Writer | Carquet Read | Arrow C++ Read | Ratio |
|-------|--------|-------------|----------------|-------|
| none | Carquet | **0.25ms** | 16.4ms | **65.4x**\* |
| none | Arrow | **0.93ms** | 14.0ms | **15.0x**\* |
| snappy | Carquet | **6.75ms** | 17.1ms | **2.54x** |
| snappy | Arrow | **13.9ms** | 23.4ms | **1.68x** |
| zstd | Carquet | **7.58ms** | 18.3ms | **2.42x** |
| zstd | Arrow | **17.5ms** | 29.8ms | **1.70x** |
| lz4 | Carquet | **7.07ms** | 18.4ms | **2.61x** |
| lz4 | Arrow | **9.17ms** | 17.1ms | **1.86x** |

</div>

<br/>

##### Same-file cross-read vs polars (10M rows)

Each library reads the file carquet's benchmark writes and the file polars writes with its own settings.

<div align="center">

| Codec | Writer | Carquet Read | polars Read | Ratio | File |
|-------|--------|-------------|-------------|-------|------|
| none | Carquet | **0.25ms** | 30.0ms | **120.1x**\* | 190.7MB |
| none | polars | **8.39ms** | 23.3ms | **2.78x** | 105.1MB |
| snappy | Carquet | **6.75ms** | 31.6ms | **4.68x** | 94.9MB |
| snappy | polars | **9.55ms** | 24.7ms | **2.59x** | 103.8MB |
| zstd | Carquet | **7.58ms** | 32.8ms | **4.33x** | 91.2MB |
| zstd | polars | **14.7ms** | 34.0ms | **2.32x** | 98.1MB |
| lz4 | Carquet | **7.07ms** | 32.2ms | **4.55x** | 95.0MB |
| lz4 | polars | **9.43ms** | 24.4ms | **2.59x** | 104.2MB |

</div>

\* Zero-copy mmap path. fastparquet reads through pandas and cannot write BYTE_STREAM_SPLIT or page checksums, so its rows are less directly comparable.

polars uses its own Rust Parquet reader and writer (`use_pyarrow=False`, its default) and DuckDB its own C++ ones (`COPY ... TO` from an in-memory table, `read_parquet` fetched as an Arrow table), with the same data, row group size, zstd level and LZ4_RAW for `lz4`. polars cannot write BYTE_STREAM_SPLIT or page checksums; both pick their encodings themselves and dictionary-encode `id` and `category`, with or without a codec. Without a codec carquet keeps PLAIN, so that such a file is read straight from the mmap: it then writes 190.7 MB where polars and DuckDB write 105 MB, and the time of an uncompressed write follows the bytes put through the file system. Reads are compared fairly by the same-file table.

</details>

<details>
<summary><b>Full Windows results</b> (Intel Haswell VM, MSVC)</summary>

<br/>

*Carquet 0.7.3 built with MSVC 19.44 (x64 Release, OpenMP), OpenStack VM with 4 vCPU (Intel Haswell, 3.1 GHz), 14.6GB RAM, virtual SAS disk, Windows Server 2025, Arrow C++ 24.0.0 (conda-forge), ZSTD level 1, measured on 2026-11-02. Cold reads go to the virtual disk, which narrows the read ratios; writes and the zero-copy path are CPU-bound.*

##### 10M rows vs Arrow C++

<div align="center">

| Codec | Carquet Write | Arrow C++ Write | W ratio | Carquet Read | Arrow C++ Read | R ratio | Size |
|-------|--------------|-----------------|---------|-------------|----------------|---------|------|
| none | **182ms** | 382ms | **2.10x** | **2.04ms** | 126.5ms | **62.0x**\* | 190.7MB |
| snappy | **175ms** | 594ms | **3.39x** | **115.6ms** | 134.9ms | **1.17x** | 125.1MB |
| zstd | **242ms** | 927ms | **3.83x** | **140.7ms** | 159.2ms | **1.13x** | 95.3MB |
| lz4 | **178ms** | 527ms | **2.96x** | **95.5ms** | 99.9ms | **1.05x** | 122.9MB |

</div>

<br/>

##### 1M rows vs Arrow C++

<div align="center">

| Codec | Carquet Write | Arrow C++ Write | W ratio | Carquet Read | Arrow C++ Read | R ratio |
|-------|--------------|-----------------|---------|-------------|----------------|---------|
| none | **15.6ms** | 37.6ms | **2.41x** | **0.44ms** | 13.72ms | **31.2x**\* |
| snappy | **25.4ms** | 61.2ms | **2.41x** | **14.01ms** | 16.31ms | **1.16x** |
| zstd | **30.4ms** | 94.3ms | **3.10x** | **17.09ms** | 18.38ms | **1.08x** |
| lz4 | **26.4ms** | 53.8ms | **2.04x** | 13.07ms | **12.89ms** | 0.99x |

</div>

<br/>

##### 100K rows vs Arrow C++

<div align="center">

| Codec | Carquet Write | Arrow C++ Write | W ratio | Carquet Read | Arrow C++ Read | R ratio |
|-------|--------------|-----------------|---------|-------------|----------------|---------|
| none | **3.53ms** | 3.95ms | **1.12x** | **0.16ms** | 2.13ms | **13.3x**\* |
| snappy | **5.60ms** | 6.23ms | **1.11x** | **2.79ms** | 3.92ms | **1.41x** |
| zstd | **7.11ms** | 9.79ms | **1.38x** | **2.86ms** | 4.36ms | **1.52x** |
| lz4 | **5.75ms** | 5.82ms | **1.01x** | 2.22ms | **2.15ms** | 0.97x |

</div>

<br/>

##### Same-file cross-read (10M rows)

<div align="center">

| Codec | Writer | Carquet Read | Arrow C++ Read | Ratio |
|-------|--------|-------------|----------------|-------|
| none | Carquet | **2.65ms** | 116.9ms | **44.1x**\* |
| none | Arrow | **5.29ms** | 126.6ms | **23.9x**\* |
| snappy | Carquet | **115.2ms** | 135.0ms | **1.17x** |
| snappy | Arrow | **112.7ms** | 146.2ms | **1.30x** |
| zstd | Carquet | **137.7ms** | 150.5ms | **1.09x** |
| zstd | Arrow | **134.9ms** | 155.3ms | **1.15x** |
| lz4 | Carquet | **92.1ms** | 95.6ms | **1.04x** |
| lz4 | Arrow | **89.7ms** | 98.1ms | **1.09x** |

</div>

\* Zero-copy mmap path

</details>

<details>
<summary><b>Running the benchmarks yourself</b></summary>

<br/>

```bash
make benchmark                                    # Release build of the benchmark programs into build/
./build/benchmark_carquet                         # carquet alone
python3 benchmark/run_benchmark.py --skip-xlarge  # full comparison with PyArrow (+ Arrow C++ if built)
```

<div align="center">

| `run_benchmark.py` flag / variable | Effect |
|---|---|
| `--quick` | Only the 10M-row configs (what the chart shows) |
| `--skip-xlarge` | Skip the 100M-row configs (~2 GB per codec, 30+ minutes) |
| `--fastparquet` | Also compare fastparquet (`pip install fastparquet pandas`) |
| `--polars` | Also compare polars' own Rust Parquet reader / writer (`pip install polars`) |
| `--duckdb` | Also compare DuckDB's own C++ Parquet reader / writer (`pip install duckdb pyarrow`) |
| `--no-pyarrow` / `--no-arrow-cpp` | Skip PyArrow / Arrow C++ |
| `--iterations N` | Fixed iteration count (default: auto, 11–51) |
| `--build-dir DIR` / `--temp-dir DIR` | Where the binaries live / where test files are written |
| `CARQUET_BENCH_ZSTD_LEVEL=3` | ZSTD level (default 1) |
| `CARQUET_BENCH_PHASE=write` | `benchmark_carquet` only: time one phase (`write`, `read`, `read_nommap`), the others run once (for profiling) |

</div>

Always benchmark a **Release** build: `make benchmark` reconfigures `build/` as Release; a leftover Debug `build/` makes carquet look several times slower. `make native` + `-DCARQUET_BUILD_BENCHMARKS=ON` gives the host-tuned numbers.

fastparquet uses the same data, row group size, no dictionary and zstd level, and LZ4_RAW for `lz4`. It cannot write BYTE_STREAM_SPLIT or page checksums, and it reads through pandas, so its numbers are less directly comparable than Arrow's.

polars runs with its native reader and writer (not through PyArrow), the same data, row group size, zstd level and LZ4_RAW for `lz4`. It cannot write BYTE_STREAM_SPLIT or page checksums, and it picks dictionary encoding itself (no switch), which makes its files smaller on this data.

The Arrow C++ comparison needs its own target (Arrow C++ found on the system, or pointed at with `CARQUET_ARROW_CPP_ROOT`):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCARQUET_NATIVE_ARCH=ON \
  -DCARQUET_BUILD_BENCHMARKS=ON -DCARQUET_BUILD_ARROW_CPP_BENCHMARK=ON \
  [-DCARQUET_ARROW_CPP_ROOT=/path/to/arrow-prefix]
cmake --build build -j
```

It uses the low-level `parquet::ParquetFileReader` API (no Arrow Table materialization) with parallel row group readers.

On Windows (Developer PowerShell for VS), Arrow C++ can come from conda-forge (`micromamba create -p C:\arrow -c conda-forge libarrow libparquet`); its DLLs must be on `PATH` when the benchmark runs:

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCARQUET_BUILD_BENCHMARKS=ON `
  -DCARQUET_BUILD_ARROW_CPP_BENCHMARK=ON -DCARQUET_ARROW_CPP_ROOT=C:/arrow/Library
cmake --build build
$env:PATH = "C:\arrow\Library\bin;$env:PATH"
python benchmark\run_benchmark.py --build-dir build --skip-xlarge --no-pyarrow
```

Keep the build and `--temp-dir` folders out of real-time antivirus scanning: Windows Defender scans every file the benchmark writes.

The README chart is drawn from the JSON a run leaves in `benchmark/`, in a light and a dark variant that GitHub picks from the reader's theme:

```bash
python3 benchmark/plot_readme_chart.py benchmark/bench_<version>_<os>_<arch>_<date>.json   # writes res/img/bench_10m_m3_{light,dark}.png (--name bench_10m_linux for the Linux figure)
```

</details>

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### Thirty seconds of carquet

```c
#include <carquet/carquet.h>

carquet_error_t err = CARQUET_ERROR_INIT;
carquet_schema_t* schema = carquet_schema_create(&err);
carquet_schema_add_column(schema, "id", CARQUET_PHYSICAL_INT64, NULL, CARQUET_REPETITION_REQUIRED, 0, 0);

carquet_writer_t* w = carquet_writer_create("ids.parquet", schema, NULL, &err);
int64_t ids[] = {1, 2, 3};
carquet_writer_write_batch(w, 0, ids, 3, NULL, NULL);
carquet_writer_close(w);

carquet_reader_t* r = carquet_reader_open("ids.parquet", NULL, &err);
printf("%lld rows\n", (long long)carquet_reader_num_rows(r));   /* 3 rows */
carquet_reader_close(r);
carquet_schema_free(schema);
```

> **Where carquet fits.** Arrow stays the right choice when you need its ecosystem (compute kernels, datasets, Flight, encryption). carquet is for C and C++ programs, embedded systems and language runtimes that only need to read and write Parquet quickly and correctly.

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### Installation

**Requirements:** a C11 compiler (GCC 4.9+, Clang 3.4+, MSVC 2015+) and CMake 3.16+ (or [xmake](#from-source-with-xmake)). zstd, zlib, lz4 and brotli are used from the system when present and fetched otherwise. OpenMP is optional (parallel reads and writes).

<br/>

#### From source, with `make`

The simplest route. `make` is a thin wrapper that calls CMake with the right flags, there is nothing else to configure:

```bash
git clone https://github.com/Vitruves/carquet.git && cd carquet
make                  # optimized Release build into build/
sudo make install     # library, headers, CLI, pkg-config and CMake package files
```

Then link with `-lcarquet`, `pkg-config --cflags --libs carquet`, or `find_package(carquet)` in CMake.

<div align="center">

| Command | What it does |
|---|---|
| `make` | Release static library + CLI (default) |
| `make native` | Same, tuned for this CPU (`-march=native`) |
| `make shared` | Shared library instead of static |
| `make debug` / `make test` | Debug build / build and run the test suite |
| `make install PREFIX=$HOME/.local` | Install to another prefix (default `/usr/local`) |

</div>

All targets and variables: [docs/building.md](docs/building.md#make-targets).

<br/>

#### From source, with `xmake`

[xmake](https://xmake.io) needs nothing else installed: it downloads pinned zstd 1.5.6, zlib 1.4, lz4 1.10.0 and brotli 1.1.0 and links them statically, so the `carquet` CLI has no runtime dependency.

```bash
git clone https://github.com/Vitruves/carquet.git && cd carquet
xmake                         # Release static library + CLI into build/<plat>/<arch>/release/
xmake install -o /usr/local   # headers, library and CLI (sudo if the prefix needs it)
```

A static install contains only `libcarquet.a`, so link the codecs yourself (`-lcarquet -lzstd -lz -llz4`, plus `-lbrotlienc -lbrotlidec -lbrotlicommon` unless built with `--brotli=n`). Configure with `xmake f --shared=y` instead for a self-contained shared library with the codecs built in.

<div align="center">

| `xmake f …` then `xmake` | What it does |
|---|---|
| `--shared=y` | Shared library with the codecs built in |
| `--native_arch=y` | Tune for this CPU (`-march=native`) |
| `--brotli=n` | Drop the BROTLI codec and its dependency |
| `--openmp=n` | Build without OpenMP |
| `-m debug --tests=y` | Debug build with tests (`xmake test`) |

</div>

All options: [docs/building.md](docs/building.md#xmake).

<br/>

#### In your CMake project

```cmake
include(FetchContent)
FetchContent_Declare(carquet GIT_REPOSITORY https://github.com/Vitruves/carquet.git GIT_TAG main)
FetchContent_MakeAvailable(carquet)
target_link_libraries(myapp PRIVATE carquet)
```

Or, after `make install`: `find_package(carquet REQUIRED)` and link `carquet::carquet`.

Set options before `FetchContent_MakeAvailable` (`set(CARQUET_BUILD_CLI OFF CACHE BOOL "" FORCE)`), or pass them as `-D` flags when building carquet on its own:

<div align="center">

| Option | Default | |
|---|:---:|---|
| `CARQUET_BUILD_SHARED` | OFF | Shared instead of static library |
| `CARQUET_BUILD_CLI` | ON | `carquet` CLI (turn OFF when embedding) |
| `CARQUET_NATIVE_ARCH` | OFF | `-march=native`, host-only binary |
| `CARQUET_ENABLE_BROTLI` | ON | OFF drops the libbrotli dependency |
| `CARQUET_BUNDLE_DEPS` | OFF | Always fetch and statically bundle the codecs |
| `CARQUET_ZSTD_TARGET` (and `_ZLIB_`, `_LZ4_`, `_BROTLI_`) | empty | Link your project's existing codec target |

</div>

All options: [docs/building.md](docs/building.md#cmake-options).

<br/>

#### Python

```bash
pip install carquet
```

Prebuilt wheels bundle the library for Linux, macOS and Windows; see the [Python API](#python-api).

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### Build configurations

All `make` targets and variables, every CMake and xmake option, Windows toolchains (MSVC, clang-cl, MinGW-w64), linking your own zstd / zlib / lz4 / brotli, tests, sanitizers and the Doxygen reference are documented in **[docs/building.md](docs/building.md)**.

<a id="ai-coding-agents"></a>

<details>
<summary><b>AI coding agents</b> (a ready-made skill for Claude Code and Codex)</summary>

<br/>

[`.agents/skills/carquet/`](.agents/skills/carquet/) is an [Agent Skill](https://agentskills.io) that teaches a coding agent how to integrate carquet into your project: build wiring (CMake, FetchContent, pkg-config, xmake), which API to use for what, complete recipes, the level / null-bitmap / lifetime rules, type mappings and the usual pitfalls with their fixes. Copy or link it into your repository and the agent picks it up automatically:

```bash
mkdir -p .claude/skills && cp -r path/to/carquet/.agents/skills/carquet .claude/skills/   # Claude Code
mkdir -p .agents/skills && cp -r path/to/carquet/.agents/skills/carquet .agents/skills/   # Codex CLI
ln -s ../../third_party/carquet/.agents/skills/carquet .claude/skills/carquet               # vendored: stays in sync
```

The same files also work as a personal skill (`~/.claude/skills/`, `~/.codex/skills/`).

</details>

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### C API

A Write and a Read example below; the [manual in `docs/`](docs/README.md) covers everything else.

<br/>

#### Write a Parquet File

```c
#include <carquet/carquet.h>

int main(void) {
    carquet_error_t err = CARQUET_ERROR_INIT;

    // Define schema
    carquet_schema_t* schema = carquet_schema_create(&err);
    carquet_schema_add_column(schema, "id",    CARQUET_PHYSICAL_INT64,  NULL, CARQUET_REPETITION_REQUIRED, 0, 0);
    carquet_schema_add_column(schema, "value", CARQUET_PHYSICAL_DOUBLE, NULL, CARQUET_REPETITION_REQUIRED, 0, 0);

    // Configure writer
    carquet_writer_options_t opts;
    carquet_writer_options_init(&opts);
    opts.compression = CARQUET_COMPRESSION_ZSTD;

    // Write
    carquet_writer_t* w = carquet_writer_create("output.parquet", schema, &opts, &err);

    int64_t ids[]    = {1, 2, 3, 4, 5};
    double values[]  = {1.1, 2.2, 3.3, 4.4, 5.5};
    carquet_writer_write_batch(w, 0, ids, 5, NULL, NULL);
    carquet_writer_write_batch(w, 1, values, 5, NULL, NULL);
    carquet_writer_close(w);

    carquet_schema_free(schema);
    return 0;
}
```

<br/>

#### Read a Parquet File

```c
#include <carquet/carquet.h>
#include <stdio.h>

int main(void) {
    carquet_error_t err = CARQUET_ERROR_INIT;

    // Open with mmap for best read performance
    carquet_reader_options_t opts;
    carquet_reader_options_init(&opts);
    opts.use_mmap = true;

    carquet_reader_t* r = carquet_reader_open("output.parquet", &opts, &err);
    if (!r) { printf("Error: %s\n", err.message); return 1; }

    printf("Rows: %lld, Columns: %d\n",
           (long long)carquet_reader_num_rows(r),
           carquet_reader_num_columns(r));

    // Batch reader for efficient iteration
    carquet_batch_reader_config_t cfg;
    carquet_batch_reader_config_init(&cfg);
    cfg.batch_size = 65536;

    carquet_batch_reader_t* br = carquet_batch_reader_create(r, &cfg, &err);
    carquet_row_batch_t* batch = NULL;

    while (carquet_batch_reader_next(br, &batch) == CARQUET_OK && batch) {
        const void* data;
        const uint8_t* nulls;
        int64_t n;
        carquet_row_batch_column(batch, 0, &data, &nulls, &n);
        const int64_t* ids = (const int64_t*)data;
        // process ids[0..n-1] ...
        carquet_row_batch_free(batch);
        batch = NULL;
    }

    carquet_batch_reader_free(br);
    carquet_reader_close(r);
    return 0;
}
```

<br/>

#### More Recipes

Everything beyond flat read/write lives in the manual; each page links to a runnable example:

<div align="center">

| You want to… | See |
|---|---|
| Nullable columns, row groups, buffer output | [`docs/writing.md`](docs/writing.md) |
| Lists, maps, groups, definition/repetition levels | [`docs/nested-data.md`](docs/nested-data.md) |
| Column projection, statistics, metadata inspection | [`docs/reading.md`](docs/reading.md) |
| Predicate pushdown, page-level filtering | [`docs/reading.md`](docs/reading.md) |
| Append row groups to an existing file | [`docs/writing.md`](docs/writing.md#append-to-an-existing-file) |
| Compression, custom codecs, writer tuning | [`docs/writing.md`](docs/writing.md), [`docs/performance.md`](docs/performance.md) |
| mmap, zero-copy, prebuffering, I/O coalescing | [`docs/performance.md`](docs/performance.md) |
| Error codes and recovery hints | [`docs/error-handling.md`](docs/error-handling.md) |

</div>

<br/>

#### API Reference

The full API is in [`include/carquet/carquet.h`](include/carquet/carquet.h). Key types:

<div align="center">

| Type | Purpose |
|------|---------|
| `carquet_reader_t` | File reader (open from path, `FILE*`, or memory buffer) |
| `carquet_writer_t` | File writer |
| `carquet_batch_reader_t` | High-level batch iteration |
| `carquet_schema_t` | Schema definition and introspection |
| `carquet_error_t` | Rich error info (code, message, source location, recovery hint) |

</div>

The [manual](docs/README.md) explains which surface to use when; the source layout and architecture are documented in [CONTRIBUTING.md](CONTRIBUTING.md). A browsable HTML reference can be generated from the headers with Doxygen, see [docs/building.md](docs/building.md#tests-sanitizers-and-api-docs).

<details>
<summary><b>Example application: MetricStore</b> (<code>mocklib/</code>)</summary>

<br/>

[`mocklib/`](mocklib/) is **MetricStore**, a complete, self-contained example application built on top of carquet, useful both as a reference for real-world usage and as an end-to-end integration test of the public API.

It models a time-series telemetry store (ingest events, then introspect and query them) and, in doing so, exercises **117 of carquet's 143 public functions (~82 %)**:

- **Write side**: schema construction with logical types, per-column encoding / compression / bloom tuning, page indexes and statistics
- **Read side**: column projection, predicate pushdown, page-level filtering, bloom membership, the Arrow C Data Interface bridge, nested `LIST` reconstruction, buffer/append I/O and metadata introspection

It links carquet the way any downstream project would (`find_package(carquet)` / `add_subdirectory`), ships a self-checking round-trip test, and its `write_sample` binary emits a file for external inspection. See [`mocklib/README.md`](mocklib/README.md).

</details>

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### Python API

`carquet` on PyPI is not a wrapper around the C calls above: it is a **Pythonic, `pyarrow.parquet`-style API** (`read_table`, `ParquetFile`, `ParquetWriter`, DNF `filters`) built on the same engine. The wheel bundles the C library with every codec compiled in; data crosses into Python through the Arrow C Data Interface, so decoding, decompression and I/O run in C without the GIL. **It has no dependencies**: reads return a `carquet.Table` that converts to Python values, NumPy and pandas on its own, and that polars, DuckDB and PyArrow take without a copy.

```bash
pip install carquet              # no dependencies: no PyArrow, no NumPy needed
pip install "carquet[pandas]"    # with pandas + NumPy, for read_pandas() / to_pandas()
```

```python
import carquet as cq

table = cq.read_table("data.parquet", columns=["id", "price"], filters=[("price", ">", 100)])
df    = cq.read_pandas("data.parquet")                          # pandas.DataFrame, index restored
cq.write_table(table, "out.parquet", compression="zstd")        # also DataFrame, polars, dict, batches

with cq.ParquetFile("data.parquet") as pf:
    for batch in pf.iter_batches(batch_size=50_000, columns=["id"]):
        ...
    pf.metadata.row_group(0).column("price").statistics       # min / max / null_count
```

<div align="center">

| You want to… | Use |
|---|---|
| Read a file, a directory, bytes or a file object | `cq.read_table`, `cq.read_pandas` |
| Stream large files | `ParquetFile.iter_batches`, `cq.iter_batches` |
| Prune with statistics, page indexes, bloom filters | `filters=` (DNF, exact results), `ParquetFile.bloom_filter` |
| Write tables, DataFrames, polars, DuckDB results | `cq.write_table`, `cq.ParquetWriter` (incremental, `append=True`) |
| Hand the data to pandas, NumPy, polars, DuckDB, PyArrow | `t.to_pandas()`, `t.column("x").to_numpy()`, `polars.DataFrame(t)`, `pyarrow.table(t)` |
| Inspect a file without reading its data | `cq.read_metadata`, `cq.read_parquet_schema`, `cq.info`, `cq.validate` |

</div>

Types round-trip exactly with `pyarrow.parquet` (time zones, categoricals, decimals, large types, nested data). The full reference is in [`python/README.md`](python/README.md).

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### CLI Tool

Carquet ships with a command-line tool for inspecting Parquet files and generating C reader code. It is built and installed by default alongside the library.

```
Commands:
  schema     Print file schema
  info       Print detailed file metadata
  head       Print first N rows
  tail       Print last N rows
  cat        Print rows with slicing/column/row filtering
  count      Print total row count
  columns    List column names (one per line)
  stat       Print column statistics
  validate   Verify file integrity
  sample     Print N random rows
  export     Write rows to stdout as CSV
  codegen    Generate C reader code
```

Typical usage:

```bash
carquet schema data.parquet
carquet head -n 20 data.parquet
carquet stat data.parquet
carquet validate data.parquet
```

<br/>

#### Row Filtering

`cat`, `count`, `head`, `tail`, `sample`, and `export` accept `-p / --filter EXPR` to push a row predicate down to the page level: only pages whose column-index min/max can match the predicate are decompressed.

```bash
carquet cat -p "price > 100 AND status = 'active'" data.parquet
carquet count --filter "id >= 1000" data.parquet
carquet export --filter "ts IS NOT NULL" -c id,ts data.parquet
```

The grammar is `column OP value [AND column OP value]...` with `OP` ∈ {`=`, `==`, `!=`, `<>`, `<`, `<=`, `>`, `>=`}, plus `column IS NULL` / `column IS NOT NULL`.

> Filtering requires the file to have a page index (`write_page_index = true`).

<br/>

#### Code Generation

Generate a complete, compilable C reader from any Parquet file's schema:

```bash
carquet codegen -f data.parquet -o reader.c
# Generated: reader.c
# Compile:   clang -o reader reader.c -I.../include -L.../build -lcarquet ...

./reader                    # reads data.parquet (embedded as default)
./reader other.parquet      # override with a different file
```

<details>
<summary><b>codegen options</b></summary>

<br/>

<div align="center">

| Flag | Description |
|------|-------------|
| `-f`, `--file FILE` | Parquet file to inspect the schema from |
| `-o`, `--output FILE` | Output source file (default: stdout) |
| `--mmap` | Use memory-mapped I/O in the generated code |
| `--skeleton` | Generate an empty `process_batch` for custom logic |
| `-c`, `--columns COLS` | Comma-separated column filter |
| `-b`, `--batch-size N` | Batch size (default: 1024) |

</div>

</details>

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### Parquet Feature Support

What the library implements today, by area.

<br/>

#### Format

<div align="center">

| Feature | Status |
|---------|--------|
| Physical types | ✓  All 8 (BOOLEAN through FIXED_LEN_BYTE_ARRAY) |
| Logical types | ✓  STRING, DATE, TIME, TIMESTAMP, DECIMAL, UUID, JSON, INTERVAL, FLOAT16, VARIANT, GEOMETRY, GEOGRAPHY |
| Encodings | ✓  PLAIN, RLE, DICTIONARY, DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY, BYTE_STREAM_SPLIT (read + write) |
| Data Page versions | ✓  V1 (default) and V2 (read + write) |
| Compression | ✓  UNCOMPRESSED, SNAPPY, GZIP, LZ4 (Hadoop-framed, codec 5), LZ4_RAW (codec 7), ZSTD, BROTLI (`CARQUET_ENABLE_BROTLI`, default ON); LZO via `carquet_register_codec()` |
| Nested schemas | ✓  Groups, lists, maps with definition/repetition levels; single-level LIST/MAP auto-shredding on write (`carquet_writer_write_list_column`) and List reconstruction on read; nested `ARROW:schema` emission |
| Encryption | ✗ Not supported; an encrypted-footer file (`PARE`) is reported as `CARQUET_ERROR_NOT_IMPLEMENTED` with an explicit message |

</div>

<details>
<summary><b>Indexing &amp; pruning</b></summary>

<br/>

<div align="center">

| Feature | Status |
|---------|--------|
| Bloom filters | ✓  Read, write, and query (`carquet_bloom_filter_check_*`); consulted automatically for row-group pruning |
| Page indexes | ✓  Column index + offset index (read + write + per-page stats access) |
| Statistics | ✓  Min/max/null count per column chunk; exact `distinct_count` for dictionary columns; Parquet 2.9 SizeStatistics (unencoded byte-array bytes + level histograms) |
| Predicate pushdown | ✓  Automatic row-group pruning via statistics + bloom filters (no callback needed); page-level filtering via column index (`carquet_batch_reader_set_page_filter`) |
| Geospatial statistics | ✓  Per-column bounding box and geometry types for GEOMETRY/GEOGRAPHY (`carquet_reader_geospatial_statistics`) |
| Column projection | ✓  Read only selected columns |
| Row window | ✓  Read an `[offset, limit)` slice of rows, skipping pages entirely (`carquet_batch_reader_set_row_range`) |

</div>

</details>

<details>
<summary><b>I/O &amp; extensibility</b></summary>

<br/>

<div align="center">

| Feature | Status |
|---------|--------|
| Append | ✓  Add row groups to an existing file (`carquet_writer_open_append`) |
| Custom codecs | ✓  Register a custom compress/decompress impl per codec slot (`carquet_register_codec`) |
| Key-value metadata | ✓  Read and write arbitrary footer metadata |
| Per-field metadata | ✓  Arrow `Field.custom_metadata` (variable labels/descriptions) via `ARROW:schema` (read + write) |
| Per-column options | ✓  Per-column encoding, compression, statistics, bloom filter |
| Buffer writer | ✓  Write Parquet to an in-memory buffer |
| CRC32 | ✓  Page-level verification (HW-accelerated on ARM) |
| Memory-mapped I/O | ✓  Zero-copy reads for uncompressed PLAIN data |
| Dictionary-preserving reads | ✓  Return RLE indices + dictionary instead of materialized values (`preserve_dictionaries`, `carquet_row_batch_column_dictionary`) |
| I/O coalescing | ✓  Pre-buffer multi-column reads in a single I/O |
| Speculative footer | ✓  Single-I/O file open for most files |
| OpenMP parallel reads | ✓  When available |
| Parallel writes | ✓  Page-level parallel encode/compress across columns (OpenMP) + background row-group I/O (`async_io`) |

</div>

</details>

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### Interoperability

Carquet files are fully compatible with PyArrow, DuckDB, Spark, and any Parquet reader.

```python
import pyarrow.parquet as pq
table = pq.read_table("carquet_output.parquet")  # just works
```

```sql
-- DuckDB
SELECT * FROM read_parquet('carquet_output.parquet');
```

<details>
<summary><b>Interop test suite</b></summary>

<br/>

Bidirectional round-trips (C writes / Python reads, and back):

```bash
cmake -B build -DCARQUET_BUILD_INTEROP=ON && cmake --build build
python3 interop/run_interop.py
```

Large multi-row-group Snappy files (many row groups, wide `BYTE_ARRAY` columns, page offsets past 2 GiB) have their own generator, which builds the file with PyArrow and checks that carquet decodes every page:

```bash
CARQUET_BIN=build/carquet python3 interop/snappy_multi_rowgroup.py --rows 150000 --row-groups 92
```

</details>

<br/>
<br/>

<img src="res/img/divider.svg" width="100%" alt="" />

### Contributing, Citing, License

- **Contributing**: [CONTRIBUTING.md](CONTRIBUTING.md) covers setup, code style and the per-pull-request gate (tests, sanitizers, fuzzing, interop, benchmarks). Release notes are in [CHANGELOG.md](CHANGELOG.md).
- **Citing**: a [`CITATION.cff`](CITATION.cff) is included; GitHub's "Cite this repository" button formats it as BibTeX or APA.
- **License**: MIT, see [LICENSE](LICENSE).
