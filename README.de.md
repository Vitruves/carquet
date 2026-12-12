<h1 align="center">
  <img src="res/img/carquet_banner.png" alt="Carquet" width="840" />
</h1>

<p align="center">
  Eine schnelle, reine C-Bibliothek zum Lesen und Schreiben von Apache-Parquet-Dateien.
</p>

<p align="center">
  <a href="https://vitruves.github.io/carquet/"><img src="https://img.shields.io/badge/Website-vitruves.github.io%2Fcarquet-2a78d6?style=for-the-badge" alt="Webseite" /></a>
</p>

<p align="center">
  <a href="https://github.com/Vitruves/carquet/actions/workflows/cpp.yml"><img src="https://github.com/Vitruves/carquet/actions/workflows/cpp.yml/badge.svg" alt="Build" /></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-blue" alt="Plattform" />
  <img src="https://img.shields.io/badge/C-C11-blue" alt="C-Standard" />
  <a href="https://github.com/Vitruves/carquet/releases"><img src="https://img.shields.io/github/v/release/Vitruves/carquet?color=blue" alt="Release" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="Lizenz" /></a>
  <a href="https://github.com/Vitruves/carquet/graphs/traffic"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Vitruves/carquet/traffic/clones.json" alt="Clones" /></a>
  <br/>
  <a href="https://pypi.org/project/carquet/"><img src="https://img.shields.io/pypi/v/carquet?color=blue&label=pypi" alt="PyPI" /></a>
  <a href="https://pypi.org/project/carquet/"><img src="https://img.shields.io/pypi/pyversions/carquet" alt="Python-Versionen" /></a>
  <a href="https://pepy.tech/projects/carquet"><img src="https://img.shields.io/pepy/dt/carquet?color=blue&label=pypi%20downloads" alt="PyPI-Downloads" /></a>
  <img src="https://img.shields.io/badge/SIMD-SSE4.2%20%C2%B7%20AVX2%20%C2%B7%20AVX--512%20%C2%B7%20NEON%20%C2%B7%20SVE-eb6834" alt="SIMD" />
</p>

<p align="center">
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#build-konfigurationen">Build-Konfigurationen</a> &nbsp;·&nbsp;
  <a href="#c-api">C-API</a> &nbsp;·&nbsp;
  <a href="#python-api">Python-API</a> &nbsp;·&nbsp;
  <a href="#cli-tool">CLI</a> &nbsp;·&nbsp;
  <a href="#unterstützte-parquet-funktionen">Funktionsumfang</a> &nbsp;·&nbsp;
  <a href="docs/README.md">Handbuch</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;·&nbsp;
  <a href="README.ko.md">한국어</a> &nbsp;·&nbsp;
  <b>Deutsch</b> &nbsp;·&nbsp;
  <a href="README.fr.md">Français</a> &nbsp;·&nbsp;
  <a href="README.pt-BR.md">Português (Brasil)</a>
</p>

<br/>

---

<!-- ────────────────────────────  HIGHLIGHTS  ──────────────────────────── -->

## Highlights

<div align="center">

| | |
|---|---|
| ⚡ **Schnell** | Schreibt **1.8–11.2x schneller** als Arrow C++ und liest komprimierte Daten aus ein und derselben Datei **1.7–2.6x schneller** (Apple M3, 10 Mio. Zeilen); mit Codec ist das Lesen außerdem **3.8–5.5x schneller** als mit polars und **3.7–5.3x schneller** als mit DuckDB. Unkomprimiertes Lesen wird in **0.27 ms** direkt aus dem mmap bedient. SIMD für SSE4.2 / AVX2 / AVX-512 / NEON / SVE mit Laufzeit-Dispatch. |
| 🪶 **Klein** | Reines C11, eine **~500 KB** große Bibliothek (Arrow C++: 50 MB+). Vier Kompressionsabhängigkeiten (zstd, zlib, lz4, brotli), die bei Bedarf automatisch nachgeladen werden. Baut in unter einer Minute mit einem einzigen `make` oder `xmake`. |
| 📦 **Vollständig** | Alle physischen Typen und Encodings, Snappy / GZIP / LZ4 / ZSTD / Brotli, V1- + V2-Pages, verschachtelte Schemata in beliebiger Tiefe, Bloom-Filter, Page-Indexe, statistikbasiertes Pruning, Append. [Vollständige Matrix ↓](#unterstützte-parquet-funktionen) |
| 🔗 **Interoperabel** | Dateien werden out of the box von PyArrow, DuckDB und Spark gelesen. Abhängigkeitsfreie [Arrow C Data Interface](docs/reading.md#export-to-arrow-c-data-interface)-Brücke (struct / list / map in beliebiger Tiefe) und eine vollständige [Python-API](#python-api) ohne Abhängigkeiten. |
| 🛠 **Werkzeuge** | `carquet`-CLI zum Inspizieren, Filtern, Exportieren und Validieren von Dateien, dazu `codegen`, das einen kompilierfertigen C-Reader erzeugt. Ein fertiger [Agent Skill](#ai-coding-agents) für Claude Code und Codex. |

</div>

<br/>

---

<!-- ────────────────────────────  BENCHMARKS  ──────────────────────────── -->

## Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="res/img/bench_10m_m3_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="res/img/bench_10m_m3_light.png">
    <img src="res/img/bench_10m_m3_light.png" alt="Schreib- und Lesezeit für 10 Millionen Zeilen auf Apple M3: carquet vs. Arrow C++, PyArrow, fastparquet, polars und DuckDB, pro Codec" width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="res/img/bench_10m_linux_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="res/img/bench_10m_linux_light.png">
    <img src="res/img/bench_10m_linux_light.png" alt="Schreib- und Lesezeit für 10 Millionen Zeilen unter Linux (AMD EPYC 8124P): carquet vs. Arrow C++, PyArrow, fastparquet, polars und DuckDB, pro Codec" width="900">
  </picture>
</p>

<p align="center"><b><a href="https://vitruves.github.io/carquet/">Den interaktiven Benchmark auf der Webseite erkunden →</a></b><br/><sub>zwischen Lesen und Schreiben sowie zwischen 100K, 1M und 10M Zeilen umschalten</sub></p>

Beschleunigung von carquet gegenüber Arrow C++ bei 10 Mio. Zeilen (höher = carquet schneller):

<div align="center">

| | ARM · Apple M3 | | x86 · Windows (Haswell, MSVC) | | x86 · Linux (EPYC 8124P) | |
|---|---:|---:|---:|---:|---:|---:|
| **Codec** | **Schreiben** | **Lesen** | **Schreiben** | **Lesen** | **Schreiben** | **Lesen** |
| snappy | **7.52x** | **3.16x** | **3.39x** | **1.17x** | **8.70x** | **3.68x** |
| zstd | **11.2x** | **3.91x** | **3.83x** | **1.13x** | **13.7x** | **2.80x** |
| lz4 | **8.36x** | **2.40x** | **2.96x** | **1.05x** | **8.91x** | **1.91x** |
| none | **1.80x** | **53.9x**\* | **2.10x** | **62.0x**\* | **5.16x** | **20.3x**\* |

</div>

<sub>\* mmap-Zero-Copy-Pfad. Apple M3: carquet 0.9.1 vs. Arrow C++ 26.0.1 (2026-12-12). Linux: carquet 0.9.1 vs. Arrow C++ 26.0.1 (2026-12-10, Dateien auf tmpfs). Windows: carquet 0.7.3 vs. Arrow C++ 24.0.0 (2026-11-02), seither nicht neu gemessen. Mit Codec kodiert carquet die beiden Integer-Spalten von sich aus per Dictionary, was Arrow C++ hier ausdrücklich nicht tun soll (siehe Methodik).</sub>

Komprimiertes Lesen dekodiert jeden einzelnen Wert, und unter Linux und macOS linken beide Bibliotheken dieselben lz4 / zstd des Systems, die Codec-Geschwindigkeit ist also identisch. Der fairste Vergleich ist der **Cross-Read derselben Datei** (beide Bibliotheken lesen exakt dieselbe Datei): carquet ist auf M3 **1.7–2.6x schneller** als Arrow C++ (2.3–4.7x schneller als polars), unter Linux 1.6–3.2x (1.1–4.5x schneller als polars) und auf der Windows-VM 1.04–1.30x, deren kalte Lesezugriffe durch die virtuelle Festplatte begrenzt sind.

<details>
<summary><b>Benchmark-Methodik</b></summary>

<br/>

Alle Benchmarks verwenden identische Daten (deterministischer LCG-PRNG), dieselben Row Groups, dasselbe zstd-Level und dieselbe Page-Größe sowie den getrimmten Median aus 11–51 Iterationen, wobei der Page-Cache des Betriebssystems zwischen Schreib- und Lesephase geleert wird und zwischen den Konfigurationen eine Abkühlpause liegt. Schema: 3 Spalten (INT64, DOUBLE, INT32). Verglichen wird mit dem Low-Level-Parquet-Reader von Arrow C++ (unter Umgehung der Arrow-Table-Materialisierung), mit PyArrow, mit fastparquet, mit dem nativen (Rust-)Reader und -Writer von polars sowie mit den nativen (C++-)Pendants von DuckDB.

Encodings: carquet schreibt mit seinen Standardeinstellungen, also PLAIN ohne Codec und, mit Codec, BYTE_STREAM_SPLIT für die DOUBLE-Spalte sowie ein Dictionary auf einer Integer-Spalte, wenn eine Stichprobe des Chunks zeigt, dass es sich lohnt (hier bei beiden Integer-Spalten); Page-Prüfsummen sind eingeschaltet. Arrow C++, PyArrow und fastparquet laufen ohne Dictionary (BYTE_STREAM_SPLIT für die Doubles, wo sie es schreiben können), wie in früheren Versionen dieses Benchmarks, daher sind ihre komprimierten Dateien größer als die von carquet; polars und DuckDB wählen ihre Encodings selbst und kodieren die beiden Integer-Spalten mit oder ohne Codec per Dictionary, weshalb ihre unkomprimierten Dateien 45% kleiner sind als die PLAIN-Dateien von carquet. Die Dateigrößen stehen in den Tabellen.

Der Page-Cache wird pro Datei geleert: unter Linux mit `posix_fadvise(DONTNEED)`; unter macOS und Windows wird die Datei ohne Caching kopiert (`F_NOCACHE`, `FILE_FLAG_NO_BUFFERING`) und durch die Kopie ersetzt (`benchmark/bench_purge_win32.h`). Unter Windows linkt carquet die selbst gebauten zstd / lz4 und Arrow C++ die von conda-forge, sodass sich die Codec-Geschwindigkeit zwischen beiden leicht unterscheiden kann.

Der Benchmark **Cross-Read derselben Datei** ist der fairste Vergleich: Beide Bibliotheken lesen exakt dieselbe Parquet-Datei (von einer geschrieben, von beiden gelesen). Das eliminiert Unterschiede bei Page-Größen, Encoding-Entscheidungen und Row-Group-Layout.

Mit \* markiertes **unkomprimiertes Lesen** nutzt Carquets **mmap-Zero-Copy-Pfad**: Für PLAIN-kodierte, unkomprimierte, required Spalten fester Größe liefert der Batch-Reader Zeiger direkt in die speicherabgebildete Datei, ohne memcpy. Arrow materialisiert immer in eigene Puffer. **Die Werte für komprimiertes Lesen sind das repräsentativste Maß für den End-to-End-Lesedurchsatz.**

</details>

<details>
<summary><b>Vollständige x86-Ergebnisse</b> (AMD EPYC 8124P, Linux)</summary>

<br/>

*Carquet 0.9.1, AMD EPYC 8124P (16 Kerne / 32 Threads @ 3.0GHz, Zen 4c, AVX-512), 128GB RAM, Ubuntu 26.04, GCC 15.2, Arrow C++ 26.0.1, PyArrow 26.0.1, fastparquet 2026.11.0, polars 2.2.0, DuckDB 2.0.1, ZSTD-Level 1, Dateien auf tmpfs, gemessen am 2026-12-10.*

#### 10 Mio. Zeilen vs. Arrow C++

<div align="center">

| Codec | Carquet Schreiben | Arrow C++ Schreiben | Verh. Schreiben | Carquet Lesen | Arrow C++ Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 244ms | **5.16x** | **1.57ms** | 31.8ms | **20.3x**\* | 190.7MB |
| snappy | **45.3ms** | 394ms | **8.70x** | **14.2ms** | 52.3ms | **3.68x** | 94.9MB |
| zstd | **45.2ms** | 619ms | **13.7x** | **15.1ms** | 42.4ms | **2.80x** | 91.2MB |
| lz4 | **43.3ms** | 386ms | **8.91x** | **16.8ms** | 32.0ms | **1.91x** | 95.0MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. Arrow C++

<div align="center">

| Codec | Carquet Schreiben | Arrow C++ Schreiben | Verh. Schreiben | Carquet Lesen | Arrow C++ Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 24.1ms | **2.60x** | **0.22ms** | 3.25ms | **14.8x**\* | 19.1MB |
| snappy | **9.07ms** | 39.8ms | **4.39x** | **2.70ms** | 5.30ms | **1.96x** | 10.6MB |
| zstd | **10.2ms** | 61.8ms | **6.06x** | **2.93ms** | 4.36ms | **1.49x** | 9.74MB |
| lz4 | **8.88ms** | 39.0ms | **4.39x** | **2.79ms** | 4.13ms | **1.48x** | 10.6MB |

</div>

<br/>

#### 100K Zeilen vs. Arrow C++

<div align="center">

| Codec | Carquet Schreiben | Arrow C++ Schreiben | Verh. Schreiben | Carquet Lesen | Arrow C++ Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.34ms | **2.21x** | **0.04ms** | 1.54ms | **38.5x**\* | 1.91MB |
| snappy | **2.21ms** | 3.93ms | **1.78x** | **0.53ms** | 4.21ms | **7.94x** | 1.06MB |
| zstd | **2.62ms** | 6.13ms | **2.34x** | **0.53ms** | 2.86ms | **5.40x** | 0.97MB |
| lz4 | **2.27ms** | 3.83ms | **1.69x** | **0.90ms** | 1.94ms | **2.16x** | 1.06MB |

</div>

<br/>

#### 10 Mio. Zeilen vs. PyArrow

<div align="center">

| Codec | Carquet Schreiben | PyArrow Schreiben | Verh. Schreiben | Carquet Lesen | PyArrow Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 276ms | **5.84x** | **1.57ms** | 39.7ms | **25.3x**\* | 190.7MB |
| snappy | **45.3ms** | 426ms | **9.42x** | **14.2ms** | 135ms | **9.50x** | 94.9MB |
| zstd | **45.2ms** | 649ms | **14.4x** | **15.1ms** | 129ms | **8.56x** | 91.2MB |
| lz4 | **43.3ms** | 415ms | **9.59x** | **16.8ms** | 54.8ms | **3.26x** | 95.0MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. PyArrow

<div align="center">

| Codec | Carquet Schreiben | PyArrow Schreiben | Verh. Schreiben | Carquet Lesen | PyArrow Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 28.2ms | **3.04x** | **0.22ms** | 4.28ms | **19.5x**\* | 19.1MB |
| snappy | **9.07ms** | 43.1ms | **4.75x** | **2.70ms** | 8.52ms | **3.16x** | 10.6MB |
| zstd | **10.2ms** | 65.4ms | **6.41x** | **2.93ms** | 7.24ms | **2.47x** | 9.74MB |
| lz4 | **8.88ms** | 41.9ms | **4.71x** | **2.79ms** | 5.03ms | **1.80x** | 10.6MB |

</div>

<br/>

#### 100K Zeilen vs. PyArrow

<div align="center">

| Codec | Carquet Schreiben | PyArrow Schreiben | Verh. Schreiben | Carquet Lesen | PyArrow Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.73ms | **2.58x** | **0.04ms** | 1.17ms | **29.2x**\* | 1.91MB |
| snappy | **2.21ms** | 4.24ms | **1.92x** | **0.53ms** | 2.35ms | **4.43x** | 1.06MB |
| zstd | **2.62ms** | 6.55ms | **2.50x** | **0.53ms** | 2.89ms | **5.45x** | 0.97MB |
| lz4 | **2.27ms** | 4.16ms | **1.83x** | **0.90ms** | 1.26ms | **1.40x** | 1.06MB |

</div>

<br/>

#### 10 Mio. Zeilen vs. fastparquet

<div align="center">

| Codec | Carquet Schreiben | fastparquet Schreiben | Verh. Schreiben | Carquet Lesen | fastparquet Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 197ms | **4.16x** | **1.57ms** | 85.6ms | **54.5x**\* | 190.7MB |
| snappy | **45.3ms** | 393ms | **8.68x** | **14.2ms** | 167ms | **11.8x** | 94.9MB |
| zstd | **45.2ms** | 652ms | **14.4x** | **15.1ms** | 281ms | **18.6x** | 91.2MB |
| lz4 | **43.3ms** | 371ms | **8.58x** | **16.8ms** | 107ms | **6.37x** | 95.0MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. fastparquet

<div align="center">

| Codec | Carquet Schreiben | fastparquet Schreiben | Verh. Schreiben | Carquet Lesen | fastparquet Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 23.1ms | **2.49x** | **0.22ms** | 7.61ms | **34.6x**\* | 19.1MB |
| snappy | **9.07ms** | 42.6ms | **4.70x** | **2.70ms** | 17.1ms | **6.35x** | 10.6MB |
| zstd | **10.2ms** | 67.1ms | **6.58x** | **2.93ms** | 27.5ms | **9.39x** | 9.74MB |
| lz4 | **8.88ms** | 40.3ms | **4.54x** | **2.79ms** | 9.96ms | **3.57x** | 10.6MB |

</div>

<br/>

#### 100K Zeilen vs. fastparquet

<div align="center">

| Codec | Carquet Schreiben | fastparquet Schreiben | Verh. Schreiben | Carquet Lesen | fastparquet Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.46ms | **2.32x** | **0.04ms** | 1.22ms | **30.5x**\* | 1.91MB |
| snappy | **2.21ms** | 4.51ms | **2.04x** | **0.53ms** | 2.26ms | **4.26x** | 1.06MB |
| zstd | **2.62ms** | 7.03ms | **2.68x** | **0.53ms** | 3.17ms | **5.98x** | 0.97MB |
| lz4 | **2.27ms** | 4.57ms | **2.01x** | **0.90ms** | 1.59ms | **1.77x** | 1.06MB |

</div>

<br/>

#### 10 Mio. Zeilen vs. polars

<div align="center">

| Codec | Carquet Schreiben | polars Schreiben | Verh. Schreiben | Carquet Lesen | polars Lesen | Verh. Lesen | Carquet Größe | polars Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **47.2ms** | 79.0ms | **1.67x** | **1.57ms** | 48.0ms | **30.6x**\* | 190.7MB | 105.1MB |
| snappy | **45.3ms** | 77.6ms | **1.71x** | **14.2ms** | 45.2ms | **3.18x** | 94.9MB | 103.8MB |
| zstd | **45.2ms** | 83.6ms | **1.85x** | **15.1ms** | 63.2ms | **4.18x** | 91.2MB | 98.1MB |
| lz4 | **43.3ms** | 82.5ms | **1.91x** | **16.8ms** | 45.1ms | **2.69x** | 95.0MB | 104.2MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. polars

<div align="center">

| Codec | Carquet Schreiben | polars Schreiben | Verh. Schreiben | Carquet Lesen | polars Lesen | Verh. Lesen | Carquet Größe | polars Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **9.27ms** | 10.1ms | **1.09x** | **0.22ms** | 6.17ms | **28.0x**\* | 19.1MB | 12.6MB |
| snappy | **9.07ms** | 10.2ms | **1.12x** | **2.70ms** | 6.62ms | **2.45x** | 10.6MB | 11.5MB |
| zstd | **10.2ms** | 10.8ms | **1.06x** | **2.93ms** | 8.44ms | **2.88x** | 9.74MB | 10.1MB |
| lz4 | **8.88ms** | 10.5ms | **1.18x** | **2.79ms** | 6.92ms | **2.48x** | 10.6MB | 11.5MB |

</div>

<br/>

#### 100K Zeilen vs. polars

<div align="center">

| Codec | Carquet Schreiben | polars Schreiben | Verh. Schreiben | Carquet Lesen | polars Lesen | Verh. Lesen | Carquet Größe | polars Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.06ms** | 3.35ms | **3.16x** | **0.04ms** | 2.19ms | **54.8x**\* | 1.91MB | 1.26MB |
| snappy | **2.21ms** | 3.69ms | **1.67x** | **0.53ms** | 2.97ms | **5.60x** | 1.06MB | 1.15MB |
| zstd | **2.62ms** | 4.68ms | **1.79x** | **0.53ms** | 4.55ms | **8.58x** | 0.97MB | 1.01MB |
| lz4 | **2.27ms** | 3.72ms | **1.64x** | **0.90ms** | 3.00ms | **3.33x** | 1.06MB | 1.15MB |

</div>

<br/>

#### 10 Mio. Zeilen vs. DuckDB

<div align="center">

| Codec | Carquet Schreiben | DuckDB Schreiben | Verh. Schreiben | Carquet Lesen | DuckDB Lesen | Verh. Lesen | Carquet Größe | DuckDB Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **47.2ms** | 340ms | **7.21x** | **1.57ms** | 38.3ms | **24.4x**\* | 190.7MB | 105.7MB |
| snappy | **45.3ms** | 302ms | **6.67x** | **14.2ms** | 44.2ms | **3.11x** | 94.9MB | 104.5MB |
| zstd | **45.2ms** | 320ms | **7.09x** | **15.1ms** | 51.2ms | **3.39x** | 91.2MB | 99.1MB |
| lz4 | **43.3ms** | 321ms | **7.41x** | **16.8ms** | 40.1ms | **2.39x** | 95.0MB | 104.9MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. DuckDB

<div align="center">

| Codec | Carquet Schreiben | DuckDB Schreiben | Verh. Schreiben | Carquet Lesen | DuckDB Lesen | Verh. Lesen | Carquet Größe | DuckDB Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **9.27ms** | 39.0ms | **4.21x** | **0.22ms** | 7.33ms | **33.3x**\* | 19.1MB | 16.1MB |
| snappy | **9.07ms** | 37.2ms | **4.10x** | **2.70ms** | 7.31ms | **2.71x** | 10.6MB | 12.4MB |
| zstd | **10.2ms** | 41.9ms | **4.11x** | **2.93ms** | 10.9ms | **3.73x** | 9.74MB | 9.92MB |
| lz4 | **8.88ms** | 40.5ms | **4.56x** | **2.79ms** | 8.07ms | **2.89x** | 10.6MB | 12.3MB |

</div>

<br/>

#### 100K Zeilen vs. DuckDB

<div align="center">

| Codec | Carquet Schreiben | DuckDB Schreiben | Verh. Schreiben | Carquet Lesen | DuckDB Lesen | Verh. Lesen | Carquet Größe | DuckDB Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.06ms** | 3.91ms | **3.69x** | **0.04ms** | 4.62ms | **115.5x**\* | 1.91MB | 1.61MB |
| snappy | **2.21ms** | 5.39ms | **2.44x** | **0.53ms** | 7.46ms | **14.1x** | 1.06MB | 1.23MB |
| zstd | **2.62ms** | 6.78ms | **2.59x** | **0.53ms** | 8.72ms | **16.5x** | 0.97MB | 0.99MB |
| lz4 | **2.27ms** | 5.43ms | **2.39x** | **0.90ms** | 6.44ms | **7.16x** | 1.06MB | 1.23MB |

</div>

<br/>

#### Cross-Read derselben Datei (10 Mio. Zeilen)

Beide Bibliotheken lesen **dieselbe** Parquet-Datei, der fairste direkte Vergleich.

<div align="center">

| Codec | Writer | Carquet Lesen | Arrow C++ Lesen | Verhältnis |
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

#### Cross-Read derselben Datei vs. polars (10 Mio. Zeilen)

Jede Bibliothek liest die Datei, die der carquet-Benchmark schreibt, und die Datei, die polars mit seinen eigenen Einstellungen schreibt.

<div align="center">

| Codec | Writer | Carquet Lesen | polars Lesen | Verhältnis | Datei |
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

\* Zero-Copy-mmap-Pfad. fastparquet liest über pandas und kann weder BYTE_STREAM_SPLIT noch Page-Prüfsummen schreiben, daher sind seine Zeilen weniger direkt vergleichbar.

polars verwendet seinen eigenen Rust-Parquet-Reader und -Writer (`use_pyarrow=False`, sein Standard) und DuckDB seine eigenen in C++ (`COPY ... TO` aus einer In-Memory-Tabelle, `read_parquet` als Arrow-Tabelle abgeholt), mit denselben Daten, derselben Row-Group-Größe, demselben zstd-Level und LZ4_RAW für `lz4`. polars kann weder BYTE_STREAM_SPLIT noch Page-Prüfsummen schreiben; beide wählen ihre Encodings selbst und kodieren `id` und `category` per Dictionary, mit oder ohne Codec. Ohne Codec bleibt carquet bei PLAIN, damit eine solche Datei direkt aus dem mmap gelesen wird: Es schreibt dann 190.7 MB, wo polars und DuckDB 105 MB schreiben, und die Dauer eines unkomprimierten Schreibvorgangs folgt den Bytes, die durch das Dateisystem gehen. Lesezugriffe vergleicht die Tabelle zum Cross-Read derselben Datei fair.

</details>

<details>
<summary><b>Vollständige ARM-Ergebnisse</b> (Apple M3, macOS)</summary>

<br/>

*Carquet 0.9.1, MacBook Air M3, 16GB RAM, macOS 26.5, Arrow C++ 26.0.1, PyArrow 26.0.1, fastparquet 2026.9.0, polars 2.1.0, DuckDB 2.0.0, ZSTD-Level 1, gemessen am 2026-12-12. Rohbericht: [`site/bench.json`](site/bench.json).*

#### 10 Mio. Zeilen vs. Arrow C++

<div align="center">

| Codec | Carquet Schreiben | Arrow C++ Schreiben | Verh. Schreiben | Carquet Lesen | Arrow C++ Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **60.0ms** | 108ms | **1.80x** | **0.27ms** | 14.5ms | **53.9x**\* | 190.7MB |
| snappy | **29.2ms** | 220ms | **7.52x** | **6.94ms** | 21.9ms | **3.16x** | 94.9MB |
| zstd | **29.7ms** | 332ms | **11.2x** | **7.04ms** | 27.5ms | **3.91x** | 91.2MB |
| lz4 | **29.0ms** | 242ms | **8.36x** | **7.13ms** | 17.1ms | **2.40x** | 95.0MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. Arrow C++

<div align="center">

| Codec | Carquet Schreiben | Arrow C++ Schreiben | Verh. Schreiben | Carquet Lesen | Arrow C++ Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.57ms** | 11.6ms | **2.09x** | **0.05ms** | 1.55ms | **31.0x**\* | 19.1MB |
| snappy | **4.06ms** | 23.0ms | **5.67x** | **1.14ms** | 2.43ms | **2.13x** | 10.6MB |
| zstd | **4.56ms** | 33.3ms | **7.30x** | **1.13ms** | 3.02ms | **2.67x** | 9.74MB |
| lz4 | **4.34ms** | 24.1ms | **5.56x** | **0.87ms** | 1.82ms | **2.09x** | 10.6MB |

</div>

<br/>

#### 100K Zeilen vs. Arrow C++

<div align="center">

| Codec | Carquet Schreiben | Arrow C++ Schreiben | Verh. Schreiben | Carquet Lesen | Arrow C++ Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.01ms** | 1.58ms | **1.56x** | **0.01ms** | 0.22ms | **22.0x**\* | 1.91MB |
| snappy | **1.00ms** | 2.47ms | **2.47x** | **0.22ms** | 0.84ms | **3.82x** | 1.06MB |
| zstd | **1.14ms** | 3.39ms | **2.97x** | **0.22ms** | 1.23ms | **5.59x** | 0.97MB |
| lz4 | **0.94ms** | 2.51ms | **2.67x** | **0.16ms** | 0.58ms | **3.62x** | 1.06MB |

</div>

<br/>

#### 10 Mio. Zeilen vs. PyArrow

<div align="center">

| Codec | Carquet Schreiben | PyArrow Schreiben | Verh. Schreiben | Carquet Lesen | PyArrow Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **60.0ms** | 156ms | **2.60x** | **0.27ms** | 25.2ms | **93.3x**\* | 190.7MB |
| snappy | **29.2ms** | 259ms | **8.85x** | **6.94ms** | 38.2ms | **5.51x** | 94.9MB |
| zstd | **29.7ms** | 383ms | **12.9x** | **7.04ms** | 40.8ms | **5.79x** | 91.2MB |
| lz4 | **29.0ms** | 283ms | **9.76x** | **7.13ms** | 28.1ms | **3.95x** | 95.0MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. PyArrow

<div align="center">

| Codec | Carquet Schreiben | PyArrow Schreiben | Verh. Schreiben | Carquet Lesen | PyArrow Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.57ms** | 16.8ms | **3.02x** | **0.05ms** | 2.68ms | **53.6x**\* | 19.1MB |
| snappy | **4.06ms** | 26.8ms | **6.61x** | **1.14ms** | 3.68ms | **3.23x** | 10.6MB |
| zstd | **4.56ms** | 38.4ms | **8.43x** | **1.13ms** | 3.78ms | **3.35x** | 9.74MB |
| lz4 | **4.34ms** | 27.8ms | **6.40x** | **0.87ms** | 2.90ms | **3.33x** | 10.6MB |

</div>

<br/>

#### 100K Zeilen vs. PyArrow

<div align="center">

| Codec | Carquet Schreiben | PyArrow Schreiben | Verh. Schreiben | Carquet Lesen | PyArrow Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.01ms** | 1.95ms | **1.93x** | **0.01ms** | 0.25ms | **25.0x**\* | 1.91MB |
| snappy | **1.00ms** | 2.80ms | **2.80x** | **0.22ms** | 0.63ms | **2.86x** | 1.06MB |
| zstd | **1.14ms** | 3.80ms | **3.33x** | **0.22ms** | 0.69ms | **3.14x** | 0.97MB |
| lz4 | **0.94ms** | 2.89ms | **3.07x** | **0.16ms** | 0.42ms | **2.62x** | 1.06MB |

</div>

<br/>

#### 10 Mio. Zeilen vs. fastparquet

<div align="center">

| Codec | Carquet Schreiben | fastparquet Schreiben | Verh. Schreiben | Carquet Lesen | fastparquet Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | 60.0ms | **56.2ms** | 0.94x | **0.27ms** | 49.0ms | **181.4x**\* | 190.7MB |
| snappy | **29.2ms** | 194ms | **6.65x** | **6.94ms** | 101ms | **14.5x** | 94.9MB |
| zstd | **29.7ms** | 322ms | **10.8x** | **7.04ms** | 183ms | **25.9x** | 91.2MB |
| lz4 | **29.0ms** | 233ms | **8.04x** | **7.13ms** | 53.6ms | **7.52x** | 95.0MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. fastparquet

<div align="center">

| Codec | Carquet Schreiben | fastparquet Schreiben | Verh. Schreiben | Carquet Lesen | fastparquet Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.57ms** | 7.38ms | **1.32x** | **0.05ms** | 2.90ms | **58.0x**\* | 19.1MB |
| snappy | **4.06ms** | 21.3ms | **5.24x** | **1.14ms** | 9.94ms | **8.72x** | 10.6MB |
| zstd | **4.56ms** | 32.4ms | **7.10x** | **1.13ms** | 17.7ms | **15.7x** | 9.74MB |
| lz4 | **4.34ms** | 20.9ms | **4.80x** | **0.87ms** | 5.01ms | **5.76x** | 10.6MB |

</div>

<br/>

#### 100K Zeilen vs. fastparquet

<div align="center">

| Codec | Carquet Schreiben | fastparquet Schreiben | Verh. Schreiben | Carquet Lesen | fastparquet Lesen | Verh. Lesen | Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | 1.01ms | **1.00ms** | 0.99x | **0.01ms** | 0.49ms | **49.0x**\* | 1.91MB |
| snappy | **1.00ms** | 2.26ms | **2.26x** | **0.22ms** | 1.11ms | **5.05x** | 1.06MB |
| zstd | **1.14ms** | 3.21ms | **2.82x** | **0.22ms** | 1.98ms | **9.00x** | 0.97MB |
| lz4 | **0.94ms** | 2.15ms | **2.29x** | **0.16ms** | 0.67ms | **4.19x** | 1.06MB |

</div>

<br/>

#### 10 Mio. Zeilen vs. polars

<div align="center">

| Codec | Carquet Schreiben | polars Schreiben | Verh. Schreiben | Carquet Lesen | polars Lesen | Verh. Lesen | Carquet Größe | polars Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 60.0ms | **37.5ms** | 0.63x | **0.27ms** | 27.6ms | **102.2x**\* | 190.7MB | 105.1MB |
| snappy | **29.2ms** | 37.8ms | **1.29x** | **6.94ms** | 27.4ms | **3.96x** | 94.9MB | 103.8MB |
| zstd | **29.7ms** | 45.9ms | **1.54x** | **7.04ms** | 38.6ms | **5.48x** | 91.2MB | 98.1MB |
| lz4 | **29.0ms** | 38.9ms | **1.34x** | **7.13ms** | 27.4ms | **3.84x** | 95.0MB | 104.2MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. polars

<div align="center">

| Codec | Carquet Schreiben | polars Schreiben | Verh. Schreiben | Carquet Lesen | polars Lesen | Verh. Lesen | Carquet Größe | polars Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 5.57ms | **4.16ms** | 0.75x | **0.05ms** | 2.67ms | **53.4x**\* | 19.1MB | 12.6MB |
| snappy | **4.06ms** | 4.44ms | **1.09x** | **1.14ms** | 2.87ms | **2.52x** | 10.6MB | 11.5MB |
| zstd | **4.56ms** | 5.32ms | **1.17x** | **1.13ms** | 3.82ms | **3.38x** | 9.74MB | 10.1MB |
| lz4 | **4.34ms** | 4.41ms | **1.02x** | **0.87ms** | 2.77ms | **3.18x** | 10.6MB | 11.5MB |

</div>

<br/>

#### 100K Zeilen vs. polars

<div align="center">

| Codec | Carquet Schreiben | polars Schreiben | Verh. Schreiben | Carquet Lesen | polars Lesen | Verh. Lesen | Carquet Größe | polars Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 1.01ms | **0.68ms** | 0.67x | **0.01ms** | 0.32ms | **32.0x**\* | 1.91MB | 1.26MB |
| snappy | 1.00ms | **0.90ms** | 0.90x | **0.22ms** | 0.43ms | **1.95x** | 1.06MB | 1.15MB |
| zstd | 1.14ms | **1.04ms** | 0.91x | **0.22ms** | 1.01ms | **4.59x** | 0.97MB | 1.01MB |
| lz4 | 0.94ms | **0.93ms** | 0.99x | **0.16ms** | 0.42ms | **2.62x** | 1.06MB | 1.15MB |

</div>

<br/>

#### 10 Mio. Zeilen vs. DuckDB

<div align="center">

| Codec | Carquet Schreiben | DuckDB Schreiben | Verh. Schreiben | Carquet Lesen | DuckDB Lesen | Verh. Lesen | Carquet Größe | DuckDB Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **60.0ms** | 116ms | **1.93x** | **0.27ms** | 24.5ms | **90.9x**\* | 190.7MB | 105.7MB |
| snappy | **29.2ms** | 119ms | **4.07x** | **6.94ms** | 31.5ms | **4.53x** | 94.9MB | 104.5MB |
| zstd | **29.7ms** | 133ms | **4.47x** | **7.04ms** | 37.5ms | **5.33x** | 91.2MB | 99.1MB |
| lz4 | **29.0ms** | 119ms | **4.09x** | **7.13ms** | 26.7ms | **3.74x** | 95.0MB | 104.9MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. DuckDB

<div align="center">

| Codec | Carquet Schreiben | DuckDB Schreiben | Verh. Schreiben | Carquet Lesen | DuckDB Lesen | Verh. Lesen | Carquet Größe | DuckDB Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.57ms** | 10.2ms | **1.83x** | **0.05ms** | 3.05ms | **61.0x**\* | 19.1MB | 16.1MB |
| snappy | **4.06ms** | 10.4ms | **2.56x** | **1.14ms** | 3.70ms | **3.25x** | 10.6MB | 12.3MB |
| zstd | **4.56ms** | 11.3ms | **2.49x** | **1.13ms** | 5.16ms | **4.57x** | 9.74MB | 9.92MB |
| lz4 | **4.34ms** | 10.6ms | **2.44x** | **0.87ms** | 3.04ms | **3.49x** | 10.6MB | 12.3MB |

</div>

<br/>

#### 100K Zeilen vs. DuckDB

<div align="center">

| Codec | Carquet Schreiben | DuckDB Schreiben | Verh. Schreiben | Carquet Lesen | DuckDB Lesen | Verh. Lesen | Carquet Größe | DuckDB Größe |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.01ms** | 1.79ms | **1.77x** | **0.01ms** | 0.54ms | **54.0x**\* | 1.91MB | 1.61MB |
| snappy | **1.00ms** | 2.43ms | **2.43x** | **0.22ms** | 0.93ms | **4.23x** | 1.06MB | 1.23MB |
| zstd | **1.14ms** | 3.40ms | **2.98x** | **0.22ms** | 1.59ms | **7.23x** | 0.97MB | 0.99MB |
| lz4 | **0.94ms** | 2.75ms | **2.93x** | **0.16ms** | 0.72ms | **4.50x** | 1.06MB | 1.23MB |

</div>

<br/>

#### Cross-Read derselben Datei (10 Mio. Zeilen)

Beide Bibliotheken lesen **dieselbe** Parquet-Datei, der fairste direkte Vergleich.

<div align="center">

| Codec | Writer | Carquet Lesen | Arrow C++ Lesen | Verhältnis |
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

#### Cross-Read derselben Datei vs. polars (10 Mio. Zeilen)

Jede Bibliothek liest die Datei, die der carquet-Benchmark schreibt, und die Datei, die polars mit seinen eigenen Einstellungen schreibt.

<div align="center">

| Codec | Writer | Carquet Lesen | polars Lesen | Verhältnis | Datei |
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

\* Zero-Copy-mmap-Pfad. fastparquet liest über pandas und kann weder BYTE_STREAM_SPLIT noch Page-Prüfsummen schreiben, daher sind seine Zeilen weniger direkt vergleichbar.

polars verwendet seinen eigenen Rust-Parquet-Reader und -Writer (`use_pyarrow=False`, sein Standard) und DuckDB seine eigenen in C++ (`COPY ... TO` aus einer In-Memory-Tabelle, `read_parquet` als Arrow-Tabelle abgeholt), mit denselben Daten, derselben Row-Group-Größe, demselben zstd-Level und LZ4_RAW für `lz4`. polars kann weder BYTE_STREAM_SPLIT noch Page-Prüfsummen schreiben; beide wählen ihre Encodings selbst und kodieren `id` und `category` per Dictionary, mit oder ohne Codec. Ohne Codec bleibt carquet bei PLAIN, damit eine solche Datei direkt aus dem mmap gelesen wird: Es schreibt dann 190.7 MB, wo polars und DuckDB 105 MB schreiben, und die Dauer eines unkomprimierten Schreibvorgangs folgt den Bytes, die durch das Dateisystem gehen. Lesezugriffe vergleicht die Tabelle zum Cross-Read derselben Datei fair.

</details>

<details>
<summary><b>Vollständige Windows-Ergebnisse</b> (Intel-Haswell-VM, MSVC)</summary>

<br/>

*Carquet 0.7.3, gebaut mit MSVC 19.44 (x64 Release, OpenMP), OpenStack-VM mit 4 vCPU (Intel Haswell, 3.1 GHz), 14.6GB RAM, virtuelle SAS-Festplatte, Windows Server 2025, Arrow C++ 24.0.0 (conda-forge), ZSTD-Level 1, gemessen am 2026-11-02. Kalte Lesezugriffe gehen auf die virtuelle Festplatte, was die Leseverhältnisse verringert; Schreiben und der Zero-Copy-Pfad sind CPU-gebunden.*

#### 10 Mio. Zeilen vs. Arrow C++

<div align="center">

| Codec | Carquet Schreiben | Arrow C++ Schreiben | Verh. Schreiben | Carquet Lesen | Arrow C++ Lesen | Verh. Lesen | Größe |
|-------|--------------|-----------------|---------|-------------|----------------|---------|------|
| none | **182ms** | 382ms | **2.10x** | **2.04ms** | 126.5ms | **62.0x**\* | 190.7MB |
| snappy | **175ms** | 594ms | **3.39x** | **115.6ms** | 134.9ms | **1.17x** | 125.1MB |
| zstd | **242ms** | 927ms | **3.83x** | **140.7ms** | 159.2ms | **1.13x** | 95.3MB |
| lz4 | **178ms** | 527ms | **2.96x** | **95.5ms** | 99.9ms | **1.05x** | 122.9MB |

</div>

<br/>

#### 1 Mio. Zeilen vs. Arrow C++

<div align="center">

| Codec | Carquet Schreiben | Arrow C++ Schreiben | Verh. Schreiben | Carquet Lesen | Arrow C++ Lesen | Verh. Lesen |
|-------|--------------|-----------------|---------|-------------|----------------|---------|
| none | **15.6ms** | 37.6ms | **2.41x** | **0.44ms** | 13.72ms | **31.2x**\* |
| snappy | **25.4ms** | 61.2ms | **2.41x** | **14.01ms** | 16.31ms | **1.16x** |
| zstd | **30.4ms** | 94.3ms | **3.10x** | **17.09ms** | 18.38ms | **1.08x** |
| lz4 | **26.4ms** | 53.8ms | **2.04x** | 13.07ms | **12.89ms** | 0.99x |

</div>

<br/>

#### 100K Zeilen vs. Arrow C++

<div align="center">

| Codec | Carquet Schreiben | Arrow C++ Schreiben | Verh. Schreiben | Carquet Lesen | Arrow C++ Lesen | Verh. Lesen |
|-------|--------------|-----------------|---------|-------------|----------------|---------|
| none | **3.53ms** | 3.95ms | **1.12x** | **0.16ms** | 2.13ms | **13.3x**\* |
| snappy | **5.60ms** | 6.23ms | **1.11x** | **2.79ms** | 3.92ms | **1.41x** |
| zstd | **7.11ms** | 9.79ms | **1.38x** | **2.86ms** | 4.36ms | **1.52x** |
| lz4 | **5.75ms** | 5.82ms | **1.01x** | 2.22ms | **2.15ms** | 0.97x |

</div>

<br/>

#### Cross-Read derselben Datei (10 Mio. Zeilen)

<div align="center">

| Codec | Writer | Carquet Lesen | Arrow C++ Lesen | Verhältnis |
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

\* Zero-Copy-mmap-Pfad

</details>

<details>
<summary><b>Benchmarks selbst ausführen</b></summary>

<br/>

```bash
make benchmark                                    # Release build of the benchmark programs into build/
./build/benchmark_carquet                         # carquet alone
python3 benchmark/run_benchmark.py --skip-xlarge  # full comparison with PyArrow (+ Arrow C++ if built)
```

<div align="center">

| `run_benchmark.py`-Flag / -Variable | Wirkung |
|---|---|
| `--quick` | Nur die 10M-Zeilen-Konfigurationen (das, was das Diagramm zeigt) |
| `--skip-xlarge` | Die 100M-Zeilen-Konfigurationen überspringen (~2 GB pro Codec, 30+ Minuten) |
| `--fastparquet` | Zusätzlich fastparquet vergleichen (`pip install fastparquet pandas`) |
| `--polars` | Zusätzlich den eigenen Rust-Parquet-Reader / -Writer von polars vergleichen (`pip install polars`) |
| `--duckdb` | Zusätzlich den eigenen C++-Parquet-Reader / -Writer von DuckDB vergleichen (`pip install duckdb pyarrow`) |
| `--no-pyarrow` / `--no-arrow-cpp` | PyArrow / Arrow C++ überspringen |
| `--iterations N` | Feste Anzahl an Iterationen (Standard: automatisch, 11–51) |
| `--build-dir DIR` / `--temp-dir DIR` | Wo die Binaries liegen / wohin die Testdateien geschrieben werden |
| `CARQUET_BENCH_ZSTD_LEVEL=3` | ZSTD-Level (Standard 1) |
| `CARQUET_BENCH_PHASE=write` | Nur `benchmark_carquet`: eine Phase messen (`write`, `read`, `read_nommap`), die anderen laufen einmal (zum Profiling) |

</div>

Benchmarken Sie immer einen **Release**-Build: `make benchmark` konfiguriert `build/` als Release neu; ein übrig gebliebenes Debug-`build/` lässt carquet um ein Mehrfaches langsamer erscheinen. `make native` + `-DCARQUET_BUILD_BENCHMARKS=ON` liefert die auf den Host abgestimmten Werte.

fastparquet verwendet dieselben Daten, dieselbe Row-Group-Größe, kein Dictionary und dasselbe zstd-Level sowie LZ4_RAW für `lz4`. Es kann weder BYTE_STREAM_SPLIT noch Page-Prüfsummen schreiben und liest über pandas, daher sind seine Werte weniger direkt vergleichbar als die von Arrow.

polars läuft mit seinem nativen Reader und Writer (nicht über PyArrow), denselben Daten, derselben Row-Group-Größe, demselben zstd-Level und LZ4_RAW für `lz4`. Es kann weder BYTE_STREAM_SPLIT noch Page-Prüfsummen schreiben und wählt das Dictionary-Encoding selbst (kein Schalter), wodurch seine Dateien auf diesen Daten kleiner werden.

Der Arrow-C++-Vergleich benötigt ein eigenes Target (Arrow C++ wird auf dem System gefunden oder über `CARQUET_ARROW_CPP_ROOT` angegeben):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCARQUET_NATIVE_ARCH=ON \
  -DCARQUET_BUILD_BENCHMARKS=ON -DCARQUET_BUILD_ARROW_CPP_BENCHMARK=ON \
  [-DCARQUET_ARROW_CPP_ROOT=/path/to/arrow-prefix]
cmake --build build -j
```

Er verwendet die Low-Level-API `parquet::ParquetFileReader` (ohne Arrow-Table-Materialisierung) mit parallelen Row-Group-Readern.

Unter Windows (Developer PowerShell for VS) kann Arrow C++ von conda-forge kommen (`micromamba create -p C:\arrow -c conda-forge libarrow libparquet`); seine DLLs müssen beim Ausführen des Benchmarks im `PATH` liegen:

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCARQUET_BUILD_BENCHMARKS=ON `
  -DCARQUET_BUILD_ARROW_CPP_BENCHMARK=ON -DCARQUET_ARROW_CPP_ROOT=C:/arrow/Library
cmake --build build
$env:PATH = "C:\arrow\Library\bin;$env:PATH"
python benchmark\run_benchmark.py --build-dir build --skip-xlarge --no-pyarrow
```

Halten Sie den Build- und den `--temp-dir`-Ordner aus dem Echtzeit-Virenscan heraus: Windows Defender scannt jede Datei, die der Benchmark schreibt.

Das README-Diagramm wird aus dem JSON erzeugt, das ein Lauf in `benchmark/` hinterlässt, in einer hellen und einer dunklen Variante, zwischen denen GitHub je nach Theme des Lesers wählt:

```bash
python3 benchmark/plot_readme_chart.py benchmark/bench_<version>_<os>_<arch>_<date>.json   # writes res/img/bench_10m_m3_{light,dark}.png (--name bench_10m_linux for the Linux figure)
```

</details>

<br/>

---

<!-- ────────────────────────────  KURZER BLICK  ──────────────────────────── -->

## Carquet in dreißig Sekunden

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

> **Wo carquet hineinpasst.** Arrow bleibt die richtige Wahl, wenn Sie sein Ökosystem brauchen (Compute-Kernel, Datasets, Flight, Verschlüsselung). carquet ist für C- und C++-Programme, eingebettete Systeme und Sprachlaufzeiten gedacht, die Parquet lediglich schnell und korrekt lesen und schreiben müssen.

<br/>

---

<!-- ────────────────────────────  INSTALLATION  ──────────────────────────── -->

## Installation

Dieser Abschnitt installiert die **C-Bibliothek, ihre Header und die `carquet`-CLI**. Python-Nutzer brauchen die separate [Python-API](#python-api) (`pip install carquet`).

**Voraussetzungen:** ein C11-Compiler (GCC 4.9+, Clang 3.4+, MSVC 2015+) und CMake 3.16+ (oder [xmake](#aus-dem-quellcode-mit-xmake)). zstd, zlib, lz4 und brotli werden vom System verwendet, falls vorhanden, und andernfalls nachgeladen. OpenMP ist optional (paralleles Lesen und Schreiben).

<br/>

### Aus dem Quellcode, mit `make`

Der einfachste Weg. `make` ist ein dünner Wrapper, der CMake mit den richtigen Flags aufruft; es gibt nichts weiter zu konfigurieren:

```bash
git clone https://github.com/Vitruves/carquet.git && cd carquet
make                  # optimized Release build into build/
sudo make install     # library, headers, CLI, pkg-config and CMake package files
```

Danach linken Sie mit `-lcarquet`, `pkg-config --cflags --libs carquet` oder `find_package(carquet)` in CMake.

<br/>

### Aus dem Quellcode, mit `xmake`

[xmake](https://xmake.io) benötigt sonst nichts Installiertes: Es lädt fest versionierte zstd 1.5.6, zlib 1.4, lz4 1.10.0 und brotli 1.1.0 herunter und linkt sie statisch, sodass die `carquet`-CLI keine Laufzeitabhängigkeit hat.

```bash
git clone https://github.com/Vitruves/carquet.git && cd carquet
xmake                         # Release static library + CLI into build/<plat>/<arch>/release/
xmake install -o /usr/local   # headers, library and CLI (sudo if the prefix needs it)
```

Eine statische Installation enthält nur `libcarquet.a`, linken Sie die Codecs also selbst (`-lcarquet -lzstd -lz -llz4`, dazu `-lbrotlienc -lbrotlidec -lbrotlicommon`, sofern nicht mit `--brotli=n` gebaut). Konfigurieren Sie stattdessen mit `xmake f --shared=y`, um eine eigenständige Shared Library mit eingebauten Codecs zu erhalten.

<br/>

### In Ihrem CMake-Projekt

```cmake
include(FetchContent)
FetchContent_Declare(carquet GIT_REPOSITORY https://github.com/Vitruves/carquet.git GIT_TAG main)
FetchContent_MakeAvailable(carquet)
target_link_libraries(myapp PRIVATE carquet)
```

Oder, nach `make install`: `find_package(carquet REQUIRED)` und `carquet::carquet` linken.

<br/>

---

<!-- ────────────────────────────  BUILD-KONFIGURATIONEN  ──────────────────────────── -->

## Build-Konfigurationen

### `make`-Targets

Jedes Target konfiguriert `build/` und baut es parallel. `make help` gibt diese Liste aus. Zu jedem gibt es ein [xmake-Äquivalent](#xmake).

<div align="center">

| Befehl | Build-Typ | Was Sie erhalten |
|---|---|---|
| `make` / `make release` | Release | Statische Bibliothek + `carquet`-CLI (der Standard) |
| `make native` | Release | Dasselbe, mit `-march=native` auf diese CPU abgestimmt (das Binary läuft nicht auf älteren CPUs) |
| `make shared` | Release | Shared Library (`.so` / `.dylib` / `.dll`) statt einer statischen |
| `make benchmark` | Release | Benchmark-Programme (`benchmark_carquet`, Profiling-Targets) |
| `make debug` | Debug | Bibliothek + CLI mit Assertions, ohne Optimierung |
| `make test` | Debug | Testsuite, die anschließend mit `ctest` ausgeführt wird |
| `make dev` | Debug | Alles: Tests, Beispiele, Benchmarks, Interop-Programme |
| `make fuzz` | Debug | libFuzzer-Targets (mit einer Clang-Toolchain) |
| `make install` | Release | Baut `release` und installiert dann nach `PREFIX` |
| `make clean` | | Löscht das Build-Verzeichnis |

</div>

<div align="center">

| Variable | Standard | Beispiel |
|---|---|---|
| `PREFIX` | CMake-Standard (`/usr/local` unter Unix) | `make install PREFIX=$HOME/.local` |
| `BUILD` | `build` | `make test BUILD=build-debug` (mehrere Konfigurationen nebeneinander halten) |
| `JOBS` | Anzahl der Kerne | `make JOBS=4` |
| `CMAKE` | `cmake` | `make CMAKE=/opt/cmake/bin/cmake` |

</div>

Alle Targets teilen sich standardmäßig `build/`, sodass `make test` nach `make benchmark` es als Debug neu konfiguriert. Verwenden Sie `BUILD=`, um einen Release- und einen Debug-Baum getrennt zu halten.

<br/>

### CMake-Optionen

Für alles, was die `make`-Targets nicht abdecken, rufen Sie CMake direkt auf und übergeben Optionen mit `-DOPTION=ON|OFF`:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCARQUET_BUILD_SHARED=ON -DCARQUET_ENABLE_BROTLI=OFF
cmake --build build -j
sudo cmake --install build --prefix /usr/local
```

<div align="center">

| Was gebaut wird | Standard | |
|---|:---:|---|
| `CARQUET_BUILD_CLI` | ON | `carquet`-Kommandozeilenwerkzeug |
| `CARQUET_BUILD_SHARED` | OFF | Shared statt statischer Bibliothek |
| `CARQUET_BUILD_DEV` | OFF | Schaltet Tests, Beispiele, Benchmarks und Interop auf einmal ein |
| `CARQUET_BUILD_TESTS` | = DEV | Testsuite (`ctest`) |
| `CARQUET_BUILD_EXAMPLES` | = DEV | Programme in [`examples/`](examples/) |
| `CARQUET_BUILD_BENCHMARKS` | = DEV | Benchmark- und Profiling-Programme |
| `CARQUET_BUILD_ARROW_CPP_BENCHMARK` | OFF | Arrow-C++-Vergleichsbenchmark (benötigt Arrow C++) |
| `CARQUET_BUILD_INTEROP` | = DEV | C- / Python-Round-Trip-Programme |
| `CARQUET_BUILD_FUZZ` | OFF | Fuzz-Targets |
| `CARQUET_BUILD_DOCS` | OFF | `docs`-Target, Doxygen-HTML nach `build/docs/html/` |

| Abhängigkeiten | Standard | |
|---|:---:|---|
| `CARQUET_ENABLE_BROTLI` | ON | BROTLI-Codec; OFF entfernt die libbrotli-Abhängigkeit |
| `CARQUET_BUNDLE_DEPS` | OFF | zstd / zlib / lz4 / brotli immer nachladen und statisch einbinden (portable Artefakte, Python-Wheel) |
| `CARQUET_ZSTD_TARGET`, `_ZLIB_`, `_LZ4_`, `_BROTLI_TARGET` | leer | Ein vorhandenes CMake-Target linken, statt zu suchen oder nachzuladen (siehe unten) |
| `CARQUET_ARROW_CPP_ROOT` | leer | Installationspräfix von Arrow C++ für den Vergleichsbenchmark |
| `CMAKE_DISABLE_FIND_PACKAGE_OpenMP` | OFF | ON baut ohne OpenMP (kein `libgomp` / `vcomp140.dll` zur Laufzeit) |

| CPU | Standard | |
|---|:---:|---|
| `CARQUET_NATIVE_ARCH` | OFF | `-march=native`; am schnellsten, Binary nur für den Host |
| `CARQUET_ENABLE_SSE`, `_AVX`, `_AVX2`, `_AVX512` | ON | x86-SIMD-Kernel, zur Laufzeit danach ausgewählt, was die CPU unterstützt |
| `CARQUET_ENABLE_NEON` | ON | ARM-NEON-Kernel |
| `CARQUET_ENABLE_SVE` | OFF | ARM-SVE-Kernel (experimentell) |
| `CARQUET_MSVC_HARDENING` | ON | MSVC: `/guard:cf` und `/CETCOMPAT` |

</div>

SIMD-Kernel werden einkompiliert und zur Laufzeit mit skalaren Fallbacks ausgewählt, sodass ein Standard-Build auf jeder CPU seiner Architektur läuft. Nur `CARQUET_NATIVE_ARCH` bindet das Binary an die Build-Maschine.

<br/>

### xmake

`xmake.lua` ist eine vollwertige Alternative zu CMake mit denselben Optionen und Standardwerten. Einmal mit `xmake f` konfigurieren, dann baut `xmake`; die Konfiguration bleibt bis zum nächsten `xmake f` erhalten.

<div align="center">

| `make`-Target | xmake-Äquivalent |
|---|---|
| `make` | `xmake` |
| `make native` | `xmake f --native_arch=y && xmake` |
| `make shared` | `xmake f --shared=y && xmake` |
| `make benchmark` | `xmake f --benchmarks=y && xmake` |
| `make debug` | `xmake f -m debug && xmake` |
| `make test` | `xmake f -m debug --tests=y && xmake && xmake test` |
| `make dev` | `xmake f -m debug --dev=y && xmake` |
| `make fuzz` | `xmake f -m debug --fuzz=y --toolchain=clang && xmake` |
| `make clean` | `xmake clean` (oder `xmake f -c`, um auch die Konfiguration zurückzusetzen) |
| `cmake --build build --target docs` | `xmake docs` (kein Konfigurations-Flag nötig) |

</div>

Die Optionen entsprechen denen von CMake, ohne das Präfix `CARQUET_`, in Kleinbuchstaben, als `--option=y|n`. Sie lassen sich frei kombinieren: `xmake f -m release --shared=y --brotli=n --avx512=n`.

<div align="center">

| xmake-Option | Standard | Beschreibung |
|--------------|---------|-------------|
| `--dev` | n | Tests, Beispiele, Benchmarks und Interop bauen |
| `--tests` / `--examples` / `--benchmarks` / `--interop` | n | Eine Gruppe einzeln bauen |
| `--arrow_cpp_benchmark` | n | Arrow-C++-Vergleichsbenchmark (verwendet Arrow aus dem xmake-Repo, falls verfügbar) |
| `--cli` | y | Das `carquet`-CLI-Tool bauen |
| `--shared` | n | Eine Shared Library statt einer statischen bauen |
| `--openmp` | y | Paralleles Lesen von Spalten mit OpenMP (automatisch deaktiviert, falls nicht verfügbar) |
| `--native_arch` | n | `-march=native` für maximale Leistung (Binary nur für den Host) |
| `--sse` / `--avx` / `--avx2` / `--avx512` / `--neon` | y | SIMD-Befehlssätze (automatisch erkannt) |
| `--sve` | n | ARM SVE (experimentell) |
| `--brotli` | y | BROTLI-Codec (libbrotli aus dem xmake-Repo) |
| `--fuzz` | n | Fuzz-Targets bauen (mit `--toolchain=clang`); dann `--fuzz_engine=libFuzzer\|AFL`, `--fuzz_sanitizers=y\|n` |

</div>

<details>
<summary><b>Windows</b> (MSVC, clang-cl, MinGW-w64)</summary>

<br/>

MSVC (x64 und Win32), clang-cl und MinGW-w64 GCC werden alle unterstützt, statisch oder shared. `CMakePresets.json` enthält die Presets `msvc`, `msvc-shared`, `clang-cl` und `mingw`:

```powershell
# from a Developer PowerShell for VS (or with MinGW-w64 gcc + ninja on PATH for "mingw")
cmake --preset msvc
cmake --build --preset msvc
ctest --preset msvc
```

- Wenn Sie von Hand konfigurieren, setzen Sie den C++-Compiler ebenso wie den C-Compiler (zum Beispiel `CC=clang-cl CXX=clang-cl`): Das nachgeladene zstd-Projekt aktiviert C++, und CMake wählt sonst einen nicht passenden Treiber.
- Mit `-DCARQUET_BUILD_SHARED=ON` erhalten Sie `carquet.dll` plus die Importbibliothek `carquet.lib` (`libcarquet.dll` / `libcarquet.dll.a` mit MinGW). Nutzer müssen `CARQUET_BUILD_SHARED` definieren; `find_package(carquet)` und `carquet.pc` erledigen das für Sie. Legen Sie die DLL neben Ihre ausführbare Datei oder in den `PATH`.
- Geben Sie Speicher, den carquet Ihnen übergibt, etwa die Ausgabe von `carquet_writer_get_buffer()`, mit `carquet_free()` frei und nicht mit `free()`. Die DLL und Ihr Programm können unterschiedliche Heaps der C-Laufzeit verwenden (Debug- vs. Release-CRT, `/MT`, MinGW vs. MSVC).
- Dateipfade dürfen UTF-8 sein (Nicht-ASCII-Namen funktionieren). Die `carquet`-CLI akzeptiert Unicode-Argumente und gibt UTF-8 auf der Konsole aus.
- MinGW-Builds mit OpenMP benötigen zur Laufzeit `libgomp-1.dll` und `libwinpthread-1.dll`. MSVC-Builds benötigen `vcomp140.dll` (aus dem Visual C++ Redistributable). Übergeben Sie `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON` für einen Build ohne diese Abhängigkeit.
- Die Machine-Learning-Heuristik von Windows Defender stellt `test_encoding_roundtrip.exe` und `test_fuzz_regressions.exe` möglicherweise als `Trojan:Win64/CobaltStrike.RDH!MTB` unter Quarantäne (ein Fehlalarm wegen ihrer eingebetteten binären Testdaten; ctest meldet sie dann als „Not Run"). Schließen Sie das Build-Verzeichnis vom Scan aus, um die vollständige Suite auszuführen.

</details>

<details>
<summary><b>Eigene zstd / zlib / lz4 / brotli verwenden</b> (carquet in ein größeres CMake-Projekt einbetten)</summary>

<br/>

Wird carquet per `add_subdirectory()` oder `FetchContent` eingebunden, löst es jede Kompressionsbibliothek in dieser Reihenfolge auf:

1. Das durch `CARQUET_ZSTD_TARGET`, `CARQUET_ZLIB_TARGET`, `CARQUET_LZ4_TARGET` oder `CARQUET_BROTLI_TARGET` benannte Target, falls gesetzt.
2. Eine Systemkopie (wird übersprungen, wenn `CARQUET_BUNDLE_DEPS` ON ist).
3. Eine Kopie, die es selbst nachlädt und baut. Baut Ihr Projekt die Bibliothek bereits unter ihrem üblichen Target-Namen (`libzstd_static`, `zlibstatic`, `lz4_static`), verwendet carquet dieses Target weiter, statt eine zweite Kopie nachzuladen.

Ein Projekt, das diese Bibliotheken selbst mitliefert und keine Systemkopie hat, braucht daher keine Konfiguration. Um explizit zu wählen, benennen Sie das Target:

```cmake
set(CARQUET_ZLIB_TARGET zlibstatic)
add_subdirectory(carquet)
```

Ein benanntes Target wird unverändert gelinkt, ohne Suche und ohne Nachladen, und ein Name, der kein Target ist, ist ein Konfigurationsfehler und kein stiller Fallback. Das Target kann importiert oder im Baum gebaut, statisch oder shared sein und muss seine Include-Verzeichnisse als Usage Requirement mitführen.

</details>

<details>
<summary><b>Tests, Sanitizer und API-Dokumentation</b></summary>

<br/>

```bash
make test                                    # Debug build + ctest
make dev && ctest --test-dir build           # everything, including examples and interop programs
cmake -B build -DCARQUET_BUILD_DOCS=ON && cmake --build build --target docs   # Doxygen → build/docs/html/
```

[CONTRIBUTING.md](CONTRIBUTING.md) beschreibt das Gate pro Pull Request (Tests, Sanitizer, Fuzzing, Interop, Benchmarks).

</details>

<a id="ai-coding-agents"></a>

<details>
<summary><b>KI-Coding-Agenten</b> (ein fertiger Skill für Claude Code und Codex)</summary>

<br/>

[`.agents/skills/carquet/`](.agents/skills/carquet/) ist ein [Agent Skill](https://agentskills.io), der einem Coding-Agenten beibringt, wie carquet in Ihr Projekt integriert wird: Build-Anbindung (CMake, FetchContent, pkg-config, xmake), welche API wofür, vollständige Rezepte, die Regeln zu Levels / Null-Bitmaps / Lebensdauern, Typzuordnungen und die üblichen Fallstricke samt ihren Lösungen. Kopieren oder verlinken Sie ihn in Ihr Repository, und der Agent greift automatisch darauf zu:

```bash
mkdir -p .claude/skills && cp -r path/to/carquet/.agents/skills/carquet .claude/skills/   # Claude Code
mkdir -p .agents/skills && cp -r path/to/carquet/.agents/skills/carquet .agents/skills/   # Codex CLI
ln -s ../../third_party/carquet/.agents/skills/carquet .claude/skills/carquet               # vendored: stays in sync
```

Dieselben Dateien funktionieren auch als persönlicher Skill (`~/.claude/skills/`, `~/.codex/skills/`).

</details>

<br/>

---

<!-- ────────────────────────────  C-API  ──────────────────────────── -->

## C-API

Unten ein Schreib- und ein Lesebeispiel; alles Weitere behandelt das [Handbuch in `docs/`](docs/README.md).

<br/>

### Eine Parquet-Datei schreiben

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

### Eine Parquet-Datei lesen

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

### Weitere Rezepte

Alles jenseits von flachem Lesen/Schreiben steht im Handbuch; jede Seite verlinkt ein lauffähiges Beispiel:

<div align="center">

| Sie möchten… | Siehe |
|---|---|
| Nullable Spalten, Row Groups, Ausgabe in einen Puffer | [`docs/writing.md`](docs/writing.md) |
| Listen, Maps, Gruppen, Definition-/Repetition-Levels | [`docs/nested-data.md`](docs/nested-data.md) |
| Spaltenprojektion, Statistiken, Metadaten-Inspektion | [`docs/reading.md`](docs/reading.md) |
| Predicate Pushdown, Filterung auf Page-Ebene | [`docs/reading.md`](docs/reading.md) |
| Row Groups an eine bestehende Datei anhängen | [`docs/writing.md`](docs/writing.md#append-to-an-existing-file) |
| Kompression, eigene Codecs, Writer-Tuning | [`docs/writing.md`](docs/writing.md), [`docs/performance.md`](docs/performance.md) |
| mmap, Zero-Copy, Prebuffering, I/O-Coalescing | [`docs/performance.md`](docs/performance.md) |
| Fehlercodes und Hinweise zur Fehlerbehebung | [`docs/error-handling.md`](docs/error-handling.md) |

</div>

<br/>

### API-Referenz

Die vollständige API steht in [`include/carquet/carquet.h`](include/carquet/carquet.h). Wichtige Typen:

<div align="center">

| Typ | Zweck |
|------|---------|
| `carquet_reader_t` | Datei-Reader (öffnen aus Pfad, `FILE*` oder Speicherpuffer) |
| `carquet_writer_t` | Datei-Writer |
| `carquet_batch_reader_t` | High-Level-Batch-Iteration |
| `carquet_schema_t` | Schemadefinition und -introspektion |
| `carquet_error_t` | Ausführliche Fehlerinformation (Code, Meldung, Quellposition, Hinweis zur Behebung) |

</div>

Das [Handbuch](docs/README.md) erklärt, wann welche Schnittstelle zu verwenden ist; Quelltextaufbau und Architektur sind in [CONTRIBUTING.md](CONTRIBUTING.md) dokumentiert. Eine durchsuchbare HTML-Referenz lässt sich mit Doxygen aus den Headern erzeugen, siehe *Tests, Sanitizer und API-Dokumentation* unter [Build-Konfigurationen](#build-konfigurationen).

<details>
<summary><b>Beispielanwendung: MetricStore</b> (<code>mocklib/</code>)</summary>

<br/>

[`mocklib/`](mocklib/) ist **MetricStore**, eine vollständige, eigenständige Beispielanwendung auf Basis von carquet, nützlich sowohl als Referenz für den praktischen Einsatz als auch als End-to-End-Integrationstest der öffentlichen API.

Sie modelliert einen Zeitreihen-Telemetriespeicher (Ereignisse aufnehmen, dann inspizieren und abfragen) und nutzt dabei **117 der 143 öffentlichen Funktionen von carquet (~82 %)**:

- **Schreibseite**: Schemaaufbau mit logischen Typen, Encoding / Kompression / Bloom-Tuning pro Spalte, Page-Indexe und Statistiken
- **Leseseite**: Spaltenprojektion, Predicate Pushdown, Filterung auf Page-Ebene, Bloom-Mitgliedschaftstests, die Arrow-C-Data-Interface-Brücke, Rekonstruktion verschachtelter `LIST`-Spalten, Puffer-/Append-I/O und Metadaten-Introspektion

Sie linkt carquet so, wie es jedes nachgelagerte Projekt täte (`find_package(carquet)` / `add_subdirectory`), enthält einen selbstprüfenden Round-Trip-Test, und ihr `write_sample`-Binary erzeugt eine Datei zur externen Inspektion. Siehe [`mocklib/README.md`](mocklib/README.md).

</details>

<br/>

---

<!-- ────────────────────────────  PYTHON-API  ──────────────────────────── -->

## Python-API

`carquet` auf PyPI ist kein Wrapper um die obigen C-Aufrufe: Es ist eine **pythonische API im Stil von `pyarrow.parquet`** (`read_table`, `ParquetFile`, `ParquetWriter`, DNF-`filters`) auf Basis derselben Engine. Das Wheel bündelt die C-Bibliothek mit allen einkompilierten Codecs; die Daten gelangen über das Arrow C Data Interface nach Python, sodass Dekodierung, Dekompression und I/O in C ohne GIL laufen. **Sie hat keine Abhängigkeiten**: Lesevorgänge liefern eine `carquet.Table`, die sich selbst in Python-Werte, NumPy und pandas umwandelt und die polars, DuckDB und PyArrow ohne Kopie übernehmen.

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

| Sie möchten… | Verwenden |
|---|---|
| Eine Datei, ein Verzeichnis, Bytes oder ein Dateiobjekt lesen | `cq.read_table`, `cq.read_pandas` |
| Große Dateien streamen | `ParquetFile.iter_batches`, `cq.iter_batches` |
| Mit Statistiken, Page-Indexen, Bloom-Filtern prunen | `filters=` (DNF, exakte Ergebnisse), `ParquetFile.bloom_filter` |
| Tabellen, DataFrames, polars, DuckDB-Ergebnisse schreiben | `cq.write_table`, `cq.ParquetWriter` (inkrementell, `append=True`) |
| Daten an pandas, NumPy, polars, DuckDB, PyArrow übergeben | `t.to_pandas()`, `t.column("x").to_numpy()`, `polars.DataFrame(t)`, `pyarrow.table(t)` |
| Eine Datei inspizieren, ohne ihre Daten zu lesen | `cq.read_metadata`, `cq.read_parquet_schema`, `cq.info`, `cq.validate` |

</div>

Typen durchlaufen den Round-Trip mit `pyarrow.parquet` exakt (Zeitzonen, Kategorien, Dezimalzahlen, Large-Typen, verschachtelte Daten). Die vollständige Referenz steht in [`python/README.md`](python/README.md).

<br/>

---

<!-- ────────────────────────────  CLI-TOOL  ──────────────────────────── -->

## CLI-Tool

Carquet wird mit einem Kommandozeilenwerkzeug zum Inspizieren von Parquet-Dateien und zum Generieren von C-Reader-Code ausgeliefert. Es wird standardmäßig zusammen mit der Bibliothek gebaut und installiert.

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

Typische Verwendung:

```bash
carquet schema data.parquet
carquet head -n 20 data.parquet
carquet stat data.parquet
carquet validate data.parquet
```

<br/>

### Zeilenfilterung

`cat`, `count`, `head`, `tail`, `sample` und `export` akzeptieren `-p / --filter EXPR`, um ein Zeilenprädikat bis auf die Page-Ebene durchzureichen: Nur Pages, deren Min/Max im Column Index zum Prädikat passen können, werden dekomprimiert.

```bash
carquet cat -p "price > 100 AND status = 'active'" data.parquet
carquet count --filter "id >= 1000" data.parquet
carquet export --filter "ts IS NOT NULL" -c id,ts data.parquet
```

Die Grammatik lautet `column OP value [AND column OP value]...` mit `OP` ∈ {`=`, `==`, `!=`, `<>`, `<`, `<=`, `>`, `>=`}, dazu `column IS NULL` / `column IS NOT NULL`.

> Die Filterung setzt voraus, dass die Datei einen Page-Index hat (`write_page_index = true`).

<br/>

### Code-Generierung

Erzeugen Sie aus dem Schema einer beliebigen Parquet-Datei einen vollständigen, kompilierbaren C-Reader:

```bash
carquet codegen -f data.parquet -o reader.c
# Generated: reader.c
# Compile:   clang -o reader reader.c -I.../include -L.../build -lcarquet ...

./reader                    # reads data.parquet (embedded as default)
./reader other.parquet      # override with a different file
```

<details>
<summary><b>codegen-Optionen</b></summary>

<br/>

<div align="center">

| Flag | Beschreibung |
|------|-------------|
| `-f`, `--file FILE` | Parquet-Datei, deren Schema inspiziert wird |
| `-o`, `--output FILE` | Ausgabe-Quelldatei (Standard: stdout) |
| `--mmap` | Memory-Mapped I/O im generierten Code verwenden |
| `--skeleton` | Ein leeres `process_batch` für eigene Logik generieren |
| `-c`, `--columns COLS` | Kommagetrennter Spaltenfilter |
| `-b`, `--batch-size N` | Batch-Größe (Standard: 1024) |

</div>

</details>

<br/>

---

<!-- ────────────────────────────  UNTERSTÜTZTE FUNKTIONEN  ──────────────────────────── -->

## Unterstützte Parquet-Funktionen

Was die Bibliothek heute implementiert, nach Bereichen.

<br/>

### Format

<div align="center">

| Funktion | Status |
|---------|--------|
| Physische Typen | ✓  Alle 8 (BOOLEAN bis FIXED_LEN_BYTE_ARRAY) |
| Logische Typen | ✓  STRING, DATE, TIME, TIMESTAMP, DECIMAL, UUID, JSON, INTERVAL, FLOAT16, VARIANT, GEOMETRY, GEOGRAPHY |
| Encodings | ✓  PLAIN, RLE, DICTIONARY, DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY, BYTE_STREAM_SPLIT (Lesen + Schreiben) |
| Data-Page-Versionen | ✓  V1 (Standard) und V2 (Lesen + Schreiben) |
| Kompression | ✓  UNCOMPRESSED, SNAPPY, GZIP, LZ4 (Hadoop-Framing, Codec 5), LZ4_RAW (Codec 7), ZSTD, BROTLI (`CARQUET_ENABLE_BROTLI`, Standard ON); LZO über `carquet_register_codec()` |
| Verschachtelte Schemata | ✓  Gruppen, Listen, Maps mit Definition-/Repetition-Levels; automatisches Shredding einstufiger LIST/MAP beim Schreiben (`carquet_writer_write_list_column`) und List-Rekonstruktion beim Lesen; Emission eines verschachtelten `ARROW:schema` |
| Verschlüsselung | ✗ Nicht unterstützt; eine Datei mit verschlüsseltem Footer (`PARE`) wird als `CARQUET_ERROR_NOT_IMPLEMENTED` mit einer expliziten Meldung gemeldet |

</div>

<details>
<summary><b>Indizierung &amp; Pruning</b></summary>

<br/>

<div align="center">

| Funktion | Status |
|---------|--------|
| Bloom-Filter | ✓  Lesen, Schreiben und Abfragen (`carquet_bloom_filter_check_*`); werden automatisch für das Row-Group-Pruning herangezogen |
| Page-Indexe | ✓  Column Index + Offset Index (Lesen + Schreiben + Zugriff auf Statistiken pro Page) |
| Statistiken | ✓  Min/Max/Null-Anzahl pro Column Chunk; exakter `distinct_count` für Dictionary-Spalten; Parquet-2.9-SizeStatistics (unkodierte Byte-Array-Bytes + Level-Histogramme) |
| Predicate Pushdown | ✓  Automatisches Row-Group-Pruning über Statistiken + Bloom-Filter (kein Callback nötig); Filterung auf Page-Ebene über den Column Index (`carquet_batch_reader_set_page_filter`) |
| Geostatistiken | ✓  Bounding Box und Geometrietypen pro Spalte für GEOMETRY/GEOGRAPHY (`carquet_reader_geospatial_statistics`) |
| Spaltenprojektion | ✓  Nur ausgewählte Spalten lesen |
| Zeilenfenster | ✓  Einen `[offset, limit)`-Ausschnitt der Zeilen lesen und Pages dabei vollständig überspringen (`carquet_batch_reader_set_row_range`) |

</div>

</details>

<details>
<summary><b>I/O &amp; Erweiterbarkeit</b></summary>

<br/>

<div align="center">

| Funktion | Status |
|---------|--------|
| Append | ✓  Row Groups an eine bestehende Datei anhängen (`carquet_writer_open_append`) |
| Eigene Codecs | ✓  Eigene Compress-/Decompress-Implementierung pro Codec-Slot registrieren (`carquet_register_codec`) |
| Key-Value-Metadaten | ✓  Beliebige Footer-Metadaten lesen und schreiben |
| Metadaten pro Feld | ✓  Arrow `Field.custom_metadata` (Variablenbezeichnungen/-beschreibungen) über `ARROW:schema` (Lesen + Schreiben) |
| Optionen pro Spalte | ✓  Encoding, Kompression, Statistiken, Bloom-Filter pro Spalte |
| Puffer-Writer | ✓  Parquet in einen Speicherpuffer schreiben |
| CRC32 | ✓  Verifikation auf Page-Ebene (hardwarebeschleunigt auf ARM) |
| Memory-Mapped I/O | ✓  Zero-Copy-Lesen für unkomprimierte PLAIN-Daten |
| Dictionary-erhaltendes Lesen | ✓  RLE-Indizes + Dictionary statt materialisierter Werte zurückgeben (`preserve_dictionaries`, `carquet_row_batch_column_dictionary`) |
| I/O-Coalescing | ✓  Mehrspaltiges Lesen in einem einzigen I/O vorpuffern |
| Spekulativer Footer | ✓  Öffnen der Datei mit einem einzigen I/O bei den meisten Dateien |
| Paralleles Lesen mit OpenMP | ✓  Sofern verfügbar |
| Paralleles Schreiben | ✓  Paralleles Kodieren/Komprimieren auf Page-Ebene über Spalten hinweg (OpenMP) + Row-Group-I/O im Hintergrund (`async_io`) |

</div>

</details>

<br/>

---

<!-- ────────────────────────────  INTEROPERABILITÄT  ──────────────────────────── -->

## Interoperabilität

Carquet-Dateien sind vollständig kompatibel mit PyArrow, DuckDB, Spark und jedem anderen Parquet-Reader.

```python
import pyarrow.parquet as pq
table = pq.read_table("carquet_output.parquet")  # just works
```

```sql
-- DuckDB
SELECT * FROM read_parquet('carquet_output.parquet');
```

<details>
<summary><b>Interop-Testsuite</b></summary>

<br/>

Bidirektionale Round-Trips (C schreibt / Python liest, und umgekehrt):

```bash
cmake -B build -DCARQUET_BUILD_INTEROP=ON && cmake --build build
python3 interop/run_interop.py
```

Große Snappy-Dateien mit vielen Row Groups (viele Row Groups, breite `BYTE_ARRAY`-Spalten, Page-Offsets jenseits von 2 GiB) haben einen eigenen Generator, der die Datei mit PyArrow erzeugt und prüft, dass carquet jede Page dekodiert:

```bash
CARQUET_BIN=build/carquet python3 interop/snappy_multi_rowgroup.py --rows 150000 --row-groups 92
```

</details>

<br/>

---

<!-- ────────────────────────────  MITWIRKEN & LIZENZ  ──────────────────────────── -->

## Mitwirken, Zitieren, Lizenz

- **Mitwirken**: [CONTRIBUTING.md](CONTRIBUTING.md) behandelt Einrichtung, Code-Stil und das Gate pro Pull Request (Tests, Sanitizer, Fuzzing, Interop, Benchmarks). Release Notes stehen in [CHANGELOG.md](CHANGELOG.md).
- **Zitieren**: eine [`CITATION.cff`](CITATION.cff) liegt bei; GitHubs Schaltfläche „Cite this repository" formatiert sie als BibTeX oder APA.
- **Lizenz**: MIT, siehe [LICENSE](LICENSE).
