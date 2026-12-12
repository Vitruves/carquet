<h1 align="center">
  <img src="res/img/carquet_banner.png" alt="Carquet" width="840" />
</h1>

<p align="center">
  一个快速、纯 C 实现的 Apache Parquet 文件读写库。
</p>

<p align="center">
  <a href="https://vitruves.github.io/carquet/"><img src="https://img.shields.io/badge/Website-vitruves.github.io%2Fcarquet-2a78d6?style=for-the-badge" alt="官方网站" /></a>
</p>

<p align="center">
  <a href="https://github.com/Vitruves/carquet/actions/workflows/cpp.yml"><img src="https://github.com/Vitruves/carquet/actions/workflows/cpp.yml/badge.svg" alt="构建" /></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-blue" alt="平台" />
  <img src="https://img.shields.io/badge/C-C11-blue" alt="C 标准" />
  <a href="https://github.com/Vitruves/carquet/releases"><img src="https://img.shields.io/github/v/release/Vitruves/carquet?color=blue" alt="发布版本" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="许可证" /></a>
  <a href="https://github.com/Vitruves/carquet/graphs/traffic"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Vitruves/carquet/traffic/clones.json" alt="克隆数" /></a>
  <br/>
  <a href="https://pypi.org/project/carquet/"><img src="https://img.shields.io/pypi/v/carquet?color=blue&label=pypi" alt="PyPI" /></a>
  <a href="https://pypi.org/project/carquet/"><img src="https://img.shields.io/pypi/pyversions/carquet" alt="Python 版本" /></a>
  <a href="https://pepy.tech/projects/carquet"><img src="https://img.shields.io/pepy/dt/carquet?color=blue&label=pypi%20downloads" alt="PyPI 下载量" /></a>
  <img src="https://img.shields.io/badge/SIMD-SSE4.2%20%C2%B7%20AVX2%20%C2%B7%20AVX--512%20%C2%B7%20NEON%20%C2%B7%20SVE-eb6834" alt="SIMD" />
</p>

<p align="center">
  <a href="#亮点">亮点</a> &nbsp;·&nbsp;
  <a href="#基准测试">基准测试</a> &nbsp;·&nbsp;
  <a href="#安装">安装</a> &nbsp;·&nbsp;
  <a href="#构建配置">构建配置</a> &nbsp;·&nbsp;
  <a href="#c-api">C API</a> &nbsp;·&nbsp;
  <a href="#python-api">Python API</a> &nbsp;·&nbsp;
  <a href="#cli-工具">CLI</a> &nbsp;·&nbsp;
  <a href="#parquet-功能支持">功能支持</a> &nbsp;·&nbsp;
  <a href="docs/README.md">手册</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">更新日志</a>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp;
  <b>简体中文</b> &nbsp;·&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;·&nbsp;
  <a href="README.ko.md">한국어</a> &nbsp;·&nbsp;
  <a href="README.de.md">Deutsch</a> &nbsp;·&nbsp;
  <a href="README.fr.md">Français</a> &nbsp;·&nbsp;
  <a href="README.pt-BR.md">Português (Brasil)</a>
</p>

<br/>

---

<!-- ────────────────────────────  亮点  ──────────────────────────── -->

## 亮点

<div align="center">

| | |
|---|---|
| ⚡ **快速** | 写入比 Arrow C++ **快 2.4–11.2 倍**，读取同一个文件的压缩数据**快 1.7–2.6 倍**（Apple M3，1000 万行）；使用编解码器时，读取还比 polars **快 3.8–5.5 倍**，比 DuckDB **快 3.7–5.3 倍**。未压缩数据直接从 mmap 提供，仅需 **0.25 ms**。支持 SSE4.2 / AVX2 / AVX-512 / NEON / SVE 的 SIMD 优化，运行时分派。 |
| 🪶 **小巧** | 纯 C11，库仅 **约 500 KB**（Arrow C++：50 MB 以上）。四个压缩依赖（zstd、zlib、lz4、brotli），缺失时自动获取。一条 `make` 或 `xmake` 命令，一分钟内完成构建。 |
| 📦 **完整** | 所有物理类型和编码，Snappy / GZIP / LZ4 / ZSTD / Brotli，V1 + V2 页，任意深度的嵌套模式，布隆过滤器，页索引，基于统计信息的剪枝，追加写入。[完整矩阵 ↓](#parquet-功能支持) |
| 🔗 **可互操作** | 生成的文件开箱即可被 PyArrow、DuckDB 和 Spark 读取。零依赖的 [Arrow C Data Interface](docs/reading.md#export-to-arrow-c-data-interface) 桥接（任意深度的 struct / list / map），以及无任何依赖的完整 [Python API](#python-api)。 |
| 🛠 **工具** | `carquet` CLI 用于检视、过滤、导出和校验文件，另有 `codegen` 可生成开箱即可编译的 C 读取器。还为 Claude Code 和 Codex 提供了现成的[智能体技能](#ai-coding-agents)。 |

</div>

<br/>

---

<!-- ────────────────────────────  基准测试  ──────────────────────────── -->

## 基准测试

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="res/img/bench_10m_m3_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="res/img/bench_10m_m3_light.png">
    <img src="res/img/bench_10m_m3_light.png" alt="Apple M3 上 1000 万行的写入和读取耗时：carquet 与 Arrow C++、PyArrow、fastparquet、polars 和 DuckDB 按编解码器对比" width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="res/img/bench_10m_linux_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="res/img/bench_10m_linux_light.png">
    <img src="res/img/bench_10m_linux_light.png" alt="Linux（AMD EPYC 8124P）上 1000 万行的写入和读取耗时：carquet 与 Arrow C++、PyArrow、fastparquet、polars 和 DuckDB 按编解码器对比" width="900">
  </picture>
</p>

<p align="center"><b><a href="https://vitruves.github.io/carquet/">在网站上浏览交互式基准测试 →</a></b><br/><sub>可在读取与写入之间切换，也可在 10 万、100 万和 1000 万行之间切换</sub></p>

1000 万行下 carquet 相对 Arrow C++ 的加速比（越高 = carquet 越快）：

<div align="center">

| | ARM · Apple M3 | | x86 · Windows（Haswell，MSVC） | | x86 · Linux（EPYC 8124P） | |
|---|---:|---:|---:|---:|---:|---:|
| **编解码器** | **写入** | **读取** | **写入** | **读取** | **写入** | **读取** |
| snappy | **8.37x** | **3.25x** | **3.39x** | **1.17x** | **8.70x** | **3.68x** |
| zstd | **11.4x** | **3.65x** | **3.83x** | **1.13x** | **13.7x** | **2.80x** |
| lz4 | **8.56x** | **2.49x** | **2.96x** | **1.05x** | **8.91x** | **1.91x** |
| none | **2.57x** | **55.5x**\* | **2.10x** | **62.0x**\* | **5.16x** | **20.3x**\* |

</div>

<sub>\* mmap 零拷贝路径。Apple M3：carquet 0.9.1 对比 Arrow C++ 26.0.1（2026-12-12）。Linux：carquet 0.9.1 对比 Arrow C++ 26.0.1（2026-12-10，文件位于 tmpfs）。Windows：carquet 0.7.3 对比 Arrow C++ 24.0.0（2026-11-02），此后未重新测量。使用编解码器时，carquet 会自行对两个整数列进行字典编码，而此处 Arrow C++ 被设置为不这样做（参见基准测试方法）。</sub>

压缩读取会解码每一个值，而且在 Linux 和 macOS 上两个库链接的是同一份系统 lz4 / zstd，因此编解码器速度完全相同。最公平的对比是**同文件交叉读取**（两个库读取完全相同的文件）：carquet 在 M3 上比 Arrow C++ **快 1.7–2.6 倍**（比 polars 快 2.3–4.7 倍），在 Linux 上快 1.6–3.2 倍（比 polars 快 1.1–4.5 倍），在 Windows 虚拟机上快 1.04–1.30 倍，后者的冷读取受限于虚拟磁盘。

<details>
<summary><b>基准测试方法</b></summary>

<br/>

所有基准测试使用相同的数据（确定性 LCG 伪随机数生成器）、相同的行组、zstd 级别和页大小，取 11–51 次迭代的截尾中位数，在写入和读取阶段之间清空操作系统页缓存，并在各配置之间留有冷却时间。模式：3 列（INT64、DOUBLE、INT32）。对比对象为 Arrow C++ 底层 Parquet 读取器（绕过 Arrow Table 物化）、PyArrow、fastparquet、polars 的原生（Rust）读取器和写入器，以及 DuckDB 的原生（C++）读取器和写入器。

编码：carquet 以其默认设置写入，即不使用编解码器时为 PLAIN；使用编解码器时，DOUBLE 列采用 BYTE_STREAM_SPLIT，整数列则在对列块的抽样表明划算时采用字典编码（此处两个整数列均如此）；页校验和处于开启状态。Arrow C++、PyArrow 和 fastparquet 在不使用字典的情况下运行（在其能够写入时，double 列采用 BYTE_STREAM_SPLIT），与本基准测试的早期版本一致，因此它们的压缩文件比 carquet 的大；polars 和 DuckDB 自行选择编码，无论是否使用编解码器都会对两个整数列进行字典编码，这就是它们的未压缩文件比 carquet 的 PLAIN 文件小 45% 的原因。文件大小见各表。

页缓存按文件清空：Linux 上使用 `posix_fadvise(DONTNEED)`；macOS 和 Windows 上则以不经缓存的方式复制文件（`F_NOCACHE`、`FILE_FLAG_NO_BUFFERING`），再用副本替换原文件（`benchmark/bench_purge_win32.h`）。在 Windows 上，carquet 链接的是它自行构建的 zstd / lz4，而 Arrow C++ 链接的是 conda-forge 提供的版本，因此两者的编解码器速度可能略有差异。

**同文件交叉读取**基准测试是最公平的对比：两个库读取完全相同的 Parquet 文件（由其中一个写入，两者都读取）。这消除了页大小、编码选择和行组布局上的差异。

标有 \* 的**未压缩读取**使用 Carquet 的 **mmap 零拷贝路径**：对于 PLAIN 编码、未压缩、定长、required 的列，批量读取器直接返回指向内存映射文件的指针，没有 memcpy。Arrow 总是物化到自己的缓冲区中。**压缩读取数据是端到端读取吞吐量最具代表性的衡量指标。**

</details>

<details>
<summary><b>完整 x86 结果</b>（AMD EPYC 8124P，Linux）</summary>

<br/>

*Carquet 0.9.1，AMD EPYC 8124P（16 核 / 32 线程 @ 3.0GHz，Zen 4c，AVX-512），128GB 内存，Ubuntu 26.04，GCC 15.2，Arrow C++ 26.0.1，PyArrow 26.0.1，fastparquet 2026.11.0，polars 2.2.0，DuckDB 2.0.1，ZSTD 级别 1，文件位于 tmpfs，测量于 2026-12-10。*

#### 1000 万行 vs Arrow C++

<div align="center">

| 编解码器 | Carquet 写入 | Arrow C++ 写入 | 写入比 | Carquet 读取 | Arrow C++ 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 244ms | **5.16x** | **1.57ms** | 31.8ms | **20.3x**\* | 190.7MB |
| snappy | **45.3ms** | 394ms | **8.70x** | **14.2ms** | 52.3ms | **3.68x** | 94.9MB |
| zstd | **45.2ms** | 619ms | **13.7x** | **15.1ms** | 42.4ms | **2.80x** | 91.2MB |
| lz4 | **43.3ms** | 386ms | **8.91x** | **16.8ms** | 32.0ms | **1.91x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs Arrow C++

<div align="center">

| 编解码器 | Carquet 写入 | Arrow C++ 写入 | 写入比 | Carquet 读取 | Arrow C++ 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 24.1ms | **2.60x** | **0.22ms** | 3.25ms | **14.8x**\* | 19.1MB |
| snappy | **9.07ms** | 39.8ms | **4.39x** | **2.70ms** | 5.30ms | **1.96x** | 10.6MB |
| zstd | **10.2ms** | 61.8ms | **6.06x** | **2.93ms** | 4.36ms | **1.49x** | 9.74MB |
| lz4 | **8.88ms** | 39.0ms | **4.39x** | **2.79ms** | 4.13ms | **1.48x** | 10.6MB |

</div>

<br/>

#### 10 万行 vs Arrow C++

<div align="center">

| 编解码器 | Carquet 写入 | Arrow C++ 写入 | 写入比 | Carquet 读取 | Arrow C++ 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.34ms | **2.21x** | **0.04ms** | 1.54ms | **38.5x**\* | 1.91MB |
| snappy | **2.21ms** | 3.93ms | **1.78x** | **0.53ms** | 4.21ms | **7.94x** | 1.06MB |
| zstd | **2.62ms** | 6.13ms | **2.34x** | **0.53ms** | 2.86ms | **5.40x** | 0.97MB |
| lz4 | **2.27ms** | 3.83ms | **1.69x** | **0.90ms** | 1.94ms | **2.16x** | 1.06MB |

</div>

<br/>

#### 1000 万行 vs PyArrow

<div align="center">

| 编解码器 | Carquet 写入 | PyArrow 写入 | 写入比 | Carquet 读取 | PyArrow 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 276ms | **5.84x** | **1.57ms** | 39.7ms | **25.3x**\* | 190.7MB |
| snappy | **45.3ms** | 426ms | **9.42x** | **14.2ms** | 135ms | **9.50x** | 94.9MB |
| zstd | **45.2ms** | 649ms | **14.4x** | **15.1ms** | 129ms | **8.56x** | 91.2MB |
| lz4 | **43.3ms** | 415ms | **9.59x** | **16.8ms** | 54.8ms | **3.26x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs PyArrow

<div align="center">

| 编解码器 | Carquet 写入 | PyArrow 写入 | 写入比 | Carquet 读取 | PyArrow 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 28.2ms | **3.04x** | **0.22ms** | 4.28ms | **19.5x**\* | 19.1MB |
| snappy | **9.07ms** | 43.1ms | **4.75x** | **2.70ms** | 8.52ms | **3.16x** | 10.6MB |
| zstd | **10.2ms** | 65.4ms | **6.41x** | **2.93ms** | 7.24ms | **2.47x** | 9.74MB |
| lz4 | **8.88ms** | 41.9ms | **4.71x** | **2.79ms** | 5.03ms | **1.80x** | 10.6MB |

</div>

<br/>

#### 10 万行 vs PyArrow

<div align="center">

| 编解码器 | Carquet 写入 | PyArrow 写入 | 写入比 | Carquet 读取 | PyArrow 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.73ms | **2.58x** | **0.04ms** | 1.17ms | **29.2x**\* | 1.91MB |
| snappy | **2.21ms** | 4.24ms | **1.92x** | **0.53ms** | 2.35ms | **4.43x** | 1.06MB |
| zstd | **2.62ms** | 6.55ms | **2.50x** | **0.53ms** | 2.89ms | **5.45x** | 0.97MB |
| lz4 | **2.27ms** | 4.16ms | **1.83x** | **0.90ms** | 1.26ms | **1.40x** | 1.06MB |

</div>

<br/>

#### 1000 万行 vs fastparquet

<div align="center">

| 编解码器 | Carquet 写入 | fastparquet 写入 | 写入比 | Carquet 读取 | fastparquet 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 197ms | **4.16x** | **1.57ms** | 85.6ms | **54.5x**\* | 190.7MB |
| snappy | **45.3ms** | 393ms | **8.68x** | **14.2ms** | 167ms | **11.8x** | 94.9MB |
| zstd | **45.2ms** | 652ms | **14.4x** | **15.1ms** | 281ms | **18.6x** | 91.2MB |
| lz4 | **43.3ms** | 371ms | **8.58x** | **16.8ms** | 107ms | **6.37x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs fastparquet

<div align="center">

| 编解码器 | Carquet 写入 | fastparquet 写入 | 写入比 | Carquet 读取 | fastparquet 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 23.1ms | **2.49x** | **0.22ms** | 7.61ms | **34.6x**\* | 19.1MB |
| snappy | **9.07ms** | 42.6ms | **4.70x** | **2.70ms** | 17.1ms | **6.35x** | 10.6MB |
| zstd | **10.2ms** | 67.1ms | **6.58x** | **2.93ms** | 27.5ms | **9.39x** | 9.74MB |
| lz4 | **8.88ms** | 40.3ms | **4.54x** | **2.79ms** | 9.96ms | **3.57x** | 10.6MB |

</div>

<br/>

#### 10 万行 vs fastparquet

<div align="center">

| 编解码器 | Carquet 写入 | fastparquet 写入 | 写入比 | Carquet 读取 | fastparquet 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.46ms | **2.32x** | **0.04ms** | 1.22ms | **30.5x**\* | 1.91MB |
| snappy | **2.21ms** | 4.51ms | **2.04x** | **0.53ms** | 2.26ms | **4.26x** | 1.06MB |
| zstd | **2.62ms** | 7.03ms | **2.68x** | **0.53ms** | 3.17ms | **5.98x** | 0.97MB |
| lz4 | **2.27ms** | 4.57ms | **2.01x** | **0.90ms** | 1.59ms | **1.77x** | 1.06MB |

</div>

<br/>

#### 1000 万行 vs polars

<div align="center">

| 编解码器 | Carquet 写入 | polars 写入 | 写入比 | Carquet 读取 | polars 读取 | 读取比 | Carquet 大小 | polars 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **47.2ms** | 79.0ms | **1.67x** | **1.57ms** | 48.0ms | **30.6x**\* | 190.7MB | 105.1MB |
| snappy | **45.3ms** | 77.6ms | **1.71x** | **14.2ms** | 45.2ms | **3.18x** | 94.9MB | 103.8MB |
| zstd | **45.2ms** | 83.6ms | **1.85x** | **15.1ms** | 63.2ms | **4.18x** | 91.2MB | 98.1MB |
| lz4 | **43.3ms** | 82.5ms | **1.91x** | **16.8ms** | 45.1ms | **2.69x** | 95.0MB | 104.2MB |

</div>

<br/>

#### 100 万行 vs polars

<div align="center">

| 编解码器 | Carquet 写入 | polars 写入 | 写入比 | Carquet 读取 | polars 读取 | 读取比 | Carquet 大小 | polars 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **9.27ms** | 10.1ms | **1.09x** | **0.22ms** | 6.17ms | **28.0x**\* | 19.1MB | 12.6MB |
| snappy | **9.07ms** | 10.2ms | **1.12x** | **2.70ms** | 6.62ms | **2.45x** | 10.6MB | 11.5MB |
| zstd | **10.2ms** | 10.8ms | **1.06x** | **2.93ms** | 8.44ms | **2.88x** | 9.74MB | 10.1MB |
| lz4 | **8.88ms** | 10.5ms | **1.18x** | **2.79ms** | 6.92ms | **2.48x** | 10.6MB | 11.5MB |

</div>

<br/>

#### 10 万行 vs polars

<div align="center">

| 编解码器 | Carquet 写入 | polars 写入 | 写入比 | Carquet 读取 | polars 读取 | 读取比 | Carquet 大小 | polars 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.06ms** | 3.35ms | **3.16x** | **0.04ms** | 2.19ms | **54.8x**\* | 1.91MB | 1.26MB |
| snappy | **2.21ms** | 3.69ms | **1.67x** | **0.53ms** | 2.97ms | **5.60x** | 1.06MB | 1.15MB |
| zstd | **2.62ms** | 4.68ms | **1.79x** | **0.53ms** | 4.55ms | **8.58x** | 0.97MB | 1.01MB |
| lz4 | **2.27ms** | 3.72ms | **1.64x** | **0.90ms** | 3.00ms | **3.33x** | 1.06MB | 1.15MB |

</div>

<br/>

#### 1000 万行 vs DuckDB

<div align="center">

| 编解码器 | Carquet 写入 | DuckDB 写入 | 写入比 | Carquet 读取 | DuckDB 读取 | 读取比 | Carquet 大小 | DuckDB 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **47.2ms** | 340ms | **7.21x** | **1.57ms** | 38.3ms | **24.4x**\* | 190.7MB | 105.7MB |
| snappy | **45.3ms** | 302ms | **6.67x** | **14.2ms** | 44.2ms | **3.11x** | 94.9MB | 104.5MB |
| zstd | **45.2ms** | 320ms | **7.09x** | **15.1ms** | 51.2ms | **3.39x** | 91.2MB | 99.1MB |
| lz4 | **43.3ms** | 321ms | **7.41x** | **16.8ms** | 40.1ms | **2.39x** | 95.0MB | 104.9MB |

</div>

<br/>

#### 100 万行 vs DuckDB

<div align="center">

| 编解码器 | Carquet 写入 | DuckDB 写入 | 写入比 | Carquet 读取 | DuckDB 读取 | 读取比 | Carquet 大小 | DuckDB 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **9.27ms** | 39.0ms | **4.21x** | **0.22ms** | 7.33ms | **33.3x**\* | 19.1MB | 16.1MB |
| snappy | **9.07ms** | 37.2ms | **4.10x** | **2.70ms** | 7.31ms | **2.71x** | 10.6MB | 12.4MB |
| zstd | **10.2ms** | 41.9ms | **4.11x** | **2.93ms** | 10.9ms | **3.73x** | 9.74MB | 9.92MB |
| lz4 | **8.88ms** | 40.5ms | **4.56x** | **2.79ms** | 8.07ms | **2.89x** | 10.6MB | 12.3MB |

</div>

<br/>

#### 10 万行 vs DuckDB

<div align="center">

| 编解码器 | Carquet 写入 | DuckDB 写入 | 写入比 | Carquet 读取 | DuckDB 读取 | 读取比 | Carquet 大小 | DuckDB 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.06ms** | 3.91ms | **3.69x** | **0.04ms** | 4.62ms | **115.5x**\* | 1.91MB | 1.61MB |
| snappy | **2.21ms** | 5.39ms | **2.44x** | **0.53ms** | 7.46ms | **14.1x** | 1.06MB | 1.23MB |
| zstd | **2.62ms** | 6.78ms | **2.59x** | **0.53ms** | 8.72ms | **16.5x** | 0.97MB | 0.99MB |
| lz4 | **2.27ms** | 5.43ms | **2.39x** | **0.90ms** | 6.44ms | **7.16x** | 1.06MB | 1.23MB |

</div>

<br/>

#### 同文件交叉读取（1000 万行）

两个库读取**同一个** Parquet 文件，这是最公平的同等条件对比。

<div align="center">

| 编解码器 | 写入方 | Carquet 读取 | Arrow C++ 读取 | 比值 |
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

#### 同文件交叉读取 vs polars（1000 万行）

每个库分别读取 carquet 基准测试写入的文件，以及 polars 以其自身设置写入的文件。

<div align="center">

| 编解码器 | 写入方 | Carquet 读取 | polars 读取 | 比值 | 文件 |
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

\* 零拷贝 mmap 路径。fastparquet 通过 pandas 读取，且无法写入 BYTE_STREAM_SPLIT 或页校验和，因此其结果的可比性较低。

polars 使用其自己的 Rust Parquet 读取器和写入器（`use_pyarrow=False`，即其默认设置），DuckDB 使用其自己的 C++ 读取器和写入器（从内存表执行 `COPY ... TO`，`read_parquet` 的结果以 Arrow 表形式取回），采用相同的数据、行组大小和 zstd 级别，`lz4` 则使用 LZ4_RAW。polars 无法写入 BYTE_STREAM_SPLIT 或页校验和；两者都自行选择编码，无论是否使用编解码器，都会对 `id` 和 `category` 进行字典编码。不使用编解码器时 carquet 保持 PLAIN，以便这类文件可以直接从 mmap 读取：此时它写入 190.7 MB，而 polars 和 DuckDB 写入 105 MB，未压缩写入的耗时取决于经过文件系统的字节数。读取则由同文件交叉读取表进行公平对比。

</details>

<details>
<summary><b>完整 ARM 结果</b>（Apple M3，macOS）</summary>

<br/>

*Carquet 0.9.1，MacBook Air M3，16GB 内存，macOS 26.5，Arrow C++ 26.0.1，PyArrow 26.0.1，fastparquet 2026.9.0，polars 2.1.0，DuckDB 2.0.0，Arrow Rust 60.2.0，parquet-go 0.33.1，Parquet Java 1.17.1，Parquet.Net 6.1.0，ZSTD 级别 1，测量于 2026-12-12。原始报告：[`site/bench.json`](site/bench.json)。*

#### 1000 万行 vs Arrow C++

<div align="center">

| 编解码器 | Carquet 写入 | Arrow C++ 写入 | 写入比 | Carquet 读取 | Arrow C++ 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 114ms | **2.57x** | **0.25ms** | 13.9ms | **55.5x**\* | 190.7MB |
| snappy | **27.7ms** | 232ms | **8.37x** | **6.77ms** | 22.0ms | **3.25x** | 94.9MB |
| zstd | **28.7ms** | 328ms | **11.4x** | **7.13ms** | 26.0ms | **3.65x** | 91.2MB |
| lz4 | **28.3ms** | 242ms | **8.56x** | **6.91ms** | 17.2ms | **2.49x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs Arrow C++

<div align="center">

| 编解码器 | Carquet 写入 | Arrow C++ 写入 | 写入比 | Carquet 读取 | Arrow C++ 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 12.0ms | **2.25x** | **0.05ms** | 1.47ms | **29.4x**\* | 19.1MB |
| snappy | **3.98ms** | 24.4ms | **6.14x** | **0.85ms** | 2.31ms | **2.72x** | 9.77MB |
| zstd | **4.12ms** | 33.5ms | **8.12x** | **1.08ms** | 2.55ms | **2.36x** | 9.18MB |
| lz4 | **3.66ms** | 25.5ms | **6.96x** | **0.86ms** | 1.71ms | **1.99x** | 9.52MB |

</div>

<br/>

#### 10 万行 vs Arrow C++

<div align="center">

| 编解码器 | Carquet 写入 | Arrow C++ 写入 | 写入比 | Carquet 读取 | Arrow C++ 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 1.61ms | **2.27x** | **0.02ms** | 0.22ms | **11.0x**\* | 1.91MB |
| snappy | **0.44ms** | 2.60ms | **5.91x** | **0.15ms** | 0.90ms | **6.00x** | 0.98MB |
| zstd | **0.62ms** | 3.61ms | **5.82x** | **0.23ms** | 1.05ms | **4.57x** | 0.92MB |
| lz4 | **0.38ms** | 2.77ms | **7.29x** | **0.13ms** | 0.63ms | **4.85x** | 0.95MB |

</div>

<br/>

#### 1000 万行 vs PyArrow

<div align="center">

| 编解码器 | Carquet 写入 | PyArrow 写入 | 写入比 | Carquet 读取 | PyArrow 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 165ms | **3.71x** | **0.25ms** | 24.2ms | **96.8x**\* | 190.7MB |
| snappy | **27.7ms** | 269ms | **9.71x** | **6.77ms** | 36.2ms | **5.35x** | 94.9MB |
| zstd | **28.7ms** | 382ms | **13.3x** | **7.13ms** | 38.6ms | **5.42x** | 91.2MB |
| lz4 | **28.3ms** | 288ms | **10.2x** | **6.91ms** | 27.1ms | **3.92x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs PyArrow

<div align="center">

| 编解码器 | Carquet 写入 | PyArrow 写入 | 写入比 | Carquet 读取 | PyArrow 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 17.1ms | **3.21x** | **0.05ms** | 2.59ms | **51.8x**\* | 19.1MB |
| snappy | **3.98ms** | 28.0ms | **7.03x** | **0.85ms** | 3.47ms | **4.08x** | 9.77MB |
| zstd | **4.12ms** | 38.9ms | **9.43x** | **1.08ms** | 3.88ms | **3.59x** | 9.18MB |
| lz4 | **3.66ms** | 29.4ms | **8.04x** | **0.86ms** | 2.84ms | **3.30x** | 9.52MB |

</div>

<br/>

#### 10 万行 vs PyArrow

<div align="center">

| 编解码器 | Carquet 写入 | PyArrow 写入 | 写入比 | Carquet 读取 | PyArrow 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 2.04ms | **2.87x** | **0.02ms** | 0.25ms | **12.5x**\* | 1.91MB |
| snappy | **0.44ms** | 2.87ms | **6.52x** | **0.15ms** | 0.66ms | **4.40x** | 0.98MB |
| zstd | **0.62ms** | 4.09ms | **6.60x** | **0.23ms** | 0.72ms | **3.13x** | 0.92MB |
| lz4 | **0.38ms** | 3.08ms | **8.11x** | **0.13ms** | 0.43ms | **3.31x** | 0.95MB |

</div>

<br/>

#### 1000 万行 vs fastparquet

<div align="center">

| 编解码器 | Carquet 写入 | fastparquet 写入 | 写入比 | Carquet 读取 | fastparquet 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 64.3ms | **1.45x** | **0.25ms** | 44.9ms | **180x**\* | 190.7MB |
| snappy | **27.7ms** | 199ms | **7.18x** | **6.77ms** | 101ms | **14.8x** | 94.9MB |
| zstd | **28.7ms** | 318ms | **11.1x** | **7.13ms** | 186ms | **26.0x** | 91.2MB |
| lz4 | **28.3ms** | 237ms | **8.38x** | **6.91ms** | 53.0ms | **7.66x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs fastparquet

<div align="center">

| 编解码器 | Carquet 写入 | fastparquet 写入 | 写入比 | Carquet 读取 | fastparquet 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 7.64ms | **1.43x** | **0.05ms** | 2.93ms | **58.6x**\* | 19.1MB |
| snappy | **3.98ms** | 22.1ms | **5.57x** | **0.85ms** | 10.1ms | **11.8x** | 9.77MB |
| zstd | **4.12ms** | 33.6ms | **8.17x** | **1.08ms** | 18.1ms | **16.7x** | 9.18MB |
| lz4 | **3.66ms** | 21.7ms | **5.94x** | **0.86ms** | 5.08ms | **5.91x** | 9.52MB |

</div>

<br/>

#### 10 万行 vs fastparquet

<div align="center">

| 编解码器 | Carquet 写入 | fastparquet 写入 | 写入比 | Carquet 读取 | fastparquet 读取 | 读取比 | 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 1.04ms | **1.46x** | **0.02ms** | 0.54ms | **27.0x**\* | 1.91MB |
| snappy | **0.44ms** | 2.38ms | **5.41x** | **0.15ms** | 1.21ms | **8.07x** | 0.98MB |
| zstd | **0.62ms** | 3.47ms | **5.60x** | **0.23ms** | 2.08ms | **9.04x** | 0.92MB |
| lz4 | **0.38ms** | 2.30ms | **6.05x** | **0.13ms** | 0.73ms | **5.62x** | 0.95MB |

</div>

<br/>

#### 1000 万行 vs polars

<div align="center">

| 编解码器 | Carquet 写入 | polars 写入 | 写入比 | Carquet 读取 | polars 读取 | 读取比 | Carquet 大小 | polars 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 44.3ms | **36.1ms** | 0.82x | **0.25ms** | 23.5ms | **94.0x**\* | 190.7MB | 105.1MB |
| snappy | **27.7ms** | 36.0ms | **1.30x** | **6.77ms** | 26.7ms | **3.95x** | 94.9MB | 103.8MB |
| zstd | **28.7ms** | 45.6ms | **1.59x** | **7.13ms** | 37.5ms | **5.26x** | 91.2MB | 98.1MB |
| lz4 | **28.3ms** | 38.1ms | **1.35x** | **6.91ms** | 27.1ms | **3.92x** | 95.0MB | 104.2MB |

</div>

<br/>

#### 100 万行 vs polars

<div align="center">

| 编解码器 | Carquet 写入 | polars 写入 | 写入比 | Carquet 读取 | polars 读取 | 读取比 | Carquet 大小 | polars 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 5.33ms | **4.45ms** | 0.83x | **0.05ms** | 2.67ms | **53.4x**\* | 19.1MB | 12.6MB |
| snappy | **3.98ms** | 4.21ms | **1.06x** | **0.85ms** | 2.80ms | **3.29x** | 9.77MB | 11.5MB |
| zstd | **4.12ms** | 5.38ms | **1.31x** | **1.08ms** | 3.84ms | **3.56x** | 9.18MB | 10.1MB |
| lz4 | **3.66ms** | 4.42ms | **1.21x** | **0.86ms** | 2.80ms | **3.26x** | 9.52MB | 11.5MB |

</div>

<br/>

#### 10 万行 vs polars

<div align="center">

| 编解码器 | Carquet 写入 | polars 写入 | 写入比 | Carquet 读取 | polars 读取 | 读取比 | Carquet 大小 | polars 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 0.71ms | **0.68ms** | 0.96x | **0.02ms** | 0.32ms | **16.0x**\* | 1.91MB | 1.26MB |
| snappy | **0.44ms** | 0.88ms | **2.00x** | **0.15ms** | 0.44ms | **2.93x** | 0.98MB | 1.15MB |
| zstd | **0.62ms** | 1.03ms | **1.66x** | **0.23ms** | 1.07ms | **4.65x** | 0.92MB | 1.01MB |
| lz4 | **0.38ms** | 0.95ms | **2.50x** | **0.13ms** | 0.43ms | **3.31x** | 0.95MB | 1.15MB |

</div>

<br/>

#### 1000 万行 vs DuckDB

<div align="center">

| 编解码器 | Carquet 写入 | DuckDB 写入 | 写入比 | Carquet 读取 | DuckDB 读取 | 读取比 | Carquet 大小 | DuckDB 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 112ms | **2.52x** | **0.25ms** | 23.3ms | **93.2x**\* | 190.7MB | 105.7MB |
| snappy | **27.7ms** | 112ms | **4.02x** | **6.77ms** | 25.3ms | **3.74x** | 94.9MB | 104.5MB |
| zstd | **28.7ms** | 127ms | **4.41x** | **7.13ms** | 36.6ms | **5.14x** | 91.2MB | 99.1MB |
| lz4 | **28.3ms** | 116ms | **4.09x** | **6.91ms** | 25.4ms | **3.67x** | 95.0MB | 104.9MB |

</div>

<br/>

#### 100 万行 vs DuckDB

<div align="center">

| 编解码器 | Carquet 写入 | DuckDB 写入 | 写入比 | Carquet 读取 | DuckDB 读取 | 读取比 | Carquet 大小 | DuckDB 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 9.92ms | **1.86x** | **0.05ms** | 2.90ms | **58.0x**\* | 19.1MB | 16.1MB |
| snappy | **3.98ms** | 10.2ms | **2.55x** | **0.85ms** | 3.58ms | **4.21x** | 9.77MB | 12.3MB |
| zstd | **4.12ms** | 11.4ms | **2.77x** | **1.08ms** | 5.19ms | **4.81x** | 9.18MB | 9.92MB |
| lz4 | **3.66ms** | 10.7ms | **2.93x** | **0.86ms** | 3.11ms | **3.62x** | 9.52MB | 12.3MB |

</div>

<br/>

#### 10 万行 vs DuckDB

<div align="center">

| 编解码器 | Carquet 写入 | DuckDB 写入 | 写入比 | Carquet 读取 | DuckDB 读取 | 读取比 | Carquet 大小 | DuckDB 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 1.84ms | **2.59x** | **0.02ms** | 0.58ms | **29.0x**\* | 1.91MB | 1.61MB |
| snappy | **0.44ms** | 2.50ms | **5.68x** | **0.15ms** | 0.98ms | **6.53x** | 0.98MB | 1.23MB |
| zstd | **0.62ms** | 3.59ms | **5.79x** | **0.23ms** | 1.65ms | **7.17x** | 0.92MB | 0.99MB |
| lz4 | **0.38ms** | 2.83ms | **7.45x** | **0.13ms** | 0.72ms | **5.54x** | 0.95MB | 1.23MB |

</div>

<br/>

#### 1000 万行 vs Arrow Rust

<div align="center">

| 编解码器 | Carquet 写入 | Arrow Rust 写入 | 写入比 | Carquet 读取 | Arrow Rust 读取 | 读取比 | Carquet 大小 | Arrow Rust 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 134ms | **3.03x** | **0.25ms** | 21.8ms | **87.1x**\* | 190.7MB | 105.1MB |
| snappy | **27.7ms** | 148ms | **5.32x** | **6.77ms** | 26.1ms | **3.86x** | 94.9MB | 94.9MB |
| zstd | **28.7ms** | 167ms | **5.80x** | **7.13ms** | 30.4ms | **4.27x** | 91.2MB | 91.2MB |
| lz4 | **28.3ms** | 148ms | **5.22x** | **6.91ms** | 27.8ms | **4.03x** | 95.0MB | 94.9MB |

</div>

<br/>

#### 100 万行 vs Arrow Rust

<div align="center">

| 编解码器 | Carquet 写入 | Arrow Rust 写入 | 写入比 | Carquet 读取 | Arrow Rust 读取 | 读取比 | Carquet 大小 | Arrow Rust 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 19.3ms | **3.62x** | **0.05ms** | 1.80ms | **36.0x**\* | 19.1MB | 12.6MB |
| snappy | **3.98ms** | 22.5ms | **5.66x** | **0.85ms** | 3.76ms | **4.42x** | 9.77MB | 10.6MB |
| zstd | **4.12ms** | 27.1ms | **6.58x** | **1.08ms** | 4.63ms | **4.29x** | 9.18MB | 9.74MB |
| lz4 | **3.66ms** | 22.9ms | **6.26x** | **0.86ms** | 3.16ms | **3.67x** | 9.52MB | 10.6MB |

</div>

<br/>

#### 10 万行 vs Arrow Rust

<div align="center">

| 编解码器 | Carquet 写入 | Arrow Rust 写入 | 写入比 | Carquet 读取 | Arrow Rust 读取 | 读取比 | Carquet 大小 | Arrow Rust 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 2.18ms | **3.07x** | **0.02ms** | 0.18ms | **9.00x**\* | 1.91MB | 1.27MB |
| snappy | **0.44ms** | 2.50ms | **5.68x** | **0.15ms** | 0.38ms | **2.53x** | 0.98MB | 1.06MB |
| zstd | **0.62ms** | 2.80ms | **4.52x** | **0.23ms** | 0.47ms | **2.04x** | 0.92MB | 0.97MB |
| lz4 | **0.38ms** | 2.64ms | **6.95x** | **0.13ms** | 0.32ms | **2.46x** | 0.95MB | 1.06MB |

</div>

<br/>

#### 1000 万行 vs parquet-go

<div align="center">

| 编解码器 | Carquet 写入 | parquet-go 写入 | 写入比 | Carquet 读取 | parquet-go 读取 | 读取比 | Carquet 大小 | parquet-go 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 118ms | **2.66x** | **0.25ms** | 780ms | **3121x**\* | 190.7MB | 190.8MB |
| snappy | **27.7ms** | 363ms | **13.1x** | **6.77ms** | 835ms | **123x** | 94.9MB | 133.1MB |
| zstd | **28.7ms** | 374ms | **13.0x** | **7.13ms** | 844ms | **118x** | 91.2MB | 107.1MB |
| lz4 | **28.3ms** | 334ms | **11.8x** | **6.91ms** | 797ms | **115x** | 95.0MB | 129.4MB |

</div>

<br/>

#### 100 万行 vs parquet-go

<div align="center">

| 编解码器 | Carquet 写入 | parquet-go 写入 | 写入比 | Carquet 读取 | parquet-go 读取 | 读取比 | Carquet 大小 | parquet-go 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 11.3ms | **2.12x** | **0.05ms** | 81.4ms | **1627x**\* | 19.1MB | 19.1MB |
| snappy | **3.98ms** | 36.6ms | **9.19x** | **0.85ms** | 87.0ms | **102x** | 9.77MB | 13.3MB |
| zstd | **4.12ms** | 37.2ms | **9.02x** | **1.08ms** | 87.3ms | **80.8x** | 9.18MB | 10.7MB |
| lz4 | **3.66ms** | 33.0ms | **9.02x** | **0.86ms** | 83.3ms | **96.9x** | 9.52MB | 13.0MB |

</div>

<br/>

#### 10 万行 vs parquet-go

<div align="center">

| 编解码器 | Carquet 写入 | parquet-go 写入 | 写入比 | Carquet 读取 | parquet-go 读取 | 读取比 | Carquet 大小 | parquet-go 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 1.50ms | **2.11x** | **0.02ms** | 11.2ms | **560x**\* | 1.91MB | 1.91MB |
| snappy | **0.44ms** | 3.80ms | **8.64x** | **0.15ms** | 11.7ms | **77.9x** | 0.98MB | 1.33MB |
| zstd | **0.62ms** | 3.95ms | **6.37x** | **0.23ms** | 11.9ms | **51.8x** | 0.92MB | 1.07MB |
| lz4 | **0.38ms** | 3.46ms | **9.11x** | **0.13ms** | 11.6ms | **88.9x** | 0.95MB | 1.30MB |

</div>

<br/>

#### 1000 万行 vs Parquet Java

<div align="center">

| 编解码器 | Carquet 写入 | Parquet Java 写入 | 写入比 | Carquet 读取 | Parquet Java 读取 | 读取比 | Carquet 大小 | Parquet Java 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 914ms | **20.6x** | **0.25ms** | 612ms | **2449x**\* | 190.7MB | 104.1MB |
| snappy | **27.7ms** | 1107ms | **40.0x** | **6.77ms** | 624ms | **92.2x** | 94.9MB | 94.5MB |
| zstd | **28.7ms** | 1150ms | **40.1x** | **7.13ms** | 623ms | **87.4x** | 91.2MB | 92.4MB |
| lz4 | **28.3ms** | 1094ms | **38.6x** | **6.91ms** | 628ms | **90.8x** | 95.0MB | 94.4MB |

</div>

<br/>

#### 100 万行 vs Parquet Java

<div align="center">

| 编解码器 | Carquet 写入 | Parquet Java 写入 | 写入比 | Carquet 读取 | Parquet Java 读取 | 读取比 | Carquet 大小 | Parquet Java 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 112ms | **21.0x** | **0.05ms** | 61.6ms | **1231x**\* | 19.1MB | 11.7MB |
| snappy | **3.98ms** | 126ms | **31.8x** | **0.85ms** | 69.4ms | **81.6x** | 9.77MB | 10.1MB |
| zstd | **4.12ms** | 127ms | **30.9x** | **1.08ms** | 68.7ms | **63.6x** | 9.18MB | 9.56MB |
| lz4 | **3.66ms** | 121ms | **33.2x** | **0.86ms** | 66.8ms | **77.6x** | 9.52MB | 10.1MB |

</div>

<br/>

#### 10 万行 vs Parquet Java

<div align="center">

| 编解码器 | Carquet 写入 | Parquet Java 写入 | 写入比 | Carquet 读取 | Parquet Java 读取 | 读取比 | Carquet 大小 | Parquet Java 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 12.4ms | **17.4x** | **0.02ms** | 7.68ms | **384x**\* | 1.91MB | 1.26MB |
| snappy | **0.44ms** | 15.8ms | **36.0x** | **0.15ms** | 9.18ms | **61.2x** | 0.98MB | 1.06MB |
| zstd | **0.62ms** | 14.8ms | **23.8x** | **0.23ms** | 9.76ms | **42.4x** | 0.92MB | 0.98MB |
| lz4 | **0.38ms** | 14.2ms | **37.5x** | **0.13ms** | 10.7ms | **82.1x** | 0.95MB | 1.06MB |

</div>

<br/>

#### 1000 万行 vs Parquet.Net

<div align="center">

| 编解码器 | Carquet 写入 | Parquet.Net 写入 | 写入比 | Carquet 读取 | Parquet.Net 读取 | 读取比 | Carquet 大小 | Parquet.Net 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 57.1ms | **1.29x** | **0.25ms** | 25.0ms | **100.0x**\* | 190.7MB | 190.7MB |
| snappy | **27.7ms** | 192ms | **6.93x** | **6.77ms** | 101ms | **14.9x** | 94.9MB | 134.2MB |
| zstd | **28.7ms** | 328ms | **11.4x** | **7.13ms** | 179ms | **25.1x** | 91.2MB | 102.5MB |
| lz4 | **28.3ms** | 227ms | **8.01x** | **6.91ms** | 69.5ms | **10.1x** | 95.0MB | 132.2MB |

</div>

<br/>

#### 100 万行 vs Parquet.Net

<div align="center">

| 编解码器 | Carquet 写入 | Parquet.Net 写入 | 写入比 | Carquet 读取 | Parquet.Net 读取 | 读取比 | Carquet 大小 | Parquet.Net 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 6.38ms | **1.20x** | **0.05ms** | 2.11ms | **42.2x**\* | 19.1MB | 19.1MB |
| snappy | **3.98ms** | 23.9ms | **5.99x** | **0.85ms** | 10.7ms | **12.6x** | 9.77MB | 13.4MB |
| zstd | **4.12ms** | 34.3ms | **8.32x** | **1.08ms** | 26.2ms | **24.3x** | 9.18MB | 10.3MB |
| lz4 | **3.66ms** | 22.8ms | **6.22x** | **0.86ms** | 7.35ms | **8.55x** | 9.52MB | 13.2MB |

</div>

<br/>

#### 10 万行 vs Parquet.Net

<div align="center">

| 编解码器 | Carquet 写入 | Parquet.Net 写入 | 写入比 | Carquet 读取 | Parquet.Net 读取 | 读取比 | Carquet 大小 | Parquet.Net 大小 |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 0.87ms | **1.23x** | **0.02ms** | 0.34ms | **17.0x**\* | 1.91MB | 1.91MB |
| snappy | **0.44ms** | 2.55ms | **5.80x** | **0.15ms** | 1.56ms | **10.4x** | 0.98MB | 1.34MB |
| zstd | **0.62ms** | 6.44ms | **10.4x** | **0.23ms** | 3.01ms | **13.1x** | 0.92MB | 1.03MB |
| lz4 | **0.38ms** | 2.46ms | **6.47x** | **0.13ms** | 1.01ms | **7.77x** | 0.95MB | 1.32MB |

</div>

<br/>

#### 同文件交叉读取（1000 万行）

两个库读取**同一个** Parquet 文件，这是最公平的同等条件对比。

<div align="center">

| 编解码器 | 写入方 | Carquet 读取 | Arrow C++ 读取 | 比值 |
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

#### 同文件交叉读取 vs polars（1000 万行）

每个库分别读取 carquet 基准测试写入的文件，以及 polars 以其自身设置写入的文件。

<div align="center">

| 编解码器 | 写入方 | Carquet 读取 | polars 读取 | 比值 | 文件 |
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

\* 零拷贝 mmap 路径。fastparquet 通过 pandas 读取，且无法写入 BYTE_STREAM_SPLIT 或页校验和，因此其结果的可比性较低。

polars 使用其自己的 Rust Parquet 读取器和写入器（`use_pyarrow=False`，即其默认设置），DuckDB 使用其自己的 C++ 读取器和写入器（从内存表执行 `COPY ... TO`，`read_parquet` 的结果以 Arrow 表形式取回），采用相同的数据、行组大小和 zstd 级别，`lz4` 则使用 LZ4_RAW。polars 无法写入 BYTE_STREAM_SPLIT 或页校验和；两者都自行选择编码，无论是否使用编解码器，都会对 `id` 和 `category` 进行字典编码。不使用编解码器时 carquet 保持 PLAIN，以便这类文件可以直接从 mmap 读取：此时它写入 190.7 MB，而 polars 和 DuckDB 写入 105 MB，未压缩写入的耗时取决于经过文件系统的字节数。读取则由同文件交叉读取表进行公平对比。

</details>

<details>
<summary><b>完整 Windows 结果</b>（Intel Haswell 虚拟机，MSVC）</summary>

<br/>

*Carquet 0.7.3 使用 MSVC 19.44 构建（x64 Release，OpenMP），OpenStack 虚拟机，4 个 vCPU（Intel Haswell，3.1 GHz），14.6GB 内存，虚拟 SAS 磁盘，Windows Server 2025，Arrow C++ 24.0.0（conda-forge），ZSTD 级别 1，测量于 2026-11-02。冷读取需要访问虚拟磁盘，这缩小了读取比；写入和零拷贝路径则受 CPU 限制。*

#### 1000 万行 vs Arrow C++

<div align="center">

| 编解码器 | Carquet 写入 | Arrow C++ 写入 | 写入比 | Carquet 读取 | Arrow C++ 读取 | 读取比 | 大小 |
|-------|--------------|-----------------|---------|-------------|----------------|---------|------|
| none | **182ms** | 382ms | **2.10x** | **2.04ms** | 126.5ms | **62.0x**\* | 190.7MB |
| snappy | **175ms** | 594ms | **3.39x** | **115.6ms** | 134.9ms | **1.17x** | 125.1MB |
| zstd | **242ms** | 927ms | **3.83x** | **140.7ms** | 159.2ms | **1.13x** | 95.3MB |
| lz4 | **178ms** | 527ms | **2.96x** | **95.5ms** | 99.9ms | **1.05x** | 122.9MB |

</div>

<br/>

#### 100 万行 vs Arrow C++

<div align="center">

| 编解码器 | Carquet 写入 | Arrow C++ 写入 | 写入比 | Carquet 读取 | Arrow C++ 读取 | 读取比 |
|-------|--------------|-----------------|---------|-------------|----------------|---------|
| none | **15.6ms** | 37.6ms | **2.41x** | **0.44ms** | 13.72ms | **31.2x**\* |
| snappy | **25.4ms** | 61.2ms | **2.41x** | **14.01ms** | 16.31ms | **1.16x** |
| zstd | **30.4ms** | 94.3ms | **3.10x** | **17.09ms** | 18.38ms | **1.08x** |
| lz4 | **26.4ms** | 53.8ms | **2.04x** | 13.07ms | **12.89ms** | 0.99x |

</div>

<br/>

#### 10 万行 vs Arrow C++

<div align="center">

| 编解码器 | Carquet 写入 | Arrow C++ 写入 | 写入比 | Carquet 读取 | Arrow C++ 读取 | 读取比 |
|-------|--------------|-----------------|---------|-------------|----------------|---------|
| none | **3.53ms** | 3.95ms | **1.12x** | **0.16ms** | 2.13ms | **13.3x**\* |
| snappy | **5.60ms** | 6.23ms | **1.11x** | **2.79ms** | 3.92ms | **1.41x** |
| zstd | **7.11ms** | 9.79ms | **1.38x** | **2.86ms** | 4.36ms | **1.52x** |
| lz4 | **5.75ms** | 5.82ms | **1.01x** | 2.22ms | **2.15ms** | 0.97x |

</div>

<br/>

#### 同文件交叉读取（1000 万行）

<div align="center">

| 编解码器 | 写入方 | Carquet 读取 | Arrow C++ 读取 | 比值 |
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

\* 零拷贝 mmap 路径

</details>

<details>
<summary><b>自行运行基准测试</b></summary>

<br/>

```bash
make benchmark                                    # Release build of the benchmark programs into build/
./build/benchmark_carquet                         # carquet alone
python3 benchmark/run_benchmark.py --skip-xlarge  # full comparison with PyArrow (+ Arrow C++ if built)
```

<div align="center">

| `run_benchmark.py` 标志 / 变量 | 作用 |
|---|---|
| `--quick` | 只运行 1000 万行的配置（即图表所展示的） |
| `--skip-xlarge` | 跳过 1 亿行的配置（每种编解码器约 2 GB，耗时 30 分钟以上） |
| `--fastparquet` | 同时对比 fastparquet（`pip install fastparquet pandas`） |
| `--polars` | 同时对比 polars 自己的 Rust Parquet 读取器 / 写入器（`pip install polars`） |
| `--duckdb` | 同时对比 DuckDB 自己的 C++ Parquet 读取器 / 写入器（`pip install duckdb pyarrow`） |
| `--no-pyarrow` / `--no-arrow-cpp` | 跳过 PyArrow / Arrow C++ |
| `--iterations N` | 固定迭代次数（默认：自动，11–51） |
| `--build-dir DIR` / `--temp-dir DIR` | 可执行文件所在目录 / 测试文件写入目录 |
| `CARQUET_BENCH_ZSTD_LEVEL=3` | ZSTD 级别（默认 1） |
| `CARQUET_BENCH_PHASE=write` | 仅适用于 `benchmark_carquet`：只对一个阶段计时（`write`、`read`、`read_nommap`），其余阶段只运行一次（用于性能剖析） |

</div>

务必对 **Release** 构建进行基准测试：`make benchmark` 会把 `build/` 重新配置为 Release；残留的 Debug `build/` 会让 carquet 看起来慢好几倍。`make native` + `-DCARQUET_BUILD_BENCHMARKS=ON` 可得到针对本机调优的数据。

fastparquet 使用相同的数据、行组大小、无字典和 zstd 级别，`lz4` 则使用 LZ4_RAW。它无法写入 BYTE_STREAM_SPLIT 或页校验和，并且通过 pandas 读取，因此其结果的可比性不如 Arrow。

polars 使用其原生读取器和写入器运行（不经过 PyArrow），采用相同的数据、行组大小和 zstd 级别，`lz4` 则使用 LZ4_RAW。它无法写入 BYTE_STREAM_SPLIT 或页校验和，并且会自行决定是否使用字典编码（没有开关），这使得其文件在这组数据上更小。

Arrow C++ 对比需要单独的目标（系统中能找到 Arrow C++，或用 `CARQUET_ARROW_CPP_ROOT` 指定其位置）：

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCARQUET_NATIVE_ARCH=ON \
  -DCARQUET_BUILD_BENCHMARKS=ON -DCARQUET_BUILD_ARROW_CPP_BENCHMARK=ON \
  [-DCARQUET_ARROW_CPP_ROOT=/path/to/arrow-prefix]
cmake --build build -j
```

它使用底层 `parquet::ParquetFileReader` API（不做 Arrow Table 物化），并采用并行行组读取器。

在 Windows 上（Developer PowerShell for VS），Arrow C++ 可以来自 conda-forge（`micromamba create -p C:\arrow -c conda-forge libarrow libparquet`）；运行基准测试时其 DLL 必须位于 `PATH` 中：

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCARQUET_BUILD_BENCHMARKS=ON `
  -DCARQUET_BUILD_ARROW_CPP_BENCHMARK=ON -DCARQUET_ARROW_CPP_ROOT=C:/arrow/Library
cmake --build build
$env:PATH = "C:\arrow\Library\bin;$env:PATH"
python benchmark\run_benchmark.py --build-dir build --skip-xlarge --no-pyarrow
```

请将构建目录和 `--temp-dir` 目录排除在杀毒软件实时扫描之外：Windows Defender 会扫描基准测试写入的每一个文件。

README 中的图表根据运行后留在 `benchmark/` 中的 JSON 绘制，分为浅色和深色两个版本，GitHub 会根据读者的主题选择：

```bash
python3 benchmark/plot_readme_chart.py benchmark/bench_<version>_<os>_<arch>_<date>.json   # writes res/img/bench_10m_m3_{light,dark}.png (--name bench_10m_linux for the Linux figure)
```

</details>

<br/>

---

<!-- ────────────────────────────  速览  ──────────────────────────── -->

## 三十秒上手 carquet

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

> **carquet 的定位。** 当你需要 Arrow 的生态系统（计算内核、数据集、Flight、加密）时，Arrow 仍然是正确的选择。carquet 面向那些只需要快速、正确地读写 Parquet 的 C 和 C++ 程序、嵌入式系统和语言运行时。

<br/>

---

<!-- ────────────────────────────  安装  ──────────────────────────── -->

## 安装

本节安装的是 **C 库、其头文件以及 `carquet` CLI**。Python 用户请使用单独的 [Python API](#python-api)（`pip install carquet`）。

**环境要求：** C11 编译器（GCC 4.9+、Clang 3.4+、MSVC 2015+）以及 CMake 3.16+（或 [xmake](#使用-xmake-从源码构建)）。zstd、zlib、lz4 和 brotli 若系统中已有则直接使用，否则自动获取。OpenMP 可选（用于并行读取和写入）。

<br/>

### 使用 `make` 从源码构建

最简单的方式。`make` 是一层薄封装，会以正确的标志调用 CMake，无需其他任何配置：

```bash
git clone https://github.com/Vitruves/carquet.git && cd carquet
make                  # optimized Release build into build/
sudo make install     # library, headers, CLI, pkg-config and CMake package files
```

之后使用 `-lcarquet`、`pkg-config --cflags --libs carquet` 链接，或在 CMake 中使用 `find_package(carquet)`。

<br/>

### 使用 `xmake` 从源码构建

[xmake](https://xmake.io) 无需预先安装其他任何东西：它会下载固定版本的 zstd 1.5.6、zlib 1.4、lz4 1.10.0 和 brotli 1.1.0 并静态链接，因此 `carquet` CLI 没有任何运行时依赖。

```bash
git clone https://github.com/Vitruves/carquet.git && cd carquet
xmake                         # Release static library + CLI into build/<plat>/<arch>/release/
xmake install -o /usr/local   # headers, library and CLI (sudo if the prefix needs it)
```

静态安装只包含 `libcarquet.a`，因此需要自行链接编解码器（`-lcarquet -lzstd -lz -llz4`，若未使用 `--brotli=n` 构建，还需 `-lbrotlienc -lbrotlidec -lbrotlicommon`）。若改用 `xmake f --shared=y` 配置，则会得到一个内置编解码器的自包含共享库。

<br/>

### 在你的 CMake 项目中使用

```cmake
include(FetchContent)
FetchContent_Declare(carquet GIT_REPOSITORY https://github.com/Vitruves/carquet.git GIT_TAG main)
FetchContent_MakeAvailable(carquet)
target_link_libraries(myapp PRIVATE carquet)
```

或者在 `make install` 之后：`find_package(carquet REQUIRED)` 并链接 `carquet::carquet`。

<br/>

---

<!-- ────────────────────────────  构建配置  ──────────────────────────── -->

## 构建配置

### `make` 目标

每个目标都会配置 `build/` 并并行构建。`make help` 会打印此列表。每个目标都有对应的 [xmake 等价命令](#xmake)。

<div align="center">

| 命令 | 构建类型 | 你将得到 |
|---|---|---|
| `make` / `make release` | Release | 静态库 + `carquet` CLI（默认） |
| `make native` | Release | 同上，但使用 `-march=native` 针对本机 CPU 调优（生成的二进制无法在较旧的 CPU 上运行） |
| `make shared` | Release | 共享库（`.so` / `.dylib` / `.dll`）而非静态库 |
| `make benchmark` | Release | 基准测试程序（`benchmark_carquet`、性能分析目标） |
| `make debug` | Debug | 带断言、无优化的库 + CLI |
| `make test` | Debug | 测试套件，构建后用 `ctest` 运行 |
| `make dev` | Debug | 全部内容：测试、示例、基准测试、互操作程序 |
| `make fuzz` | Debug | libFuzzer 目标（请使用 Clang 工具链） |
| `make install` | Release | 构建 `release`，然后安装到 `PREFIX` |
| `make clean` | | 删除构建目录 |

</div>

<div align="center">

| 变量 | 默认值 | 示例 |
|---|---|---|
| `PREFIX` | CMake 默认值（Unix 上为 `/usr/local`） | `make install PREFIX=$HOME/.local` |
| `BUILD` | `build` | `make test BUILD=build-debug`（并存多个配置） |
| `JOBS` | CPU 核心数 | `make JOBS=4` |
| `CMAKE` | `cmake` | `make CMAKE=/opt/cmake/bin/cmake` |

</div>

默认情况下所有目标共用 `build/`，因此在 `make benchmark` 之后运行 `make test` 会把它重新配置为 Debug。使用 `BUILD=` 可将 Release 和 Debug 构建树分开。

<br/>

### CMake 选项

对于 `make` 目标未覆盖的情况，请直接调用 CMake，并以 `-DOPTION=ON|OFF` 传入选项：

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCARQUET_BUILD_SHARED=ON -DCARQUET_ENABLE_BROTLI=OFF
cmake --build build -j
sudo cmake --install build --prefix /usr/local
```

<div align="center">

| 构建内容 | 默认值 | |
|---|:---:|---|
| `CARQUET_BUILD_CLI` | ON | `carquet` 命令行工具 |
| `CARQUET_BUILD_SHARED` | OFF | 共享库而非静态库 |
| `CARQUET_BUILD_DEV` | OFF | 一次性开启测试、示例、基准测试和互操作 |
| `CARQUET_BUILD_TESTS` | = DEV | 测试套件（`ctest`） |
| `CARQUET_BUILD_EXAMPLES` | = DEV | [`examples/`](examples/) 中的程序 |
| `CARQUET_BUILD_BENCHMARKS` | = DEV | 基准测试和性能分析程序 |
| `CARQUET_BUILD_ARROW_CPP_BENCHMARK` | OFF | Arrow C++ 对比基准测试（需要 Arrow C++） |
| `CARQUET_BUILD_INTEROP` | = DEV | C / Python 往返测试程序 |
| `CARQUET_BUILD_FUZZ` | OFF | 模糊测试目标 |
| `CARQUET_BUILD_DOCS` | OFF | `docs` 目标，将 Doxygen HTML 输出到 `build/docs/html/` |

| 依赖 | 默认值 | |
|---|:---:|---|
| `CARQUET_ENABLE_BROTLI` | ON | BROTLI 编解码器；OFF 则去掉 libbrotli 依赖 |
| `CARQUET_BUNDLE_DEPS` | OFF | 始终获取并静态打包 zstd / zlib / lz4 / brotli（可移植的发布产物、Python wheel） |
| `CARQUET_ZSTD_TARGET`、`_ZLIB_`、`_LZ4_`、`_BROTLI_TARGET` | 空 | 链接已有的 CMake 目标，而不是查找或获取（见下文） |
| `CARQUET_ARROW_CPP_ROOT` | 空 | 对比基准测试所用的 Arrow C++ 安装前缀 |
| `CMAKE_DISABLE_FIND_PACKAGE_OpenMP` | OFF | ON 则不使用 OpenMP 构建（运行时不需要 `libgomp` / `vcomp140.dll`） |

| CPU | 默认值 | |
|---|:---:|---|
| `CARQUET_NATIVE_ARCH` | OFF | `-march=native`；最快，但二进制仅限本机运行 |
| `CARQUET_ENABLE_SSE`、`_AVX`、`_AVX2`、`_AVX512` | ON | x86 SIMD 内核，运行时根据 CPU 支持情况选择 |
| `CARQUET_ENABLE_NEON` | ON | ARM NEON 内核 |
| `CARQUET_ENABLE_SVE` | OFF | ARM SVE 内核（实验性） |
| `CARQUET_MSVC_HARDENING` | ON | MSVC：`/guard:cf` 和 `/CETCOMPAT` |

</div>

SIMD 内核会被编译进库并在运行时选择，同时提供标量回退实现，因此默认构建可在其架构的任意 CPU 上运行。只有 `CARQUET_NATIVE_ARCH` 会把二进制绑定到构建机器。

<br/>

### xmake

`xmake.lua` 是 CMake 的完整替代方案，选项和默认值相同。先用 `xmake f` 配置一次，然后用 `xmake` 构建；配置会被记住，直到下一次 `xmake f`。

<div align="center">

| `make` 目标 | xmake 等价命令 |
|---|---|
| `make` | `xmake` |
| `make native` | `xmake f --native_arch=y && xmake` |
| `make shared` | `xmake f --shared=y && xmake` |
| `make benchmark` | `xmake f --benchmarks=y && xmake` |
| `make debug` | `xmake f -m debug && xmake` |
| `make test` | `xmake f -m debug --tests=y && xmake && xmake test` |
| `make dev` | `xmake f -m debug --dev=y && xmake` |
| `make fuzz` | `xmake f -m debug --fuzz=y --toolchain=clang && xmake` |
| `make clean` | `xmake clean`（或 `xmake f -c` 同时重置配置） |
| `cmake --build build --target docs` | `xmake docs`（无需配置标志） |

</div>

选项与 CMake 的一一对应，去掉 `CARQUET_` 前缀并改为小写，写作 `--option=y|n`。可以自由组合：`xmake f -m release --shared=y --brotli=n --avx512=n`。

<div align="center">

| xmake 选项 | 默认值 | 说明 |
|--------------|---------|-------------|
| `--dev` | n | 构建测试、示例、基准测试和互操作 |
| `--tests` / `--examples` / `--benchmarks` / `--interop` | n | 单独构建某一组 |
| `--arrow_cpp_benchmark` | n | Arrow C++ 对比基准测试（若可用，使用 xmake 仓库中的 Arrow） |
| `--cli` | y | 构建 `carquet` CLI 工具 |
| `--shared` | n | 构建共享库而非静态库 |
| `--openmp` | y | OpenMP 并行列读取（不可用时自动禁用） |
| `--native_arch` | n | `-march=native` 以获得最高性能（仅限本机运行的二进制） |
| `--sse` / `--avx` / `--avx2` / `--avx512` / `--neon` | y | SIMD 指令集（自动检测） |
| `--sve` | n | ARM SVE（实验性） |
| `--brotli` | y | BROTLI 编解码器（来自 xmake 仓库的 libbrotli） |
| `--fuzz` | n | 构建模糊测试目标（使用 `--toolchain=clang`）；然后可用 `--fuzz_engine=libFuzzer\|AFL`、`--fuzz_sanitizers=y\|n` |

</div>

<details>
<summary><b>Windows</b>（MSVC、clang-cl、MinGW-w64）</summary>

<br/>

支持 MSVC（x64 和 Win32）、clang-cl 和 MinGW-w64 GCC，静态或共享均可。`CMakePresets.json` 提供了 `msvc`、`msvc-shared`、`clang-cl` 和 `mingw` 预设：

```powershell
# from a Developer PowerShell for VS (or with MinGW-w64 gcc + ninja on PATH for "mingw")
cmake --preset msvc
cmake --build --preset msvc
ctest --preset msvc
```

- 手动配置时，除了 C 编译器，还要设置 C++ 编译器（例如 `CC=clang-cl CXX=clang-cl`）：获取的 zstd 项目会启用 C++，否则 CMake 会选中不匹配的编译器驱动。
- 使用 `-DCARQUET_BUILD_SHARED=ON` 时会得到 `carquet.dll` 以及 `carquet.lib` 导入库（MinGW 下为 `libcarquet.dll` / `libcarquet.dll.a`）。使用方必须定义 `CARQUET_BUILD_SHARED`；`find_package(carquet)` 和 `carquet.pc` 会自动添加。请将 DLL 放在可执行文件旁边或 `PATH` 中。
- carquet 交给你的内存（例如 `carquet_writer_get_buffer()` 的输出）请用 `carquet_free()` 而非 `free()` 释放。DLL 和你的程序可能使用不同的 C 运行时堆（Debug 与 Release CRT、`/MT`、MinGW 与 MSVC）。
- 文件路径可以是 UTF-8（非 ASCII 文件名可用）。`carquet` CLI 接受 Unicode 参数，并向控制台输出 UTF-8。
- 启用 OpenMP 的 MinGW 构建在运行时需要 `libgomp-1.dll` 和 `libwinpthread-1.dll`。MSVC 构建需要 `vcomp140.dll`（来自 Visual C++ Redistributable）。传入 `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON` 可得到没有该依赖的构建。
- Windows Defender 的机器学习启发式检测可能会将 `test_encoding_roundtrip.exe` 和 `test_fuzz_regressions.exe` 误判为 `Trojan:Win64/CobaltStrike.RDH!MTB` 并隔离（这是对其内嵌二进制测试数据的误报；ctest 随后会将它们报告为 "Not Run"）。将构建目录排除在扫描之外即可运行完整测试套件。

</details>

<details>
<summary><b>使用你自己的 zstd / zlib / lz4 / brotli</b>（将 carquet 嵌入更大的 CMake 项目）</summary>

<br/>

当 carquet 通过 `add_subdirectory()` 或 `FetchContent` 引入时，它按以下顺序解析每个压缩库：

1. 由 `CARQUET_ZSTD_TARGET`、`CARQUET_ZLIB_TARGET`、`CARQUET_LZ4_TARGET` 或 `CARQUET_BROTLI_TARGET` 指定的目标（若已设置）。
2. 系统已安装的副本（`CARQUET_BUNDLE_DEPS` 为 ON 时跳过）。
3. 它自行获取并构建的副本。如果你的项目已经以常用目标名（`libzstd_static`、`zlibstatic`、`lz4_static`）构建了该库，carquet 会复用该目标，而不是再获取一份。

因此，自带这些库且系统中没有副本的项目无需任何配置。若要显式选择，请指定目标名：

```cmake
set(CARQUET_ZLIB_TARGET zlibstatic)
add_subdirectory(carquet)
```

指定的目标会原样链接，不做查找也不获取；如果给出的名字不是一个目标，则会产生配置错误，而不是静默回退。该目标可以是导入的或在源码树内构建的、静态的或共享的，并且必须以使用要求（usage requirement）的形式携带其头文件目录。

</details>

<details>
<summary><b>测试、Sanitizer 与 API 文档</b></summary>

<br/>

```bash
make test                                    # Debug build + ctest
make dev && ctest --test-dir build           # everything, including examples and interop programs
cmake -B build -DCARQUET_BUILD_DOCS=ON && cmake --build build --target docs   # Doxygen → build/docs/html/
```

[CONTRIBUTING.md](CONTRIBUTING.md) 描述了每个 Pull Request 必须通过的检查关卡（测试、Sanitizer、模糊测试、互操作、基准测试）。

</details>

<a id="ai-coding-agents"></a>

<details>
<summary><b>AI 编程助手</b>（为 Claude Code 和 Codex 准备的现成技能）</summary>

<br/>

[`.agents/skills/carquet/`](.agents/skills/carquet/) 是一个 [Agent Skill](https://agentskills.io)，用于教会编程助手如何将 carquet 集成到你的项目中：构建接线（CMake、FetchContent、pkg-config、xmake）、何种任务用何种 API、完整的示例配方、层级 / 空值位图 / 生命周期规则、类型映射以及常见陷阱及其修复方法。把它复制或链接到你的仓库中，助手会自动识别并使用：

```bash
mkdir -p .claude/skills && cp -r path/to/carquet/.agents/skills/carquet .claude/skills/   # Claude Code
mkdir -p .agents/skills && cp -r path/to/carquet/.agents/skills/carquet .agents/skills/   # Codex CLI
ln -s ../../third_party/carquet/.agents/skills/carquet .claude/skills/carquet               # vendored: stays in sync
```

这些文件同样可以作为个人技能使用（`~/.claude/skills/`、`~/.codex/skills/`）。

</details>

<br/>

---

<!-- ────────────────────────────  C API  ──────────────────────────── -->

## C API

下面是一个写入示例和一个读取示例；其余内容见 [`docs/` 中的手册](docs/README.md)。

<br/>

### 写入 Parquet 文件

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

### 读取 Parquet 文件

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

### 更多示例

平面读写之外的所有内容都在手册中；每一页都链接到一个可运行的示例：

<div align="center">

| 你想要… | 参见 |
|---|---|
| 可空列、行组、缓冲区输出 | [`docs/writing.md`](docs/writing.md) |
| 列表、映射、组、定义/重复层级 | [`docs/nested-data.md`](docs/nested-data.md) |
| 列投影、统计信息、元数据检视 | [`docs/reading.md`](docs/reading.md) |
| 谓词下推、页级过滤 | [`docs/reading.md`](docs/reading.md) |
| 向现有文件追加行组 | [`docs/writing.md`](docs/writing.md#append-to-an-existing-file) |
| 压缩、自定义编解码器、写入器调优 | [`docs/writing.md`](docs/writing.md)、[`docs/performance.md`](docs/performance.md) |
| mmap、零拷贝、预缓冲、I/O 合并 | [`docs/performance.md`](docs/performance.md) |
| 错误码与恢复提示 | [`docs/error-handling.md`](docs/error-handling.md) |

</div>

<br/>

### API 参考

完整 API 位于 [`include/carquet/carquet.h`](include/carquet/carquet.h)。主要类型：

<div align="center">

| 类型 | 用途 |
|------|---------|
| `carquet_reader_t` | 文件读取器（可从路径、`FILE*` 或内存缓冲区打开） |
| `carquet_writer_t` | 文件写入器 |
| `carquet_batch_reader_t` | 高层批量迭代 |
| `carquet_schema_t` | 模式定义与自省 |
| `carquet_error_t` | 丰富的错误信息（错误码、消息、源码位置、恢复提示） |

</div>

[手册](docs/README.md)说明了何时使用哪一层接口；源码布局和架构记录在 [CONTRIBUTING.md](CONTRIBUTING.md) 中。可以用 Doxygen 从头文件生成可浏览的 HTML 参考文档，见[构建配置](#构建配置)下的 *测试、Sanitizer 与 API 文档*。

<details>
<summary><b>示例应用：MetricStore</b>（<code>mocklib/</code>）</summary>

<br/>

[`mocklib/`](mocklib/) 是 **MetricStore**，一个构建在 carquet 之上的完整、自包含的示例应用，既可作为真实使用场景的参考，也可作为公共 API 的端到端集成测试。

它模拟了一个时间序列遥测存储（摄入事件，然后进行检视和查询），在此过程中调用了 **carquet 的 143 个公共函数中的 117 个（约 82 %）**：

- **写入侧**：带逻辑类型的模式构建、每列的编码 / 压缩 / 布隆过滤器调优、页索引和统计信息
- **读取侧**：列投影、谓词下推、页级过滤、布隆过滤器成员查询、Arrow C Data Interface 桥接、嵌套 `LIST` 重建、缓冲区/追加 I/O 以及元数据自省

它像任何下游项目一样链接 carquet（`find_package(carquet)` / `add_subdirectory`），附带一个自检的往返测试，其 `write_sample` 可执行文件会生成一个文件供外部检视。见 [`mocklib/README.md`](mocklib/README.md)。

</details>

<br/>

---

<!-- ────────────────────────────  PYTHON API  ──────────────────────────── -->

## Python API

PyPI 上的 `carquet` 并不是对上述 C 调用的简单封装：它是一套构建于同一引擎之上的 **Python 风格、类 `pyarrow.parquet` 的 API**（`read_table`、`ParquetFile`、`ParquetWriter`、DNF `filters`）。wheel 内置了编译进全部编解码器的 C 库；数据通过 Arrow C Data Interface 传入 Python，因此解码、解压和 I/O 都在 C 中运行且不持有 GIL。**它没有任何依赖**：读取返回 `carquet.Table`，可自行转换为 Python 值、NumPy 和 pandas，polars、DuckDB 和 PyArrow 可零拷贝接收。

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

| 你想要… | 使用 |
|---|---|
| 读取文件、目录、字节串或文件对象 | `cq.read_table`、`cq.read_pandas` |
| 流式处理大文件 | `ParquetFile.iter_batches`、`cq.iter_batches` |
| 利用统计信息、页索引、布隆过滤器剪枝 | `filters=`（DNF，结果精确）、`ParquetFile.bloom_filter` |
| 写入表、DataFrame、polars、DuckDB 结果 | `cq.write_table`、`cq.ParquetWriter`（增量写入，`append=True`） |
| 将数据交给 pandas、NumPy、polars、DuckDB、PyArrow | `t.to_pandas()`、`t.column("x").to_numpy()`、`polars.DataFrame(t)`、`pyarrow.table(t)` |
| 不读取数据即可检视文件 | `cq.read_metadata`、`cq.read_parquet_schema`、`cq.info`、`cq.validate` |

</div>

类型与 `pyarrow.parquet` 之间可精确往返（时区、分类类型、十进制数、large 类型、嵌套数据）。完整参考见 [`python/README.md`](python/README.md)。

<br/>

---

<!-- ────────────────────────────  CLI 工具  ──────────────────────────── -->

## CLI 工具

Carquet 附带一个命令行工具，用于检视 Parquet 文件和生成 C 读取器代码。它默认与库一起构建和安装。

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

典型用法：

```bash
carquet schema data.parquet
carquet head -n 20 data.parquet
carquet stat data.parquet
carquet validate data.parquet
```

<br/>

### 行过滤

`cat`、`count`、`head`、`tail`、`sample` 和 `export` 接受 `-p / --filter EXPR`，将行谓词下推到页级别：只有列索引 min/max 可能匹配该谓词的页才会被解压。

```bash
carquet cat -p "price > 100 AND status = 'active'" data.parquet
carquet count --filter "id >= 1000" data.parquet
carquet export --filter "ts IS NOT NULL" -c id,ts data.parquet
```

语法为 `column OP value [AND column OP value]...`，其中 `OP` ∈ {`=`, `==`, `!=`, `<>`, `<`, `<=`, `>`, `>=`}，另有 `column IS NULL` / `column IS NOT NULL`。

> 过滤要求文件带有页索引（`write_page_index = true`）。

<br/>

### 代码生成

从任意 Parquet 文件的模式生成一个完整、可编译的 C 读取器：

```bash
carquet codegen -f data.parquet -o reader.c
# Generated: reader.c
# Compile:   clang -o reader reader.c -I.../include -L.../build -lcarquet ...

./reader                    # reads data.parquet (embedded as default)
./reader other.parquet      # override with a different file
```

<details>
<summary><b>codegen 选项</b></summary>

<br/>

<div align="center">

| 标志 | 说明 |
|------|-------------|
| `-f`, `--file FILE` | 用于读取模式的 Parquet 文件 |
| `-o`, `--output FILE` | 输出源文件（默认：stdout） |
| `--mmap` | 在生成的代码中使用内存映射 I/O |
| `--skeleton` | 生成空的 `process_batch` 以便填入自定义逻辑 |
| `-c`, `--columns COLS` | 逗号分隔的列过滤器 |
| `-b`, `--batch-size N` | 批大小（默认：1024） |

</div>

</details>

<br/>

---

<!-- ────────────────────────────  功能支持  ──────────────────────────── -->

## Parquet 功能支持

本库目前实现的功能，按领域列出。

<br/>

### 格式

<div align="center">

| 功能 | 状态 |
|---------|--------|
| 物理类型 | ✓  全部 8 种（从 BOOLEAN 到 FIXED_LEN_BYTE_ARRAY） |
| 逻辑类型 | ✓  STRING, DATE, TIME, TIMESTAMP, DECIMAL, UUID, JSON, INTERVAL, FLOAT16, VARIANT, GEOMETRY, GEOGRAPHY |
| 编码 | ✓  PLAIN, RLE, DICTIONARY, DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY, BYTE_STREAM_SPLIT（读 + 写） |
| 数据页版本 | ✓  V1（默认）和 V2（读 + 写） |
| 压缩 | ✓  UNCOMPRESSED、SNAPPY、GZIP、LZ4（Hadoop 帧格式，编解码器 5）、LZ4_RAW（编解码器 7）、ZSTD、BROTLI（`CARQUET_ENABLE_BROTLI`，默认 ON）；LZO 可通过 `carquet_register_codec()` 注册 |
| 嵌套模式 | ✓  带定义/重复层级的组、列表、映射；写入时单层 LIST/MAP 自动拆分（`carquet_writer_write_list_column`），读取时重建 List；生成嵌套的 `ARROW:schema` |
| 加密 | ✗ 不支持；加密页脚文件（`PARE`）会以 `CARQUET_ERROR_NOT_IMPLEMENTED` 报告并附带明确的错误消息 |

</div>

<details>
<summary><b>索引与剪枝</b></summary>

<br/>

<div align="center">

| 功能 | 状态 |
|---------|--------|
| 布隆过滤器 | ✓  读取、写入和查询（`carquet_bloom_filter_check_*`）；自动用于行组剪枝 |
| 页索引 | ✓  列索引 + 偏移索引（读 + 写 + 按页访问统计信息） |
| 统计信息 | ✓  每个列块的 min/max/空值计数；字典列的精确 `distinct_count`；Parquet 2.9 SizeStatistics（未编码的字节数组字节数 + 层级直方图） |
| 谓词下推 | ✓  通过统计信息 + 布隆过滤器自动进行行组剪枝（无需回调）；通过列索引进行页级过滤（`carquet_batch_reader_set_page_filter`） |
| 地理空间统计信息 | ✓  GEOMETRY/GEOGRAPHY 的每列边界框和几何类型（`carquet_reader_geospatial_statistics`） |
| 列投影 | ✓  只读取选定的列 |
| 行窗口 | ✓  读取 `[offset, limit)` 范围的行，整页跳过（`carquet_batch_reader_set_row_range`） |

</div>

</details>

<details>
<summary><b>I/O 与可扩展性</b></summary>

<br/>

<div align="center">

| 功能 | 状态 |
|---------|--------|
| 追加 | ✓  向现有文件添加行组（`carquet_writer_open_append`） |
| 自定义编解码器 | ✓  为每个编解码器槽位注册自定义的压缩/解压实现（`carquet_register_codec`） |
| 键值元数据 | ✓  读写任意页脚元数据 |
| 字段级元数据 | ✓  通过 `ARROW:schema` 支持 Arrow `Field.custom_metadata`（变量标签/描述）（读 + 写） |
| 列级选项 | ✓  每列独立的编码、压缩、统计信息、布隆过滤器 |
| 缓冲区写入器 | ✓  将 Parquet 写入内存缓冲区 |
| CRC32 | ✓  页级校验（ARM 上硬件加速） |
| 内存映射 I/O | ✓  未压缩 PLAIN 数据的零拷贝读取 |
| 保留字典的读取 | ✓  返回 RLE 索引 + 字典而非物化后的值（`preserve_dictionaries`、`carquet_row_batch_column_dictionary`） |
| I/O 合并 | ✓  单次 I/O 预缓冲多列读取 |
| 推测性页脚读取 | ✓  大多数文件只需一次 I/O 即可打开 |
| OpenMP 并行读取 | ✓  可用时启用 |
| 并行写入 | ✓  跨列的页级并行编码/压缩（OpenMP）+ 后台行组 I/O（`async_io`） |

</div>

</details>

<br/>

---

<!-- ────────────────────────────  互操作性  ──────────────────────────── -->

## 互操作性

Carquet 生成的文件与 PyArrow、DuckDB、Spark 以及任何 Parquet 读取器完全兼容。

```python
import pyarrow.parquet as pq
table = pq.read_table("carquet_output.parquet")  # just works
```

```sql
-- DuckDB
SELECT * FROM read_parquet('carquet_output.parquet');
```

<details>
<summary><b>互操作测试套件</b></summary>

<br/>

双向往返测试（C 写入 / Python 读取，以及反向）：

```bash
cmake -B build -DCARQUET_BUILD_INTEROP=ON && cmake --build build
python3 interop/run_interop.py
```

大型多行组 Snappy 文件（许多行组、宽 `BYTE_ARRAY` 列、超过 2 GiB 的页偏移）有自己的生成器，它用 PyArrow 构建文件并检查 carquet 能解码每一页：

```bash
CARQUET_BIN=build/carquet python3 interop/snappy_multi_rowgroup.py --rows 150000 --row-groups 92
```

</details>

<br/>

---

<!-- ────────────────────────────  贡献与许可证  ──────────────────────────── -->

## 贡献、引用与许可证

- **贡献**：[CONTRIBUTING.md](CONTRIBUTING.md) 涵盖环境搭建、代码风格以及每个 Pull Request 必须通过的检查关卡（测试、Sanitizer、模糊测试、互操作、基准测试）。发布说明见 [CHANGELOG.md](CHANGELOG.md)。
- **引用**：仓库包含 [`CITATION.cff`](CITATION.cff)；GitHub 的 "Cite this repository" 按钮可将其格式化为 BibTeX 或 APA。
- **许可证**：MIT，见 [LICENSE](LICENSE)。
