<h1 align="center">
  <img src="res/img/carquet_banner.png" alt="Carquet" width="840" />
</h1>

<p align="center">
  Apache Parquet ファイルを読み書きするための、高速なピュア C ライブラリです。
</p>

<p align="center">
  <a href="https://vitruves.github.io/carquet/"><img src="https://img.shields.io/badge/Website-vitruves.github.io%2Fcarquet-2a78d6?style=for-the-badge" alt="ウェブサイト" /></a>
</p>

<p align="center">
  <a href="https://github.com/Vitruves/carquet/actions/workflows/cpp.yml"><img src="https://github.com/Vitruves/carquet/actions/workflows/cpp.yml/badge.svg" alt="ビルド" /></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-blue" alt="プラットフォーム" />
  <img src="https://img.shields.io/badge/C-C11-blue" alt="C 規格" />
  <a href="https://github.com/Vitruves/carquet/releases"><img src="https://img.shields.io/github/v/release/Vitruves/carquet?color=blue" alt="リリース" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="ライセンス" /></a>
  <a href="https://github.com/Vitruves/carquet/graphs/traffic"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Vitruves/carquet/traffic/clones.json" alt="クローン数" /></a>
  <br/>
  <a href="https://pypi.org/project/carquet/"><img src="https://img.shields.io/pypi/v/carquet?color=blue&label=pypi" alt="PyPI" /></a>
  <a href="https://pypi.org/project/carquet/"><img src="https://img.shields.io/pypi/pyversions/carquet" alt="Python バージョン" /></a>
  <a href="https://pepy.tech/projects/carquet"><img src="https://img.shields.io/pepy/dt/carquet?color=blue&label=pypi%20downloads" alt="PyPI ダウンロード数" /></a>
  <img src="https://img.shields.io/badge/SIMD-SSE4.2%20%C2%B7%20AVX2%20%C2%B7%20AVX--512%20%C2%B7%20NEON%20%C2%B7%20SVE-eb6834" alt="SIMD" />
</p>

<p align="center">
  <a href="#ハイライト">ハイライト</a> &nbsp;·&nbsp;
  <a href="#ベンチマーク">ベンチマーク</a> &nbsp;·&nbsp;
  <a href="#インストール">インストール</a> &nbsp;·&nbsp;
  <a href="#ビルド構成">ビルド構成</a> &nbsp;·&nbsp;
  <a href="#c-api">C API</a> &nbsp;·&nbsp;
  <a href="#python-api">Python API</a> &nbsp;·&nbsp;
  <a href="#cli-ツール">CLI</a> &nbsp;·&nbsp;
  <a href="#parquet-機能サポート">機能</a> &nbsp;·&nbsp;
  <a href="docs/README.md">マニュアル</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">変更履歴</a>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
  <b>日本語</b> &nbsp;·&nbsp;
  <a href="README.ko.md">한국어</a> &nbsp;·&nbsp;
  <a href="README.de.md">Deutsch</a> &nbsp;·&nbsp;
  <a href="README.fr.md">Français</a> &nbsp;·&nbsp;
  <a href="README.pt-BR.md">Português (Brasil)</a>
</p>

<br/>

---

<!-- ────────────────────────────  ハイライト  ──────────────────────────── -->

## ハイライト

<div align="center">

| | |
|---|---|
| ⚡ **高速** | 書き込みは Arrow C++ より **2.4–11.2x** 速く、まったく同じファイルの圧縮データ読み込みは **1.7–2.6x** 高速です（Apple M3、1000 万行）。コーデックありの場合、読み込みは polars より **3.8–5.5x**、DuckDB より **3.7–5.3x** 高速でもあります。非圧縮データの読み込みは mmap から直接 **0.25 ms** で提供されます。SSE4.2 / AVX2 / AVX-512 / NEON / SVE 向け SIMD を実行時ディスパッチで利用します。 |
| 🪶 **小さい** | ピュア C11、ライブラリは **約 500 KB**（Arrow C++：50 MB 以上）。圧縮の依存関係は 4 つ（zstd、zlib、lz4、brotli）で、見つからない場合は自動取得されます。`make` または `xmake` 一発で 1 分以内にビルドできます。 |
| 📦 **完全** | すべての物理型とエンコーディング、Snappy / GZIP / LZ4 / ZSTD / Brotli、V1 + V2 ページ、任意の深さのネストされたスキーマ、ブルームフィルタ、ページインデックス、統計に基づくプルーニング、追記。[全対応表 ↓](#parquet-機能サポート) |
| 🔗 **相互運用** | 生成ファイルは PyArrow、DuckDB、Spark でそのまま読めます。依存ゼロの [Arrow C Data Interface](docs/reading.md#export-to-arrow-c-data-interface) ブリッジ（任意の深さの struct / list / map）と、依存パッケージのない完全な [Python API](#python-api) を備えます。 |
| 🛠 **ツール** | ファイルの検査、フィルタリング、エクスポート、検証を行う `carquet` CLI と、すぐにコンパイルできる C リーダーを出力する `codegen`。Claude Code と Codex 向けのすぐに使える [エージェントスキル](#ai-coding-agents) もあります。 |

</div>

<br/>

---

<!-- ────────────────────────────  ベンチマーク  ──────────────────────────── -->

## ベンチマーク

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="res/img/bench_10m_m3_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="res/img/bench_10m_m3_light.png">
    <img src="res/img/bench_10m_m3_light.png" alt="Apple M3 における 1000 万行の書き込み・読み込み時間：carquet vs Arrow C++、PyArrow、fastparquet、polars、DuckDB、コーデック別" width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="res/img/bench_10m_linux_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="res/img/bench_10m_linux_light.png">
    <img src="res/img/bench_10m_linux_light.png" alt="Linux（AMD EPYC 8124P）における 1000 万行の書き込み・読み込み時間：carquet vs Arrow C++、PyArrow、fastparquet、polars、DuckDB、コーデック別" width="900">
  </picture>
</p>

<p align="center"><b><a href="https://vitruves.github.io/carquet/">ウェブサイトでインタラクティブなベンチマークを見る →</a></b><br/><sub>読み込みと書き込み、10 万行・100 万行・1000 万行を切り替えられます</sub></p>

1000 万行での Arrow C++ に対する carquet の高速化率（高いほど carquet が高速）：

<div align="center">

| | ARM · Apple M3 | | x86 · Windows (Haswell, MSVC) | | x86 · Linux (EPYC 8124P) | |
|---|---:|---:|---:|---:|---:|---:|
| **コーデック** | **書き込み** | **読み込み** | **書き込み** | **読み込み** | **書き込み** | **読み込み** |
| snappy | **8.37x** | **3.25x** | **3.39x** | **1.17x** | **8.70x** | **3.68x** |
| zstd | **11.4x** | **3.65x** | **3.83x** | **1.13x** | **13.7x** | **2.80x** |
| lz4 | **8.56x** | **2.49x** | **2.96x** | **1.05x** | **8.91x** | **1.91x** |
| none | **2.57x** | **55.5x**\* | **2.10x** | **62.0x**\* | **5.16x** | **20.3x**\* |

</div>

<sub>\* mmap ゼロコピーパス。Apple M3：carquet 0.9.1 vs Arrow C++ 26.0.1（2026-12-12）。Linux：carquet 0.9.1 vs Arrow C++ 26.0.1（2026-12-10、ファイルは tmpfs 上）。Windows：carquet 0.7.3 vs Arrow C++ 24.0.0（2026-11-02）、その後再計測されていません。コーデックありの場合、carquet は 2 つの整数カラムを自動的に辞書エンコードしますが、ここでは Arrow C++ には辞書エンコードをさせていません（方法論を参照）。</sub>

圧縮読み込みはすべての値をデコードします。また Linux と macOS では両ライブラリが同じシステムの lz4 / zstd をリンクするため、コーデック速度は同一です。最も公平な比較は**同一ファイルのクロスリード**（両ライブラリがまったく同じファイルを読む）で、carquet は M3 で Arrow C++ より **1.7–2.6x**（polars より 2.3–4.7x）、Linux で 1.6–3.2x（polars より 1.1–4.5x）、Windows VM で 1.04–1.30x 高速です。Windows VM のコールド読み込みは仮想ディスクに律速されます。

<details>
<summary><b>ベンチマークの方法論</b></summary>

<br/>

すべてのベンチマークは、同一のデータ（決定論的 LCG PRNG）、同じ行グループ、zstd レベル、ページサイズを使用し、11〜51 回の反復のトリム中央値を取り、書き込みフェーズと読み込みフェーズの間に OS ページキャッシュをパージし、構成間にクールダウンを挟んでいます。スキーマ：3 カラム（INT64、DOUBLE、INT32）。比較対象は Arrow C++ の低レベル Parquet リーダー（Arrow Table のマテリアライズを回避）、PyArrow、fastparquet、polars のネイティブ（Rust）リーダーとライター、DuckDB のネイティブ（C++）リーダーとライターです。

エンコーディング：carquet はデフォルト設定で書き込みます。コーデックなしでは PLAIN、コーデックありでは DOUBLE カラムに BYTE_STREAM_SPLIT を使い、整数カラムはチャンクのサンプルから効果があると判断された場合に辞書エンコードします（ここでは両方の整数カラムが該当します）。ページチェックサムは有効です。Arrow C++、PyArrow、fastparquet は、このベンチマークの以前のバージョンと同様に辞書なしで実行するため（書き込める場合は double に BYTE_STREAM_SPLIT）、圧縮ファイルは carquet のものより大きくなります。polars と DuckDB はエンコーディングを自分で選び、コーデックの有無にかかわらず 2 つの整数カラムを辞書エンコードします。そのため両者の非圧縮ファイルは carquet の PLAIN ファイルより 45% 小さくなります。ファイルサイズは各表に記載しています。

ページキャッシュはファイルごとにパージされます。Linux では `posix_fadvise(DONTNEED)`、macOS と Windows ではファイルをキャッシュなしでコピーし（`F_NOCACHE`、`FILE_FLAG_NO_BUFFERING`）、そのコピーで置き換えます（`benchmark/bench_purge_win32.h`）。Windows では carquet は自身でビルドした zstd / lz4 を、Arrow C++ は conda-forge のものをリンクするため、両者のコーデック速度はわずかに異なる場合があります。

**同一ファイルのクロスリード**ベンチマークが最も公平な比較です。両ライブラリがまったく同じ Parquet ファイル（一方が書き、両方が読む）を読みます。これにより、ページサイズ、エンコーディングの選択、行グループのレイアウトの違いが排除されます。

\* 付きの**非圧縮読み込み**は、Carquet の **mmap ゼロコピーパス**を使用します。PLAIN エンコード、非圧縮、固定サイズ、required なカラムに対して、バッチリーダーは memcpy なしでメモリマップされたファイルへのポインタを直接返します。Arrow は常に自身のバッファへマテリアライズします。**圧縮読み込みの数値が、エンドツーエンドの読み込みスループットの最も代表的な指標です。**

</details>

<details>
<summary><b>x86 の完全な結果</b>（AMD EPYC 8124P、Linux）</summary>

<br/>

*Carquet 0.9.1、AMD EPYC 8124P（16 コア / 32 スレッド @ 3.0GHz、Zen 4c、AVX-512）、128GB RAM、Ubuntu 26.04、GCC 15.2、Arrow C++ 26.0.1、PyArrow 26.0.1、fastparquet 2026.11.0、polars 2.2.0、DuckDB 2.0.1、ZSTD レベル 1、ファイルは tmpfs 上、2026-12-10 計測。*

#### 1000 万行 vs Arrow C++

<div align="center">

| コーデック | Carquet 書き込み | Arrow C++ 書き込み | 書き込み比 | Carquet 読み込み | Arrow C++ 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 244ms | **5.16x** | **1.57ms** | 31.8ms | **20.3x**\* | 190.7MB |
| snappy | **45.3ms** | 394ms | **8.70x** | **14.2ms** | 52.3ms | **3.68x** | 94.9MB |
| zstd | **45.2ms** | 619ms | **13.7x** | **15.1ms** | 42.4ms | **2.80x** | 91.2MB |
| lz4 | **43.3ms** | 386ms | **8.91x** | **16.8ms** | 32.0ms | **1.91x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs Arrow C++

<div align="center">

| コーデック | Carquet 書き込み | Arrow C++ 書き込み | 書き込み比 | Carquet 読み込み | Arrow C++ 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 24.1ms | **2.60x** | **0.22ms** | 3.25ms | **14.8x**\* | 19.1MB |
| snappy | **9.07ms** | 39.8ms | **4.39x** | **2.70ms** | 5.30ms | **1.96x** | 10.6MB |
| zstd | **10.2ms** | 61.8ms | **6.06x** | **2.93ms** | 4.36ms | **1.49x** | 9.74MB |
| lz4 | **8.88ms** | 39.0ms | **4.39x** | **2.79ms** | 4.13ms | **1.48x** | 10.6MB |

</div>

<br/>

#### 10 万行 vs Arrow C++

<div align="center">

| コーデック | Carquet 書き込み | Arrow C++ 書き込み | 書き込み比 | Carquet 読み込み | Arrow C++ 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.34ms | **2.21x** | **0.04ms** | 1.54ms | **38.5x**\* | 1.91MB |
| snappy | **2.21ms** | 3.93ms | **1.78x** | **0.53ms** | 4.21ms | **7.94x** | 1.06MB |
| zstd | **2.62ms** | 6.13ms | **2.34x** | **0.53ms** | 2.86ms | **5.40x** | 0.97MB |
| lz4 | **2.27ms** | 3.83ms | **1.69x** | **0.90ms** | 1.94ms | **2.16x** | 1.06MB |

</div>

<br/>

#### 1000 万行 vs PyArrow

<div align="center">

| コーデック | Carquet 書き込み | PyArrow 書き込み | 書き込み比 | Carquet 読み込み | PyArrow 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 276ms | **5.84x** | **1.57ms** | 39.7ms | **25.3x**\* | 190.7MB |
| snappy | **45.3ms** | 426ms | **9.42x** | **14.2ms** | 135ms | **9.50x** | 94.9MB |
| zstd | **45.2ms** | 649ms | **14.4x** | **15.1ms** | 129ms | **8.56x** | 91.2MB |
| lz4 | **43.3ms** | 415ms | **9.59x** | **16.8ms** | 54.8ms | **3.26x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs PyArrow

<div align="center">

| コーデック | Carquet 書き込み | PyArrow 書き込み | 書き込み比 | Carquet 読み込み | PyArrow 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 28.2ms | **3.04x** | **0.22ms** | 4.28ms | **19.5x**\* | 19.1MB |
| snappy | **9.07ms** | 43.1ms | **4.75x** | **2.70ms** | 8.52ms | **3.16x** | 10.6MB |
| zstd | **10.2ms** | 65.4ms | **6.41x** | **2.93ms** | 7.24ms | **2.47x** | 9.74MB |
| lz4 | **8.88ms** | 41.9ms | **4.71x** | **2.79ms** | 5.03ms | **1.80x** | 10.6MB |

</div>

<br/>

#### 10 万行 vs PyArrow

<div align="center">

| コーデック | Carquet 書き込み | PyArrow 書き込み | 書き込み比 | Carquet 読み込み | PyArrow 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.73ms | **2.58x** | **0.04ms** | 1.17ms | **29.2x**\* | 1.91MB |
| snappy | **2.21ms** | 4.24ms | **1.92x** | **0.53ms** | 2.35ms | **4.43x** | 1.06MB |
| zstd | **2.62ms** | 6.55ms | **2.50x** | **0.53ms** | 2.89ms | **5.45x** | 0.97MB |
| lz4 | **2.27ms** | 4.16ms | **1.83x** | **0.90ms** | 1.26ms | **1.40x** | 1.06MB |

</div>

<br/>

#### 1000 万行 vs fastparquet

<div align="center">

| コーデック | Carquet 書き込み | fastparquet 書き込み | 書き込み比 | Carquet 読み込み | fastparquet 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 197ms | **4.16x** | **1.57ms** | 85.6ms | **54.5x**\* | 190.7MB |
| snappy | **45.3ms** | 393ms | **8.68x** | **14.2ms** | 167ms | **11.8x** | 94.9MB |
| zstd | **45.2ms** | 652ms | **14.4x** | **15.1ms** | 281ms | **18.6x** | 91.2MB |
| lz4 | **43.3ms** | 371ms | **8.58x** | **16.8ms** | 107ms | **6.37x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs fastparquet

<div align="center">

| コーデック | Carquet 書き込み | fastparquet 書き込み | 書き込み比 | Carquet 読み込み | fastparquet 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 23.1ms | **2.49x** | **0.22ms** | 7.61ms | **34.6x**\* | 19.1MB |
| snappy | **9.07ms** | 42.6ms | **4.70x** | **2.70ms** | 17.1ms | **6.35x** | 10.6MB |
| zstd | **10.2ms** | 67.1ms | **6.58x** | **2.93ms** | 27.5ms | **9.39x** | 9.74MB |
| lz4 | **8.88ms** | 40.3ms | **4.54x** | **2.79ms** | 9.96ms | **3.57x** | 10.6MB |

</div>

<br/>

#### 10 万行 vs fastparquet

<div align="center">

| コーデック | Carquet 書き込み | fastparquet 書き込み | 書き込み比 | Carquet 読み込み | fastparquet 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.46ms | **2.32x** | **0.04ms** | 1.22ms | **30.5x**\* | 1.91MB |
| snappy | **2.21ms** | 4.51ms | **2.04x** | **0.53ms** | 2.26ms | **4.26x** | 1.06MB |
| zstd | **2.62ms** | 7.03ms | **2.68x** | **0.53ms** | 3.17ms | **5.98x** | 0.97MB |
| lz4 | **2.27ms** | 4.57ms | **2.01x** | **0.90ms** | 1.59ms | **1.77x** | 1.06MB |

</div>

<br/>

#### 1000 万行 vs polars

<div align="center">

| コーデック | Carquet 書き込み | polars 書き込み | 書き込み比 | Carquet 読み込み | polars 読み込み | 読み込み比 | Carquet サイズ | polars サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **47.2ms** | 79.0ms | **1.67x** | **1.57ms** | 48.0ms | **30.6x**\* | 190.7MB | 105.1MB |
| snappy | **45.3ms** | 77.6ms | **1.71x** | **14.2ms** | 45.2ms | **3.18x** | 94.9MB | 103.8MB |
| zstd | **45.2ms** | 83.6ms | **1.85x** | **15.1ms** | 63.2ms | **4.18x** | 91.2MB | 98.1MB |
| lz4 | **43.3ms** | 82.5ms | **1.91x** | **16.8ms** | 45.1ms | **2.69x** | 95.0MB | 104.2MB |

</div>

<br/>

#### 100 万行 vs polars

<div align="center">

| コーデック | Carquet 書き込み | polars 書き込み | 書き込み比 | Carquet 読み込み | polars 読み込み | 読み込み比 | Carquet サイズ | polars サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **9.27ms** | 10.1ms | **1.09x** | **0.22ms** | 6.17ms | **28.0x**\* | 19.1MB | 12.6MB |
| snappy | **9.07ms** | 10.2ms | **1.12x** | **2.70ms** | 6.62ms | **2.45x** | 10.6MB | 11.5MB |
| zstd | **10.2ms** | 10.8ms | **1.06x** | **2.93ms** | 8.44ms | **2.88x** | 9.74MB | 10.1MB |
| lz4 | **8.88ms** | 10.5ms | **1.18x** | **2.79ms** | 6.92ms | **2.48x** | 10.6MB | 11.5MB |

</div>

<br/>

#### 10 万行 vs polars

<div align="center">

| コーデック | Carquet 書き込み | polars 書き込み | 書き込み比 | Carquet 読み込み | polars 読み込み | 読み込み比 | Carquet サイズ | polars サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.06ms** | 3.35ms | **3.16x** | **0.04ms** | 2.19ms | **54.8x**\* | 1.91MB | 1.26MB |
| snappy | **2.21ms** | 3.69ms | **1.67x** | **0.53ms** | 2.97ms | **5.60x** | 1.06MB | 1.15MB |
| zstd | **2.62ms** | 4.68ms | **1.79x** | **0.53ms** | 4.55ms | **8.58x** | 0.97MB | 1.01MB |
| lz4 | **2.27ms** | 3.72ms | **1.64x** | **0.90ms** | 3.00ms | **3.33x** | 1.06MB | 1.15MB |

</div>

<br/>

#### 1000 万行 vs DuckDB

<div align="center">

| コーデック | Carquet 書き込み | DuckDB 書き込み | 書き込み比 | Carquet 読み込み | DuckDB 読み込み | 読み込み比 | Carquet サイズ | DuckDB サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **47.2ms** | 340ms | **7.21x** | **1.57ms** | 38.3ms | **24.4x**\* | 190.7MB | 105.7MB |
| snappy | **45.3ms** | 302ms | **6.67x** | **14.2ms** | 44.2ms | **3.11x** | 94.9MB | 104.5MB |
| zstd | **45.2ms** | 320ms | **7.09x** | **15.1ms** | 51.2ms | **3.39x** | 91.2MB | 99.1MB |
| lz4 | **43.3ms** | 321ms | **7.41x** | **16.8ms** | 40.1ms | **2.39x** | 95.0MB | 104.9MB |

</div>

<br/>

#### 100 万行 vs DuckDB

<div align="center">

| コーデック | Carquet 書き込み | DuckDB 書き込み | 書き込み比 | Carquet 読み込み | DuckDB 読み込み | 読み込み比 | Carquet サイズ | DuckDB サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **9.27ms** | 39.0ms | **4.21x** | **0.22ms** | 7.33ms | **33.3x**\* | 19.1MB | 16.1MB |
| snappy | **9.07ms** | 37.2ms | **4.10x** | **2.70ms** | 7.31ms | **2.71x** | 10.6MB | 12.4MB |
| zstd | **10.2ms** | 41.9ms | **4.11x** | **2.93ms** | 10.9ms | **3.73x** | 9.74MB | 9.92MB |
| lz4 | **8.88ms** | 40.5ms | **4.56x** | **2.79ms** | 8.07ms | **2.89x** | 10.6MB | 12.3MB |

</div>

<br/>

#### 10 万行 vs DuckDB

<div align="center">

| コーデック | Carquet 書き込み | DuckDB 書き込み | 書き込み比 | Carquet 読み込み | DuckDB 読み込み | 読み込み比 | Carquet サイズ | DuckDB サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.06ms** | 3.91ms | **3.69x** | **0.04ms** | 4.62ms | **115.5x**\* | 1.91MB | 1.61MB |
| snappy | **2.21ms** | 5.39ms | **2.44x** | **0.53ms** | 7.46ms | **14.1x** | 1.06MB | 1.23MB |
| zstd | **2.62ms** | 6.78ms | **2.59x** | **0.53ms** | 8.72ms | **16.5x** | 0.97MB | 0.99MB |
| lz4 | **2.27ms** | 5.43ms | **2.39x** | **0.90ms** | 6.44ms | **7.16x** | 1.06MB | 1.23MB |

</div>

<br/>

#### 同一ファイルのクロスリード（1000 万行）

両ライブラリが**同じ** Parquet ファイルを読みます。最も公平な同条件比較です。

<div align="center">

| コーデック | ライター | Carquet 読み込み | Arrow C++ 読み込み | 比率 |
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

#### 同一ファイルのクロスリード vs polars（1000 万行）

各ライブラリが、carquet のベンチマークが書くファイルと、polars が独自の設定で書くファイルを読みます。

<div align="center">

| コーデック | ライター | Carquet 読み込み | polars 読み込み | 比率 | ファイル |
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

\* ゼロコピー mmap パス。fastparquet は pandas を介して読み込み、BYTE_STREAM_SPLIT やページチェックサムを書き込めないため、その行は直接比較しにくくなっています。

polars は独自の Rust 製 Parquet リーダーとライター（`use_pyarrow=False`、デフォルト）を、DuckDB は独自の C++ 製リーダーとライター（インメモリテーブルからの `COPY ... TO`、Arrow テーブルとして取得する `read_parquet`）を使い、いずれも同じデータ、行グループサイズ、zstd レベルを使い、`lz4` には LZ4_RAW を使います。polars は BYTE_STREAM_SPLIT やページチェックサムを書き込めません。どちらもエンコーディングを自分で選び、コーデックの有無にかかわらず `id` と `category` を辞書エンコードします。コーデックなしの場合、carquet は PLAIN のままにして、そのファイルを mmap から直接読めるようにしています。そのため carquet が 190.7 MB を書き込むところ、polars と DuckDB は 105 MB を書き込みます。非圧縮書き込みの時間は、ファイルシステムを通るバイト数に左右されます。読み込みは同一ファイルの表で公平に比較できます。

</details>

<details>
<summary><b>ARM の完全な結果</b>（Apple M3、macOS）</summary>

<br/>

*Carquet 0.9.1、MacBook Air M3、16GB RAM、macOS 26.5、Arrow C++ 26.0.1、PyArrow 26.0.1、fastparquet 2026.9.0、polars 2.1.0、DuckDB 2.0.0、Arrow Rust 60.2.0、parquet-go 0.33.1、Parquet Java 1.17.1、Parquet.Net 6.1.0、ZSTD レベル 1、2026-12-12 計測。生のレポート：[`site/bench.json`](site/bench.json)。*

#### 1000 万行 vs Arrow C++

<div align="center">

| コーデック | Carquet 書き込み | Arrow C++ 書き込み | 書き込み比 | Carquet 読み込み | Arrow C++ 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 114ms | **2.57x** | **0.25ms** | 13.9ms | **55.5x**\* | 190.7MB |
| snappy | **27.7ms** | 232ms | **8.37x** | **6.77ms** | 22.0ms | **3.25x** | 94.9MB |
| zstd | **28.7ms** | 328ms | **11.4x** | **7.13ms** | 26.0ms | **3.65x** | 91.2MB |
| lz4 | **28.3ms** | 242ms | **8.56x** | **6.91ms** | 17.2ms | **2.49x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs Arrow C++

<div align="center">

| コーデック | Carquet 書き込み | Arrow C++ 書き込み | 書き込み比 | Carquet 読み込み | Arrow C++ 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 12.0ms | **2.25x** | **0.05ms** | 1.47ms | **29.4x**\* | 19.1MB |
| snappy | **3.98ms** | 24.4ms | **6.14x** | **0.85ms** | 2.31ms | **2.72x** | 9.77MB |
| zstd | **4.12ms** | 33.5ms | **8.12x** | **1.08ms** | 2.55ms | **2.36x** | 9.18MB |
| lz4 | **3.66ms** | 25.5ms | **6.96x** | **0.86ms** | 1.71ms | **1.99x** | 9.52MB |

</div>

<br/>

#### 10 万行 vs Arrow C++

<div align="center">

| コーデック | Carquet 書き込み | Arrow C++ 書き込み | 書き込み比 | Carquet 読み込み | Arrow C++ 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 1.61ms | **2.27x** | **0.02ms** | 0.22ms | **11.0x**\* | 1.91MB |
| snappy | **0.44ms** | 2.60ms | **5.91x** | **0.15ms** | 0.90ms | **6.00x** | 0.98MB |
| zstd | **0.62ms** | 3.61ms | **5.82x** | **0.23ms** | 1.05ms | **4.57x** | 0.92MB |
| lz4 | **0.38ms** | 2.77ms | **7.29x** | **0.13ms** | 0.63ms | **4.85x** | 0.95MB |

</div>

<br/>

#### 1000 万行 vs PyArrow

<div align="center">

| コーデック | Carquet 書き込み | PyArrow 書き込み | 書き込み比 | Carquet 読み込み | PyArrow 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 165ms | **3.71x** | **0.25ms** | 24.2ms | **96.8x**\* | 190.7MB |
| snappy | **27.7ms** | 269ms | **9.71x** | **6.77ms** | 36.2ms | **5.35x** | 94.9MB |
| zstd | **28.7ms** | 382ms | **13.3x** | **7.13ms** | 38.6ms | **5.42x** | 91.2MB |
| lz4 | **28.3ms** | 288ms | **10.2x** | **6.91ms** | 27.1ms | **3.92x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs PyArrow

<div align="center">

| コーデック | Carquet 書き込み | PyArrow 書き込み | 書き込み比 | Carquet 読み込み | PyArrow 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 17.1ms | **3.21x** | **0.05ms** | 2.59ms | **51.8x**\* | 19.1MB |
| snappy | **3.98ms** | 28.0ms | **7.03x** | **0.85ms** | 3.47ms | **4.08x** | 9.77MB |
| zstd | **4.12ms** | 38.9ms | **9.43x** | **1.08ms** | 3.88ms | **3.59x** | 9.18MB |
| lz4 | **3.66ms** | 29.4ms | **8.04x** | **0.86ms** | 2.84ms | **3.30x** | 9.52MB |

</div>

<br/>

#### 10 万行 vs PyArrow

<div align="center">

| コーデック | Carquet 書き込み | PyArrow 書き込み | 書き込み比 | Carquet 読み込み | PyArrow 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 2.04ms | **2.87x** | **0.02ms** | 0.25ms | **12.5x**\* | 1.91MB |
| snappy | **0.44ms** | 2.87ms | **6.52x** | **0.15ms** | 0.66ms | **4.40x** | 0.98MB |
| zstd | **0.62ms** | 4.09ms | **6.60x** | **0.23ms** | 0.72ms | **3.13x** | 0.92MB |
| lz4 | **0.38ms** | 3.08ms | **8.11x** | **0.13ms** | 0.43ms | **3.31x** | 0.95MB |

</div>

<br/>

#### 1000 万行 vs fastparquet

<div align="center">

| コーデック | Carquet 書き込み | fastparquet 書き込み | 書き込み比 | Carquet 読み込み | fastparquet 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 64.3ms | **1.45x** | **0.25ms** | 44.9ms | **180x**\* | 190.7MB |
| snappy | **27.7ms** | 199ms | **7.18x** | **6.77ms** | 101ms | **14.8x** | 94.9MB |
| zstd | **28.7ms** | 318ms | **11.1x** | **7.13ms** | 186ms | **26.0x** | 91.2MB |
| lz4 | **28.3ms** | 237ms | **8.38x** | **6.91ms** | 53.0ms | **7.66x** | 95.0MB |

</div>

<br/>

#### 100 万行 vs fastparquet

<div align="center">

| コーデック | Carquet 書き込み | fastparquet 書き込み | 書き込み比 | Carquet 読み込み | fastparquet 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 7.64ms | **1.43x** | **0.05ms** | 2.93ms | **58.6x**\* | 19.1MB |
| snappy | **3.98ms** | 22.1ms | **5.57x** | **0.85ms** | 10.1ms | **11.8x** | 9.77MB |
| zstd | **4.12ms** | 33.6ms | **8.17x** | **1.08ms** | 18.1ms | **16.7x** | 9.18MB |
| lz4 | **3.66ms** | 21.7ms | **5.94x** | **0.86ms** | 5.08ms | **5.91x** | 9.52MB |

</div>

<br/>

#### 10 万行 vs fastparquet

<div align="center">

| コーデック | Carquet 書き込み | fastparquet 書き込み | 書き込み比 | Carquet 読み込み | fastparquet 読み込み | 読み込み比 | サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 1.04ms | **1.46x** | **0.02ms** | 0.54ms | **27.0x**\* | 1.91MB |
| snappy | **0.44ms** | 2.38ms | **5.41x** | **0.15ms** | 1.21ms | **8.07x** | 0.98MB |
| zstd | **0.62ms** | 3.47ms | **5.60x** | **0.23ms** | 2.08ms | **9.04x** | 0.92MB |
| lz4 | **0.38ms** | 2.30ms | **6.05x** | **0.13ms** | 0.73ms | **5.62x** | 0.95MB |

</div>

<br/>

#### 1000 万行 vs polars

<div align="center">

| コーデック | Carquet 書き込み | polars 書き込み | 書き込み比 | Carquet 読み込み | polars 読み込み | 読み込み比 | Carquet サイズ | polars サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 44.3ms | **36.1ms** | 0.82x | **0.25ms** | 23.5ms | **94.0x**\* | 190.7MB | 105.1MB |
| snappy | **27.7ms** | 36.0ms | **1.30x** | **6.77ms** | 26.7ms | **3.95x** | 94.9MB | 103.8MB |
| zstd | **28.7ms** | 45.6ms | **1.59x** | **7.13ms** | 37.5ms | **5.26x** | 91.2MB | 98.1MB |
| lz4 | **28.3ms** | 38.1ms | **1.35x** | **6.91ms** | 27.1ms | **3.92x** | 95.0MB | 104.2MB |

</div>

<br/>

#### 100 万行 vs polars

<div align="center">

| コーデック | Carquet 書き込み | polars 書き込み | 書き込み比 | Carquet 読み込み | polars 読み込み | 読み込み比 | Carquet サイズ | polars サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 5.33ms | **4.45ms** | 0.83x | **0.05ms** | 2.67ms | **53.4x**\* | 19.1MB | 12.6MB |
| snappy | **3.98ms** | 4.21ms | **1.06x** | **0.85ms** | 2.80ms | **3.29x** | 9.77MB | 11.5MB |
| zstd | **4.12ms** | 5.38ms | **1.31x** | **1.08ms** | 3.84ms | **3.56x** | 9.18MB | 10.1MB |
| lz4 | **3.66ms** | 4.42ms | **1.21x** | **0.86ms** | 2.80ms | **3.26x** | 9.52MB | 11.5MB |

</div>

<br/>

#### 10 万行 vs polars

<div align="center">

| コーデック | Carquet 書き込み | polars 書き込み | 書き込み比 | Carquet 読み込み | polars 読み込み | 読み込み比 | Carquet サイズ | polars サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 0.71ms | **0.68ms** | 0.96x | **0.02ms** | 0.32ms | **16.0x**\* | 1.91MB | 1.26MB |
| snappy | **0.44ms** | 0.88ms | **2.00x** | **0.15ms** | 0.44ms | **2.93x** | 0.98MB | 1.15MB |
| zstd | **0.62ms** | 1.03ms | **1.66x** | **0.23ms** | 1.07ms | **4.65x** | 0.92MB | 1.01MB |
| lz4 | **0.38ms** | 0.95ms | **2.50x** | **0.13ms** | 0.43ms | **3.31x** | 0.95MB | 1.15MB |

</div>

<br/>

#### 1000 万行 vs DuckDB

<div align="center">

| コーデック | Carquet 書き込み | DuckDB 書き込み | 書き込み比 | Carquet 読み込み | DuckDB 読み込み | 読み込み比 | Carquet サイズ | DuckDB サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 112ms | **2.52x** | **0.25ms** | 23.3ms | **93.2x**\* | 190.7MB | 105.7MB |
| snappy | **27.7ms** | 112ms | **4.02x** | **6.77ms** | 25.3ms | **3.74x** | 94.9MB | 104.5MB |
| zstd | **28.7ms** | 127ms | **4.41x** | **7.13ms** | 36.6ms | **5.14x** | 91.2MB | 99.1MB |
| lz4 | **28.3ms** | 116ms | **4.09x** | **6.91ms** | 25.4ms | **3.67x** | 95.0MB | 104.9MB |

</div>

<br/>

#### 100 万行 vs DuckDB

<div align="center">

| コーデック | Carquet 書き込み | DuckDB 書き込み | 書き込み比 | Carquet 読み込み | DuckDB 読み込み | 読み込み比 | Carquet サイズ | DuckDB サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 9.92ms | **1.86x** | **0.05ms** | 2.90ms | **58.0x**\* | 19.1MB | 16.1MB |
| snappy | **3.98ms** | 10.2ms | **2.55x** | **0.85ms** | 3.58ms | **4.21x** | 9.77MB | 12.3MB |
| zstd | **4.12ms** | 11.4ms | **2.77x** | **1.08ms** | 5.19ms | **4.81x** | 9.18MB | 9.92MB |
| lz4 | **3.66ms** | 10.7ms | **2.93x** | **0.86ms** | 3.11ms | **3.62x** | 9.52MB | 12.3MB |

</div>

<br/>

#### 10 万行 vs DuckDB

<div align="center">

| コーデック | Carquet 書き込み | DuckDB 書き込み | 書き込み比 | Carquet 読み込み | DuckDB 読み込み | 読み込み比 | Carquet サイズ | DuckDB サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 1.84ms | **2.59x** | **0.02ms** | 0.58ms | **29.0x**\* | 1.91MB | 1.61MB |
| snappy | **0.44ms** | 2.50ms | **5.68x** | **0.15ms** | 0.98ms | **6.53x** | 0.98MB | 1.23MB |
| zstd | **0.62ms** | 3.59ms | **5.79x** | **0.23ms** | 1.65ms | **7.17x** | 0.92MB | 0.99MB |
| lz4 | **0.38ms** | 2.83ms | **7.45x** | **0.13ms** | 0.72ms | **5.54x** | 0.95MB | 1.23MB |

</div>

<br/>

#### 1000 万行 vs Arrow Rust

<div align="center">

| コーデック | Carquet 書き込み | Arrow Rust 書き込み | 書き込み比 | Carquet 読み込み | Arrow Rust 読み込み | 読み込み比 | Carquet サイズ | Arrow Rust サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 134ms | **3.03x** | **0.25ms** | 21.8ms | **87.1x**\* | 190.7MB | 105.1MB |
| snappy | **27.7ms** | 148ms | **5.32x** | **6.77ms** | 26.1ms | **3.86x** | 94.9MB | 94.9MB |
| zstd | **28.7ms** | 167ms | **5.80x** | **7.13ms** | 30.4ms | **4.27x** | 91.2MB | 91.2MB |
| lz4 | **28.3ms** | 148ms | **5.22x** | **6.91ms** | 27.8ms | **4.03x** | 95.0MB | 94.9MB |

</div>

<br/>

#### 100 万行 vs Arrow Rust

<div align="center">

| コーデック | Carquet 書き込み | Arrow Rust 書き込み | 書き込み比 | Carquet 読み込み | Arrow Rust 読み込み | 読み込み比 | Carquet サイズ | Arrow Rust サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 19.3ms | **3.62x** | **0.05ms** | 1.80ms | **36.0x**\* | 19.1MB | 12.6MB |
| snappy | **3.98ms** | 22.5ms | **5.66x** | **0.85ms** | 3.76ms | **4.42x** | 9.77MB | 10.6MB |
| zstd | **4.12ms** | 27.1ms | **6.58x** | **1.08ms** | 4.63ms | **4.29x** | 9.18MB | 9.74MB |
| lz4 | **3.66ms** | 22.9ms | **6.26x** | **0.86ms** | 3.16ms | **3.67x** | 9.52MB | 10.6MB |

</div>

<br/>

#### 10 万行 vs Arrow Rust

<div align="center">

| コーデック | Carquet 書き込み | Arrow Rust 書き込み | 書き込み比 | Carquet 読み込み | Arrow Rust 読み込み | 読み込み比 | Carquet サイズ | Arrow Rust サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 2.18ms | **3.07x** | **0.02ms** | 0.18ms | **9.00x**\* | 1.91MB | 1.27MB |
| snappy | **0.44ms** | 2.50ms | **5.68x** | **0.15ms** | 0.38ms | **2.53x** | 0.98MB | 1.06MB |
| zstd | **0.62ms** | 2.80ms | **4.52x** | **0.23ms** | 0.47ms | **2.04x** | 0.92MB | 0.97MB |
| lz4 | **0.38ms** | 2.64ms | **6.95x** | **0.13ms** | 0.32ms | **2.46x** | 0.95MB | 1.06MB |

</div>

<br/>

#### 1000 万行 vs parquet-go

<div align="center">

| コーデック | Carquet 書き込み | parquet-go 書き込み | 書き込み比 | Carquet 読み込み | parquet-go 読み込み | 読み込み比 | Carquet サイズ | parquet-go サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 118ms | **2.66x** | **0.25ms** | 780ms | **3121x**\* | 190.7MB | 190.8MB |
| snappy | **27.7ms** | 363ms | **13.1x** | **6.77ms** | 835ms | **123x** | 94.9MB | 133.1MB |
| zstd | **28.7ms** | 374ms | **13.0x** | **7.13ms** | 844ms | **118x** | 91.2MB | 107.1MB |
| lz4 | **28.3ms** | 334ms | **11.8x** | **6.91ms** | 797ms | **115x** | 95.0MB | 129.4MB |

</div>

<br/>

#### 100 万行 vs parquet-go

<div align="center">

| コーデック | Carquet 書き込み | parquet-go 書き込み | 書き込み比 | Carquet 読み込み | parquet-go 読み込み | 読み込み比 | Carquet サイズ | parquet-go サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 11.3ms | **2.12x** | **0.05ms** | 81.4ms | **1627x**\* | 19.1MB | 19.1MB |
| snappy | **3.98ms** | 36.6ms | **9.19x** | **0.85ms** | 87.0ms | **102x** | 9.77MB | 13.3MB |
| zstd | **4.12ms** | 37.2ms | **9.02x** | **1.08ms** | 87.3ms | **80.8x** | 9.18MB | 10.7MB |
| lz4 | **3.66ms** | 33.0ms | **9.02x** | **0.86ms** | 83.3ms | **96.9x** | 9.52MB | 13.0MB |

</div>

<br/>

#### 10 万行 vs parquet-go

<div align="center">

| コーデック | Carquet 書き込み | parquet-go 書き込み | 書き込み比 | Carquet 読み込み | parquet-go 読み込み | 読み込み比 | Carquet サイズ | parquet-go サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 1.50ms | **2.11x** | **0.02ms** | 11.2ms | **560x**\* | 1.91MB | 1.91MB |
| snappy | **0.44ms** | 3.80ms | **8.64x** | **0.15ms** | 11.7ms | **77.9x** | 0.98MB | 1.33MB |
| zstd | **0.62ms** | 3.95ms | **6.37x** | **0.23ms** | 11.9ms | **51.8x** | 0.92MB | 1.07MB |
| lz4 | **0.38ms** | 3.46ms | **9.11x** | **0.13ms** | 11.6ms | **88.9x** | 0.95MB | 1.30MB |

</div>

<br/>

#### 1000 万行 vs Parquet Java

<div align="center">

| コーデック | Carquet 書き込み | Parquet Java 書き込み | 書き込み比 | Carquet 読み込み | Parquet Java 読み込み | 読み込み比 | Carquet サイズ | Parquet Java サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 914ms | **20.6x** | **0.25ms** | 612ms | **2449x**\* | 190.7MB | 104.1MB |
| snappy | **27.7ms** | 1107ms | **40.0x** | **6.77ms** | 624ms | **92.2x** | 94.9MB | 94.5MB |
| zstd | **28.7ms** | 1150ms | **40.1x** | **7.13ms** | 623ms | **87.4x** | 91.2MB | 92.4MB |
| lz4 | **28.3ms** | 1094ms | **38.6x** | **6.91ms** | 628ms | **90.8x** | 95.0MB | 94.4MB |

</div>

<br/>

#### 100 万行 vs Parquet Java

<div align="center">

| コーデック | Carquet 書き込み | Parquet Java 書き込み | 書き込み比 | Carquet 読み込み | Parquet Java 読み込み | 読み込み比 | Carquet サイズ | Parquet Java サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 112ms | **21.0x** | **0.05ms** | 61.6ms | **1231x**\* | 19.1MB | 11.7MB |
| snappy | **3.98ms** | 126ms | **31.8x** | **0.85ms** | 69.4ms | **81.6x** | 9.77MB | 10.1MB |
| zstd | **4.12ms** | 127ms | **30.9x** | **1.08ms** | 68.7ms | **63.6x** | 9.18MB | 9.56MB |
| lz4 | **3.66ms** | 121ms | **33.2x** | **0.86ms** | 66.8ms | **77.6x** | 9.52MB | 10.1MB |

</div>

<br/>

#### 10 万行 vs Parquet Java

<div align="center">

| コーデック | Carquet 書き込み | Parquet Java 書き込み | 書き込み比 | Carquet 読み込み | Parquet Java 読み込み | 読み込み比 | Carquet サイズ | Parquet Java サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 12.4ms | **17.4x** | **0.02ms** | 7.68ms | **384x**\* | 1.91MB | 1.26MB |
| snappy | **0.44ms** | 15.8ms | **36.0x** | **0.15ms** | 9.18ms | **61.2x** | 0.98MB | 1.06MB |
| zstd | **0.62ms** | 14.8ms | **23.8x** | **0.23ms** | 9.76ms | **42.4x** | 0.92MB | 0.98MB |
| lz4 | **0.38ms** | 14.2ms | **37.5x** | **0.13ms** | 10.7ms | **82.1x** | 0.95MB | 1.06MB |

</div>

<br/>

#### 1000 万行 vs Parquet.Net

<div align="center">

| コーデック | Carquet 書き込み | Parquet.Net 書き込み | 書き込み比 | Carquet 読み込み | Parquet.Net 読み込み | 読み込み比 | Carquet サイズ | Parquet.Net サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 57.1ms | **1.29x** | **0.25ms** | 25.0ms | **100.0x**\* | 190.7MB | 190.7MB |
| snappy | **27.7ms** | 192ms | **6.93x** | **6.77ms** | 101ms | **14.9x** | 94.9MB | 134.2MB |
| zstd | **28.7ms** | 328ms | **11.4x** | **7.13ms** | 179ms | **25.1x** | 91.2MB | 102.5MB |
| lz4 | **28.3ms** | 227ms | **8.01x** | **6.91ms** | 69.5ms | **10.1x** | 95.0MB | 132.2MB |

</div>

<br/>

#### 100 万行 vs Parquet.Net

<div align="center">

| コーデック | Carquet 書き込み | Parquet.Net 書き込み | 書き込み比 | Carquet 読み込み | Parquet.Net 読み込み | 読み込み比 | Carquet サイズ | Parquet.Net サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 6.38ms | **1.20x** | **0.05ms** | 2.11ms | **42.2x**\* | 19.1MB | 19.1MB |
| snappy | **3.98ms** | 23.9ms | **5.99x** | **0.85ms** | 10.7ms | **12.6x** | 9.77MB | 13.4MB |
| zstd | **4.12ms** | 34.3ms | **8.32x** | **1.08ms** | 26.2ms | **24.3x** | 9.18MB | 10.3MB |
| lz4 | **3.66ms** | 22.8ms | **6.22x** | **0.86ms** | 7.35ms | **8.55x** | 9.52MB | 13.2MB |

</div>

<br/>

#### 10 万行 vs Parquet.Net

<div align="center">

| コーデック | Carquet 書き込み | Parquet.Net 書き込み | 書き込み比 | Carquet 読み込み | Parquet.Net 読み込み | 読み込み比 | Carquet サイズ | Parquet.Net サイズ |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 0.87ms | **1.23x** | **0.02ms** | 0.34ms | **17.0x**\* | 1.91MB | 1.91MB |
| snappy | **0.44ms** | 2.55ms | **5.80x** | **0.15ms** | 1.56ms | **10.4x** | 0.98MB | 1.34MB |
| zstd | **0.62ms** | 6.44ms | **10.4x** | **0.23ms** | 3.01ms | **13.1x** | 0.92MB | 1.03MB |
| lz4 | **0.38ms** | 2.46ms | **6.47x** | **0.13ms** | 1.01ms | **7.77x** | 0.95MB | 1.32MB |

</div>

<br/>

#### 同一ファイルのクロスリード（1000 万行）

両ライブラリが**同じ** Parquet ファイルを読みます。最も公平な同条件比較です。

<div align="center">

| コーデック | ライター | Carquet 読み込み | Arrow C++ 読み込み | 比率 |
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

#### 同一ファイルのクロスリード vs polars（1000 万行）

各ライブラリが、carquet のベンチマークが書くファイルと、polars が独自の設定で書くファイルを読みます。

<div align="center">

| コーデック | ライター | Carquet 読み込み | polars 読み込み | 比率 | ファイル |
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

\* ゼロコピー mmap パス。fastparquet は pandas を介して読み込み、BYTE_STREAM_SPLIT やページチェックサムを書き込めないため、その行は直接比較しにくくなっています。

polars は独自の Rust 製 Parquet リーダーとライター（`use_pyarrow=False`、デフォルト）を、DuckDB は独自の C++ 製リーダーとライター（インメモリテーブルからの `COPY ... TO`、Arrow テーブルとして取得する `read_parquet`）を使い、いずれも同じデータ、行グループサイズ、zstd レベルを使い、`lz4` には LZ4_RAW を使います。polars は BYTE_STREAM_SPLIT やページチェックサムを書き込めません。どちらもエンコーディングを自分で選び、コーデックの有無にかかわらず `id` と `category` を辞書エンコードします。コーデックなしの場合、carquet は PLAIN のままにして、そのファイルを mmap から直接読めるようにしています。そのため carquet が 190.7 MB を書き込むところ、polars と DuckDB は 105 MB を書き込みます。非圧縮書き込みの時間は、ファイルシステムを通るバイト数に左右されます。読み込みは同一ファイルの表で公平に比較できます。

</details>

<details>
<summary><b>Windows の完全な結果</b>（Intel Haswell VM、MSVC）</summary>

<br/>

*Carquet 0.7.3 を MSVC 19.44（x64 Release、OpenMP）でビルド、4 vCPU（Intel Haswell、3.1 GHz）の OpenStack VM、14.6GB RAM、仮想 SAS ディスク、Windows Server 2025、Arrow C++ 24.0.0（conda-forge）、ZSTD レベル 1、2026-11-02 計測。コールド読み込みは仮想ディスクへ行くため読み込み比は縮まります。書き込みとゼロコピーパスは CPU 律速です。*

#### 1000 万行 vs Arrow C++

<div align="center">

| コーデック | Carquet 書き込み | Arrow C++ 書き込み | 書き込み比 | Carquet 読み込み | Arrow C++ 読み込み | 読み込み比 | サイズ |
|-------|--------------|-----------------|---------|-------------|----------------|---------|------|
| none | **182ms** | 382ms | **2.10x** | **2.04ms** | 126.5ms | **62.0x**\* | 190.7MB |
| snappy | **175ms** | 594ms | **3.39x** | **115.6ms** | 134.9ms | **1.17x** | 125.1MB |
| zstd | **242ms** | 927ms | **3.83x** | **140.7ms** | 159.2ms | **1.13x** | 95.3MB |
| lz4 | **178ms** | 527ms | **2.96x** | **95.5ms** | 99.9ms | **1.05x** | 122.9MB |

</div>

<br/>

#### 100 万行 vs Arrow C++

<div align="center">

| コーデック | Carquet 書き込み | Arrow C++ 書き込み | 書き込み比 | Carquet 読み込み | Arrow C++ 読み込み | 読み込み比 |
|-------|--------------|-----------------|---------|-------------|----------------|---------|
| none | **15.6ms** | 37.6ms | **2.41x** | **0.44ms** | 13.72ms | **31.2x**\* |
| snappy | **25.4ms** | 61.2ms | **2.41x** | **14.01ms** | 16.31ms | **1.16x** |
| zstd | **30.4ms** | 94.3ms | **3.10x** | **17.09ms** | 18.38ms | **1.08x** |
| lz4 | **26.4ms** | 53.8ms | **2.04x** | 13.07ms | **12.89ms** | 0.99x |

</div>

<br/>

#### 10 万行 vs Arrow C++

<div align="center">

| コーデック | Carquet 書き込み | Arrow C++ 書き込み | 書き込み比 | Carquet 読み込み | Arrow C++ 読み込み | 読み込み比 |
|-------|--------------|-----------------|---------|-------------|----------------|---------|
| none | **3.53ms** | 3.95ms | **1.12x** | **0.16ms** | 2.13ms | **13.3x**\* |
| snappy | **5.60ms** | 6.23ms | **1.11x** | **2.79ms** | 3.92ms | **1.41x** |
| zstd | **7.11ms** | 9.79ms | **1.38x** | **2.86ms** | 4.36ms | **1.52x** |
| lz4 | **5.75ms** | 5.82ms | **1.01x** | 2.22ms | **2.15ms** | 0.97x |

</div>

<br/>

#### 同一ファイルのクロスリード（1000 万行）

<div align="center">

| コーデック | ライター | Carquet 読み込み | Arrow C++ 読み込み | 比率 |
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

\* ゼロコピー mmap パス

</details>

<details>
<summary><b>ベンチマークを自分で実行する</b></summary>

<br/>

```bash
make benchmark                                    # Release build of the benchmark programs into build/
./build/benchmark_carquet                         # carquet alone
python3 benchmark/run_benchmark.py --skip-xlarge  # full comparison with PyArrow (+ Arrow C++ if built)
```

<div align="center">

| `run_benchmark.py` のフラグ / 変数 | 効果 |
|---|---|
| `--quick` | 1000 万行の構成のみ（グラフに表示されるもの） |
| `--skip-xlarge` | 1 億行の構成をスキップ（コーデックごとに約 2 GB、30 分以上） |
| `--fastparquet` | fastparquet とも比較（`pip install fastparquet pandas`） |
| `--polars` | polars 独自の Rust 製 Parquet リーダー / ライターとも比較（`pip install polars`） |
| `--duckdb` | DuckDB 独自の C++ 製 Parquet リーダー / ライターとも比較（`pip install duckdb pyarrow`） |
| `--no-pyarrow` / `--no-arrow-cpp` | PyArrow / Arrow C++ をスキップ |
| `--iterations N` | 反復回数を固定（デフォルト：自動、11〜51） |
| `--build-dir DIR` / `--temp-dir DIR` | バイナリの場所 / テストファイルの書き込み先 |
| `CARQUET_BENCH_ZSTD_LEVEL=3` | ZSTD レベル（デフォルト 1） |
| `CARQUET_BENCH_PHASE=write` | `benchmark_carquet` のみ：1 つのフェーズ（`write`、`read`、`read_nommap`）だけを計測し、他のフェーズは 1 回だけ実行（プロファイリング用） |

</div>

ベンチマークは必ず **Release** ビルドで行ってください。`make benchmark` は `build/` を Release として再構成します。Debug の `build/` が残っていると、carquet が数倍遅く見えます。`make native` + `-DCARQUET_BUILD_BENCHMARKS=ON` でホストに最適化した数値が得られます。

fastparquet には同じデータ、行グループサイズ、辞書なし、zstd レベルを使い、`lz4` には LZ4_RAW を使います。fastparquet は BYTE_STREAM_SPLIT やページチェックサムを書き込めず、pandas を介して読み込むため、その数値は Arrow のものほど直接比較できません。

polars はネイティブのリーダーとライター（PyArrow を介さない）で実行し、同じデータ、行グループサイズ、zstd レベルを使い、`lz4` には LZ4_RAW を使います。BYTE_STREAM_SPLIT やページチェックサムは書き込めず、辞書エンコーディングを自分で選ぶ（切り替え設定なし）ため、このデータではファイルが小さくなります。

Arrow C++ との比較には専用のターゲットが必要です（システム上の Arrow C++ を検出するか、`CARQUET_ARROW_CPP_ROOT` で指定）：

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCARQUET_NATIVE_ARCH=ON \
  -DCARQUET_BUILD_BENCHMARKS=ON -DCARQUET_BUILD_ARROW_CPP_BENCHMARK=ON \
  [-DCARQUET_ARROW_CPP_ROOT=/path/to/arrow-prefix]
cmake --build build -j
```

低レベルの `parquet::ParquetFileReader` API（Arrow Table のマテリアライズなし）を並列行グループリーダーとともに使用します。

Windows（Developer PowerShell for VS）では、Arrow C++ を conda-forge から入手できます（`micromamba create -p C:\arrow -c conda-forge libarrow libparquet`）。ベンチマーク実行時にはその DLL が `PATH` 上にある必要があります：

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCARQUET_BUILD_BENCHMARKS=ON `
  -DCARQUET_BUILD_ARROW_CPP_BENCHMARK=ON -DCARQUET_ARROW_CPP_ROOT=C:/arrow/Library
cmake --build build
$env:PATH = "C:\arrow\Library\bin;$env:PATH"
python benchmark\run_benchmark.py --build-dir build --skip-xlarge --no-pyarrow
```

ビルドフォルダと `--temp-dir` フォルダはリアルタイムのウイルス対策スキャンから除外してください。Windows Defender はベンチマークが書き込むすべてのファイルをスキャンします。

README のグラフは、実行後に `benchmark/` に残る JSON から、GitHub が閲覧者のテーマに応じて選ぶライト版とダーク版の 2 種類で描画されます：

```bash
python3 benchmark/plot_readme_chart.py benchmark/bench_<version>_<os>_<arch>_<date>.json   # writes res/img/bench_10m_m3_{light,dark}.png (--name bench_10m_linux for the Linux figure)
```

</details>

<br/>

---

<!-- ────────────────────────────  クイックルック  ──────────────────────────── -->

## 30 秒でわかる carquet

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

> **carquet の位置づけ。** Arrow のエコシステム（計算カーネル、データセット、Flight、暗号化）が必要な場合は引き続き Arrow が適切な選択です。carquet は、Parquet を高速かつ正確に読み書きすることだけを必要とする C / C++ プログラム、組み込みシステム、言語ランタイムのためのものです。

<br/>

---

<!-- ────────────────────────────  インストール  ──────────────────────────── -->

## インストール

このセクションでは **C ライブラリ、そのヘッダー、`carquet` CLI** をインストールします。Python ユーザーは別の [Python API](#python-api)（`pip install carquet`）を利用してください。

**要件：** C11 コンパイラ（GCC 4.9+、Clang 3.4+、MSVC 2015+）と CMake 3.16+（または [xmake](#ソースから-xmake-で)）。zstd、zlib、lz4、brotli はシステムにあればそれを使い、なければ取得します。OpenMP は省略可能です（並列読み書き用）。

<br/>

### ソースから `make` で

最も簡単な方法です。`make` は適切なフラグで CMake を呼び出す薄いラッパーで、ほかに設定するものはありません：

```bash
git clone https://github.com/Vitruves/carquet.git && cd carquet
make                  # optimized Release build into build/
sudo make install     # library, headers, CLI, pkg-config and CMake package files
```

その後は `-lcarquet`、`pkg-config --cflags --libs carquet`、または CMake の `find_package(carquet)` でリンクします。

<br/>

### ソースから `xmake` で

[xmake](https://xmake.io) はほかに何もインストールする必要がありません。固定バージョンの zstd 1.5.6、zlib 1.4、lz4 1.10.0、brotli 1.1.0 をダウンロードして静的にリンクするため、`carquet` CLI には実行時の依存がありません。

```bash
git clone https://github.com/Vitruves/carquet.git && cd carquet
xmake                         # Release static library + CLI into build/<plat>/<arch>/release/
xmake install -o /usr/local   # headers, library and CLI (sudo if the prefix needs it)
```

静的インストールには `libcarquet.a` しか含まれないため、コーデックは自分でリンクしてください（`-lcarquet -lzstd -lz -llz4`、`--brotli=n` でビルドしていなければ `-lbrotlienc -lbrotlidec -lbrotlicommon` も）。代わりに `xmake f --shared=y` で構成すると、コーデックを内蔵した自己完結型の共有ライブラリになります。

<br/>

### CMake プロジェクトで使う

```cmake
include(FetchContent)
FetchContent_Declare(carquet GIT_REPOSITORY https://github.com/Vitruves/carquet.git GIT_TAG main)
FetchContent_MakeAvailable(carquet)
target_link_libraries(myapp PRIVATE carquet)
```

または `make install` の後に `find_package(carquet REQUIRED)` を使い、`carquet::carquet` をリンクします。

<br/>

---

<!-- ────────────────────────────  ビルド構成  ──────────────────────────── -->

## ビルド構成

### `make` ターゲット

どのターゲットも `build/` を構成し、並列にビルドします。`make help` でこの一覧を表示できます。いずれにも [xmake の同等コマンド](#xmake)があります。

<div align="center">

| コマンド | ビルドタイプ | 得られるもの |
|---|---|---|
| `make` / `make release` | Release | 静的ライブラリ + `carquet` CLI（デフォルト） |
| `make native` | Release | 同上、`-march=native` でこの CPU 向けに最適化（古い CPU では動作しないバイナリ） |
| `make shared` | Release | 静的ではなく共有ライブラリ（`.so` / `.dylib` / `.dll`） |
| `make benchmark` | Release | ベンチマークプログラム（`benchmark_carquet`、プロファイリングターゲット） |
| `make debug` | Debug | アサーション有効、最適化なしのライブラリ + CLI |
| `make test` | Debug | テストスイートをビルドし、`ctest` で実行 |
| `make dev` | Debug | すべて：テスト、サンプル、ベンチマーク、相互運用プログラム |
| `make fuzz` | Debug | libFuzzer ターゲット（Clang ツールチェーンを使用） |
| `make install` | Release | `release` をビルドしてから `PREFIX` へインストール |
| `make clean` | | ビルドディレクトリを削除 |

</div>

<div align="center">

| 変数 | デフォルト | 例 |
|---|---|---|
| `PREFIX` | CMake のデフォルト（Unix では `/usr/local`） | `make install PREFIX=$HOME/.local` |
| `BUILD` | `build` | `make test BUILD=build-debug`（複数の構成を並べて保持） |
| `JOBS` | コア数 | `make JOBS=4` |
| `CMAKE` | `cmake` | `make CMAKE=/opt/cmake/bin/cmake` |

</div>

デフォルトではすべてのターゲットが `build/` を共有するため、`make benchmark` の後に `make test` を実行すると Debug として再構成されます。Release と Debug のツリーを分けておくには `BUILD=` を使ってください。

<br/>

### CMake オプション

`make` ターゲットでカバーされないことは、CMake を直接呼び出し、`-DOPTION=ON|OFF` でオプションを渡します：

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCARQUET_BUILD_SHARED=ON -DCARQUET_ENABLE_BROTLI=OFF
cmake --build build -j
sudo cmake --install build --prefix /usr/local
```

<div align="center">

| ビルド対象 | デフォルト | |
|---|:---:|---|
| `CARQUET_BUILD_CLI` | ON | `carquet` コマンドラインツール |
| `CARQUET_BUILD_SHARED` | OFF | 静的ではなく共有ライブラリ |
| `CARQUET_BUILD_DEV` | OFF | テスト、サンプル、ベンチマーク、相互運用をまとめて有効化 |
| `CARQUET_BUILD_TESTS` | = DEV | テストスイート（`ctest`） |
| `CARQUET_BUILD_EXAMPLES` | = DEV | [`examples/`](examples/) のプログラム |
| `CARQUET_BUILD_BENCHMARKS` | = DEV | ベンチマークとプロファイリングのプログラム |
| `CARQUET_BUILD_ARROW_CPP_BENCHMARK` | OFF | Arrow C++ 比較ベンチマーク（Arrow C++ が必要） |
| `CARQUET_BUILD_INTEROP` | = DEV | C / Python のラウンドトリッププログラム |
| `CARQUET_BUILD_FUZZ` | OFF | ファズターゲット |
| `CARQUET_BUILD_DOCS` | OFF | `docs` ターゲット、Doxygen HTML を `build/docs/html/` に出力 |

| 依存関係 | デフォルト | |
|---|:---:|---|
| `CARQUET_ENABLE_BROTLI` | ON | BROTLI コーデック。OFF で libbrotli への依存を外す |
| `CARQUET_BUNDLE_DEPS` | OFF | zstd / zlib / lz4 / brotli を常に取得して静的に同梱（ポータブルな成果物、Python ホイール） |
| `CARQUET_ZSTD_TARGET`, `_ZLIB_`, `_LZ4_`, `_BROTLI_TARGET` | 空 | 検索や取得の代わりに既存の CMake ターゲットをリンク（下記参照） |
| `CARQUET_ARROW_CPP_ROOT` | 空 | 比較ベンチマーク用の Arrow C++ インストールプレフィックス |
| `CMAKE_DISABLE_FIND_PACKAGE_OpenMP` | OFF | ON で OpenMP なしでビルド（実行時に `libgomp` / `vcomp140.dll` 不要） |

| CPU | デフォルト | |
|---|:---:|---|
| `CARQUET_NATIVE_ARCH` | OFF | `-march=native`。最速だがホスト専用のバイナリ |
| `CARQUET_ENABLE_SSE`, `_AVX`, `_AVX2`, `_AVX512` | ON | x86 SIMD カーネル。CPU の対応状況から実行時に選択 |
| `CARQUET_ENABLE_NEON` | ON | ARM NEON カーネル |
| `CARQUET_ENABLE_SVE` | OFF | ARM SVE カーネル（実験的） |
| `CARQUET_MSVC_HARDENING` | ON | MSVC：`/guard:cf` と `/CETCOMPAT` |

</div>

SIMD カーネルは組み込まれたうえで実行時に選択され、スカラーフォールバックもあるため、デフォルトのビルドはそのアーキテクチャのどの CPU でも動作します。バイナリをビルドマシンに縛るのは `CARQUET_NATIVE_ARCH` だけです。

<br/>

### xmake

`xmake.lua` は CMake の完全な代替で、オプションとデフォルトは同じです。`xmake f` で一度構成すれば、あとは `xmake` でビルドできます。構成は次の `xmake f` まで記憶されます。

<div align="center">

| `make` ターゲット | xmake の同等コマンド |
|---|---|
| `make` | `xmake` |
| `make native` | `xmake f --native_arch=y && xmake` |
| `make shared` | `xmake f --shared=y && xmake` |
| `make benchmark` | `xmake f --benchmarks=y && xmake` |
| `make debug` | `xmake f -m debug && xmake` |
| `make test` | `xmake f -m debug --tests=y && xmake && xmake test` |
| `make dev` | `xmake f -m debug --dev=y && xmake` |
| `make fuzz` | `xmake f -m debug --fuzz=y --toolchain=clang && xmake` |
| `make clean` | `xmake clean`（構成もリセットするには `xmake f -c`） |
| `cmake --build build --target docs` | `xmake docs`（configure フラグは不要） |

</div>

オプションは CMake のものと対応しており、`CARQUET_` プレフィックスを除いた小文字で `--option=y|n` の形式です。自由に組み合わせられます：`xmake f -m release --shared=y --brotli=n --avx512=n`。

<div align="center">

| xmake オプション | デフォルト | 説明 |
|--------------|---------|-------------|
| `--dev` | n | テスト、サンプル、ベンチマーク、相互運用をビルド |
| `--tests` / `--examples` / `--benchmarks` / `--interop` | n | グループを個別にビルド |
| `--arrow_cpp_benchmark` | n | Arrow C++ 比較ベンチマーク（利用可能なら xmake リポジトリの Arrow を使用） |
| `--cli` | y | `carquet` CLI ツールをビルド |
| `--shared` | n | 静的ライブラリの代わりに共有ライブラリをビルド |
| `--openmp` | y | OpenMP によるカラムの並列読み込み（利用できない場合は自動的に無効化） |
| `--native_arch` | n | 最大性能のための `-march=native`（ホスト専用バイナリ） |
| `--sse` / `--avx` / `--avx2` / `--avx512` / `--neon` | y | SIMD 命令セット（自動検出） |
| `--sve` | n | ARM SVE（実験的） |
| `--brotli` | y | BROTLI コーデック（xmake リポジトリの libbrotli） |
| `--fuzz` | n | ファズターゲットをビルド（`--toolchain=clang` を使用）。続けて `--fuzz_engine=libFuzzer\|AFL`、`--fuzz_sanitizers=y\|n` |

</div>

<details>
<summary><b>Windows</b>（MSVC、clang-cl、MinGW-w64）</summary>

<br/>

MSVC（x64 と Win32）、clang-cl、MinGW-w64 GCC のいずれにも、静的・共有の両方で対応しています。`CMakePresets.json` には `msvc`、`msvc-shared`、`clang-cl`、`mingw` のプリセットがあります：

```powershell
# from a Developer PowerShell for VS (or with MinGW-w64 gcc + ninja on PATH for "mingw")
cmake --preset msvc
cmake --build --preset msvc
ctest --preset msvc
```

- 手動で構成する場合は、C コンパイラだけでなく C++ コンパイラも指定してください（例：`CC=clang-cl CXX=clang-cl`）。取得される zstd プロジェクトは C++ を有効にするため、指定しないと CMake が不一致のドライバを選んでしまいます。
- `-DCARQUET_BUILD_SHARED=ON` では `carquet.dll` とインポートライブラリ `carquet.lib`（MinGW では `libcarquet.dll` / `libcarquet.dll.a`）が得られます。利用側は `CARQUET_BUILD_SHARED` を定義する必要があります。`find_package(carquet)` と `carquet.pc` は自動で追加します。DLL は実行ファイルの隣か `PATH` 上に置いてください。
- `carquet_writer_get_buffer()` の出力など、carquet から受け取ったメモリは `free()` ではなく `carquet_free()` で解放してください。DLL とプログラムが異なる C ランタイムヒープ（Debug と Release の CRT、`/MT`、MinGW と MSVC）を使っている場合があります。
- ファイルパスには UTF-8 を使えます（非 ASCII の名前も動作します）。`carquet` CLI は Unicode の引数を受け付け、コンソールに UTF-8 で出力します。
- OpenMP 付きの MinGW ビルドには実行時に `libgomp-1.dll` と `libwinpthread-1.dll` が必要です。MSVC ビルドには `vcomp140.dll`（Visual C++ 再頒布可能パッケージに含まれる）が必要です。その依存のないビルドには `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON` を渡してください。
- Windows Defender の機械学習ヒューリスティックが、`test_encoding_roundtrip.exe` と `test_fuzz_regressions.exe` を `Trojan:Win64/CobaltStrike.RDH!MTB` として隔離することがあります（埋め込まれたバイナリのテストデータによる誤検知で、ctest はこれらを「Not Run」と報告します）。スイート全体を実行するには、ビルドディレクトリをスキャン対象から除外してください。

</details>

<details>
<summary><b>独自の zstd / zlib / lz4 / brotli を使う</b>（より大きな CMake プロジェクトへ carquet を組み込む場合）</summary>

<br/>

carquet を `add_subdirectory()` または `FetchContent` で取り込むと、各圧縮ライブラリは次の順序で解決されます：

1. `CARQUET_ZSTD_TARGET`、`CARQUET_ZLIB_TARGET`、`CARQUET_LZ4_TARGET`、`CARQUET_BROTLI_TARGET` で指定されたターゲット（設定されている場合）。
2. システムにインストールされたコピー（`CARQUET_BUNDLE_DEPS` が ON の場合はスキップ）。
3. carquet 自身が取得してビルドするコピー。プロジェクトが既にそのライブラリを通常のターゲット名（`libzstd_static`、`zlibstatic`、`lz4_static`）でビルドしている場合、carquet は 2 つ目のコピーを取得する代わりにそのターゲットを再利用します。

したがって、これらのライブラリをベンダリングしておりシステムにコピーがないプロジェクトでは、設定は不要です。明示的に選択するには、ターゲットを名指しします：

```cmake
set(CARQUET_ZLIB_TARGET zlibstatic)
add_subdirectory(carquet)
```

名指しされたターゲットは検索も取得も行わずそのままリンクされ、ターゲットではない名前は暗黙のフォールバックではなく configure エラーになります。ターゲットはインポート済みでもツリー内ビルドでも、静的でも共有でもかまいませんが、インクルードディレクトリを usage requirement として持っている必要があります。

</details>

<details>
<summary><b>テスト、サニタイザ、API ドキュメント</b></summary>

<br/>

```bash
make test                                    # Debug build + ctest
make dev && ctest --test-dir build           # everything, including examples and interop programs
cmake -B build -DCARQUET_BUILD_DOCS=ON && cmake --build build --target docs   # Doxygen → build/docs/html/
```

[CONTRIBUTING.md](CONTRIBUTING.md) に、プルリクエストごとのゲート（テスト、サニタイザ、ファジング、相互運用テスト、ベンチマーク）が記載されています。

</details>

<a id="ai-coding-agents"></a>

<details>
<summary><b>AI コーディングエージェント</b>（Claude Code と Codex 向けのすぐに使えるスキル）</summary>

<br/>

[`.agents/skills/carquet/`](.agents/skills/carquet/) は、コーディングエージェントに carquet をプロジェクトへ統合する方法を教える [Agent Skill](https://agentskills.io) です：ビルドの配線（CMake、FetchContent、pkg-config、xmake）、何にどの API を使うか、完全なレシピ、レベル / null ビットマップ / ライフタイムのルール、型マッピング、よくある落とし穴とその対処法。自分のリポジトリにコピーまたはリンクすれば、エージェントが自動的に認識します：

```bash
mkdir -p .claude/skills && cp -r path/to/carquet/.agents/skills/carquet .claude/skills/   # Claude Code
mkdir -p .agents/skills && cp -r path/to/carquet/.agents/skills/carquet .agents/skills/   # Codex CLI
ln -s ../../third_party/carquet/.agents/skills/carquet .claude/skills/carquet               # vendored: stays in sync
```

同じファイルは個人用スキル（`~/.claude/skills/`、`~/.codex/skills/`）としても機能します。

</details>

<br/>

---

<!-- ────────────────────────────  C API  ──────────────────────────── -->

## C API

以下に書き込みと読み込みの例を示します。それ以外はすべて [`docs/` のマニュアル](docs/README.md)で扱っています。

<br/>

### Parquet ファイルの書き込み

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

### Parquet ファイルの読み込み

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

### その他のレシピ

フラットな読み書き以外はすべてマニュアルにあります。各ページは実行可能なサンプルにリンクしています：

<div align="center">

| やりたいこと | 参照先 |
|---|---|
| nullable カラム、行グループ、バッファ出力 | [`docs/writing.md`](docs/writing.md) |
| リスト、マップ、グループ、定義/反復レベル | [`docs/nested-data.md`](docs/nested-data.md) |
| カラム射影、統計、メタデータの検査 | [`docs/reading.md`](docs/reading.md) |
| 述語プッシュダウン、ページレベルのフィルタリング | [`docs/reading.md`](docs/reading.md) |
| 既存ファイルへの行グループの追記 | [`docs/writing.md`](docs/writing.md#append-to-an-existing-file) |
| 圧縮、カスタムコーデック、ライターのチューニング | [`docs/writing.md`](docs/writing.md), [`docs/performance.md`](docs/performance.md) |
| mmap、ゼロコピー、プリバッファリング、I/O 結合 | [`docs/performance.md`](docs/performance.md) |
| エラーコードと復旧のヒント | [`docs/error-handling.md`](docs/error-handling.md) |

</div>

<br/>

### API リファレンス

完全な API は [`include/carquet/carquet.h`](include/carquet/carquet.h) にあります。主な型：

<div align="center">

| 型 | 用途 |
|------|---------|
| `carquet_reader_t` | ファイルリーダー（パス、`FILE*`、またはメモリバッファから開く） |
| `carquet_writer_t` | ファイルライター |
| `carquet_batch_reader_t` | 高レベルのバッチ反復 |
| `carquet_schema_t` | スキーマの定義とイントロスペクション |
| `carquet_error_t` | 詳細なエラー情報（コード、メッセージ、ソース位置、復旧のヒント） |

</div>

[マニュアル](docs/README.md)は、どの API をいつ使うべきかを説明しています。ソースのレイアウトとアーキテクチャは [CONTRIBUTING.md](CONTRIBUTING.md) に記載されています。ブラウズ可能な HTML リファレンスは Doxygen でヘッダーから生成できます。[ビルド構成](#ビルド構成)の *テスト、サニタイザ、API ドキュメント* を参照してください。

<details>
<summary><b>サンプルアプリケーション：MetricStore</b>（<code>mocklib/</code>）</summary>

<br/>

[`mocklib/`](mocklib/) は **MetricStore** という、carquet 上に構築された完全で自己完結したサンプルアプリケーションです。実際の使用例のリファレンスとしても、公開 API のエンドツーエンド統合テストとしても役立ちます。

時系列テレメトリストア（イベントを取り込み、検査してクエリする）をモデル化しており、その過程で **carquet の公開関数 143 個のうち 117 個（約 82 %）** を使用します：

- **書き込み側**：論理型を使ったスキーマ構築、カラムごとのエンコーディング / 圧縮 / ブルームフィルタ調整、ページインデックスと統計
- **読み込み側**：カラム射影、述語プッシュダウン、ページレベルのフィルタリング、ブルームフィルタによるメンバーシップ判定、Arrow C Data Interface ブリッジ、ネストした `LIST` の再構築、バッファ/追記 I/O、メタデータのイントロスペクション

下流のプロジェクトと同じ方法で carquet をリンクし（`find_package(carquet)` / `add_subdirectory`）、自己検証するラウンドトリップテストを同梱し、`write_sample` バイナリは外部検査用のファイルを出力します。[`mocklib/README.md`](mocklib/README.md) を参照してください。

</details>

<br/>

---

<!-- ────────────────────────────  PYTHON API  ──────────────────────────── -->

## Python API

PyPI の `carquet` は上記の C 呼び出しのラッパーではありません。同じエンジン上に構築された、**Python らしい `pyarrow.parquet` 風の API**（`read_table`、`ParquetFile`、`ParquetWriter`、DNF `filters`）です。ホイールにはすべてのコーデックを組み込んだ C ライブラリが同梱されています。データは Arrow C Data Interface を通じて Python に渡されるため、デコード、展開、I/O は GIL なしで C の中で実行されます。**依存パッケージはありません**。読み取り結果は `carquet.Table` で、それ自体で Python の値、NumPy、pandas に変換でき、polars、DuckDB、PyArrow にはコピーなしで渡せます。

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

| やりたいこと | 使うもの |
|---|---|
| ファイル、ディレクトリ、バイト列、ファイルオブジェクトを読む | `cq.read_table`, `cq.read_pandas` |
| 大きなファイルをストリーミングする | `ParquetFile.iter_batches`, `cq.iter_batches` |
| 統計、ページインデックス、ブルームフィルタでプルーニングする | `filters=`（DNF、厳密な結果）、`ParquetFile.bloom_filter` |
| テーブル、DataFrame、polars、DuckDB の結果を書き込む | `cq.write_table`, `cq.ParquetWriter`（インクリメンタル、`append=True`） |
| pandas、NumPy、polars、DuckDB、PyArrow にデータを渡す | `t.to_pandas()`, `t.column("x").to_numpy()`, `polars.DataFrame(t)`, `pyarrow.table(t)` |
| データを読まずにファイルを検査する | `cq.read_metadata`, `cq.read_parquet_schema`, `cq.info`, `cq.validate` |

</div>

型は `pyarrow.parquet` と正確にラウンドトリップします（タイムゾーン、カテゴリカル、デシマル、large 型、ネストされたデータ）。完全なリファレンスは [`python/README.md`](python/README.md) にあります。

<br/>

---

<!-- ────────────────────────────  CLI ツール  ──────────────────────────── -->

## CLI ツール

Carquet には、Parquet ファイルの検査と C リーダーコードの生成を行うコマンドラインツールが付属しています。ライブラリと一緒にデフォルトでビルド・インストールされます。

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

典型的な使い方：

```bash
carquet schema data.parquet
carquet head -n 20 data.parquet
carquet stat data.parquet
carquet validate data.parquet
```

<br/>

### 行フィルタリング

`cat`、`count`、`head`、`tail`、`sample`、`export` は `-p / --filter EXPR` を受け付け、行述語をページレベルまでプッシュダウンします。カラムインデックスの min/max が述語に一致しうるページだけが展開されます。

```bash
carquet cat -p "price > 100 AND status = 'active'" data.parquet
carquet count --filter "id >= 1000" data.parquet
carquet export --filter "ts IS NOT NULL" -c id,ts data.parquet
```

文法は `column OP value [AND column OP value]...` で、`OP` ∈ {`=`, `==`, `!=`, `<>`, `<`, `<=`, `>`, `>=`} です。加えて `column IS NULL` / `column IS NOT NULL` が使えます。

> フィルタリングにはファイルにページインデックスが必要です（`write_page_index = true`）。

<br/>

### コード生成

任意の Parquet ファイルのスキーマから、完全でコンパイル可能な C リーダーを生成します：

```bash
carquet codegen -f data.parquet -o reader.c
# Generated: reader.c
# Compile:   clang -o reader reader.c -I.../include -L.../build -lcarquet ...

./reader                    # reads data.parquet (embedded as default)
./reader other.parquet      # override with a different file
```

<details>
<summary><b>codegen オプション</b></summary>

<br/>

<div align="center">

| フラグ | 説明 |
|------|-------------|
| `-f`, `--file FILE` | スキーマを調べる Parquet ファイル |
| `-o`, `--output FILE` | 出力ソースファイル（デフォルト：stdout） |
| `--mmap` | 生成コードでメモリマップド I/O を使用 |
| `--skeleton` | カスタムロジック用に空の `process_batch` を生成 |
| `-c`, `--columns COLS` | カンマ区切りのカラムフィルタ |
| `-b`, `--batch-size N` | バッチサイズ（デフォルト：1024） |

</div>

</details>

<br/>

---

<!-- ────────────────────────────  機能サポート  ──────────────────────────── -->

## Parquet 機能サポート

ライブラリが現在実装している内容を、領域別に示します。

<br/>

### フォーマット

<div align="center">

| 機能 | 状況 |
|---------|--------|
| 物理型 | ✓  全 8 種（BOOLEAN から FIXED_LEN_BYTE_ARRAY まで） |
| 論理型 | ✓  STRING, DATE, TIME, TIMESTAMP, DECIMAL, UUID, JSON, INTERVAL, FLOAT16, VARIANT, GEOMETRY, GEOGRAPHY |
| エンコーディング | ✓  PLAIN, RLE, DICTIONARY, DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY, BYTE_STREAM_SPLIT（読み書き） |
| データページバージョン | ✓  V1（デフォルト）と V2（読み書き） |
| 圧縮 | ✓  UNCOMPRESSED, SNAPPY, GZIP, LZ4（Hadoop フレーム、コーデック 5）, LZ4_RAW（コーデック 7）, ZSTD, BROTLI（`CARQUET_ENABLE_BROTLI`、デフォルト ON）。LZO は `carquet_register_codec()` 経由 |
| ネストされたスキーマ | ✓  定義/反復レベルを持つグループ、リスト、マップ。書き込み時の単一レベル LIST/MAP 自動シュレッディング（`carquet_writer_write_list_column`）と読み込み時の List 再構築。ネストされた `ARROW:schema` の出力 |
| 暗号化 | ✗ 未対応。暗号化フッターのファイル（`PARE`）は、明示的なメッセージ付きで `CARQUET_ERROR_NOT_IMPLEMENTED` として報告されます |

</div>

<details>
<summary><b>インデックスとプルーニング</b></summary>

<br/>

<div align="center">

| 機能 | 状況 |
|---------|--------|
| ブルームフィルタ | ✓  読み込み、書き込み、クエリ（`carquet_bloom_filter_check_*`）。行グループのプルーニングに自動的に利用 |
| ページインデックス | ✓  カラムインデックス + オフセットインデックス（読み書き + ページごとの統計アクセス） |
| 統計 | ✓  カラムチャンクごとの min/max/null 数。辞書カラムの正確な `distinct_count`。Parquet 2.9 SizeStatistics（非エンコードのバイト配列バイト数 + レベルヒストグラム） |
| 述語プッシュダウン | ✓  統計 + ブルームフィルタによる自動行グループプルーニング（コールバック不要）。カラムインデックスによるページレベルのフィルタリング（`carquet_batch_reader_set_page_filter`） |
| 地理空間統計 | ✓  GEOMETRY/GEOGRAPHY のカラムごとのバウンディングボックスとジオメトリ型（`carquet_reader_geospatial_statistics`） |
| カラム射影 | ✓  選択したカラムのみ読み込み |
| 行ウィンドウ | ✓  行の `[offset, limit)` スライスを読み込み、ページを丸ごとスキップ（`carquet_batch_reader_set_row_range`） |

</div>

</details>

<details>
<summary><b>I/O と拡張性</b></summary>

<br/>

<div align="center">

| 機能 | 状況 |
|---------|--------|
| 追記 | ✓  既存ファイルへ行グループを追加（`carquet_writer_open_append`） |
| カスタムコーデック | ✓  コーデックスロットごとにカスタムの圧縮/展開実装を登録（`carquet_register_codec`） |
| キー・バリューメタデータ | ✓  任意のフッターメタデータの読み書き |
| フィールドごとのメタデータ | ✓  `ARROW:schema` 経由の Arrow `Field.custom_metadata`（変数ラベル/説明）（読み書き） |
| カラムごとのオプション | ✓  カラムごとのエンコーディング、圧縮、統計、ブルームフィルタ |
| バッファライター | ✓  Parquet をメモリ内バッファへ書き込み |
| CRC32 | ✓  ページレベルの検証（ARM ではハードウェアアクセラレーション） |
| メモリマップド I/O | ✓  非圧縮 PLAIN データのゼロコピー読み込み |
| 辞書保持読み込み | ✓  マテリアライズされた値の代わりに RLE インデックス + 辞書を返す（`preserve_dictionaries`、`carquet_row_batch_column_dictionary`） |
| I/O 結合 | ✓  複数カラムの読み込みを単一の I/O でプリバッファ |
| 投機的フッター読み込み | ✓  ほとんどのファイルで単一 I/O でのオープン |
| OpenMP 並列読み込み | ✓  利用可能な場合 |
| 並列書き込み | ✓  カラム横断のページレベル並列エンコード/圧縮（OpenMP）+ バックグラウンドの行グループ I/O（`async_io`） |

</div>

</details>

<br/>

---

<!-- ────────────────────────────  相互運用性  ──────────────────────────── -->

## 相互運用性

Carquet のファイルは、PyArrow、DuckDB、Spark、およびあらゆる Parquet リーダーと完全に互換です。

```python
import pyarrow.parquet as pq
table = pq.read_table("carquet_output.parquet")  # just works
```

```sql
-- DuckDB
SELECT * FROM read_parquet('carquet_output.parquet');
```

<details>
<summary><b>相互運用テストスイート</b></summary>

<br/>

双方向のラウンドトリップ（C が書き Python が読む、およびその逆）：

```bash
cmake -B build -DCARQUET_BUILD_INTEROP=ON && cmake --build build
python3 interop/run_interop.py
```

大きなマルチ行グループ Snappy ファイル（多数の行グループ、幅広い `BYTE_ARRAY` カラム、2 GiB を超えるページオフセット）には専用のジェネレータがあり、PyArrow でファイルを構築して carquet がすべてのページをデコードできることを確認します：

```bash
CARQUET_BIN=build/carquet python3 interop/snappy_multi_rowgroup.py --rows 150000 --row-groups 92
```

</details>

<br/>

---

<!-- ────────────────────────────  コントリビューションとライセンス  ──────────────────────────── -->

## コントリビューション、引用、ライセンス

- **コントリビューション**：[CONTRIBUTING.md](CONTRIBUTING.md) に、セットアップ、コードスタイル、プルリクエストごとのゲート（テスト、サニタイザ、ファジング、相互運用テスト、ベンチマーク）が記載されています。リリースノートは [CHANGELOG.md](CHANGELOG.md) にあります。
- **引用**：[`CITATION.cff`](CITATION.cff) を同梱しています。GitHub の「Cite this repository」ボタンで BibTeX または APA 形式に整形できます。
- **ライセンス**：MIT、[LICENSE](LICENSE) を参照してください。
