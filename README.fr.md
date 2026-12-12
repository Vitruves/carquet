<h1 align="center">
  <img src="res/img/carquet_banner.png" alt="Carquet" width="840" />
</h1>

<p align="center">
  Une bibliothèque C pure et rapide pour lire et écrire des fichiers Apache Parquet.
</p>

<p align="center">
  <a href="https://vitruves.github.io/carquet/"><img src="https://img.shields.io/badge/Website-vitruves.github.io%2Fcarquet-2a78d6?style=for-the-badge" alt="Site web" /></a>
</p>

<p align="center">
  <a href="https://github.com/Vitruves/carquet/actions/workflows/cpp.yml"><img src="https://github.com/Vitruves/carquet/actions/workflows/cpp.yml/badge.svg" alt="Compilation" /></a>
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-blue" alt="Plateforme" />
  <img src="https://img.shields.io/badge/C-C11-blue" alt="Norme C" />
  <a href="https://github.com/Vitruves/carquet/releases"><img src="https://img.shields.io/github/v/release/Vitruves/carquet?color=blue" alt="Version" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="Licence" /></a>
  <a href="https://github.com/Vitruves/carquet/graphs/traffic"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Vitruves/carquet/traffic/clones.json" alt="Clones" /></a>
  <br/>
  <a href="https://pypi.org/project/carquet/"><img src="https://img.shields.io/pypi/v/carquet?color=blue&label=pypi" alt="PyPI" /></a>
  <a href="https://pypi.org/project/carquet/"><img src="https://img.shields.io/pypi/pyversions/carquet" alt="Versions de Python" /></a>
  <a href="https://pepy.tech/projects/carquet"><img src="https://img.shields.io/pepy/dt/carquet?color=blue&label=pypi%20downloads" alt="Téléchargements PyPI" /></a>
  <img src="https://img.shields.io/badge/SIMD-SSE4.2%20%C2%B7%20AVX2%20%C2%B7%20AVX--512%20%C2%B7%20NEON%20%C2%B7%20SVE-eb6834" alt="SIMD" />
</p>

<p align="center">
  <a href="#points-forts">Points forts</a> &nbsp;·&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#configurations-de-compilation">Configurations de compilation</a> &nbsp;·&nbsp;
  <a href="#api-c">API C</a> &nbsp;·&nbsp;
  <a href="#api-python">API Python</a> &nbsp;·&nbsp;
  <a href="#outil-en-ligne-de-commande">CLI</a> &nbsp;·&nbsp;
  <a href="#fonctionnalités-parquet-prises-en-charge">Fonctionnalités</a> &nbsp;·&nbsp;
  <a href="docs/README.md">Manuel</a> &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

<p align="center">
  <a href="README.md">English</a> &nbsp;·&nbsp;
  <a href="README.zh-CN.md">简体中文</a> &nbsp;·&nbsp;
  <a href="README.ja.md">日本語</a> &nbsp;·&nbsp;
  <a href="README.ko.md">한국어</a> &nbsp;·&nbsp;
  <a href="README.de.md">Deutsch</a> &nbsp;·&nbsp;
  <b>Français</b> &nbsp;·&nbsp;
  <a href="README.pt-BR.md">Português (Brasil)</a>
</p>

<br/>

---

<!-- ────────────────────────────  POINTS FORTS  ──────────────────────────── -->

## Points forts

<div align="center">

| | |
|---|---|
| ⚡ **Rapide** | Écrit **2.4–11.2x plus vite** qu’Arrow C++ et lit les données compressées **1.7–2.6x plus vite** à partir du même fichier (Apple M3, 10 M de lignes) ; avec un codec, les lectures sont aussi **3.8–5.5x plus rapides** que celles de polars et **3.7–5.3x plus rapides** que celles de DuckDB. Les lectures non compressées sont servies directement depuis le mmap en **0.25 ms**. SIMD pour SSE4.2 / AVX2 / AVX-512 / NEON / SVE avec sélection à l’exécution. |
| 🪶 **Compacte** | C11 pur, une bibliothèque d’**environ 500 Ko** (Arrow C++ : plus de 50 Mo). Quatre dépendances de compression (zstd, zlib, lz4, brotli), récupérées automatiquement si elles manquent. Se compile en moins d’une minute avec un simple `make` ou `xmake`. |
| 📦 **Complète** | Tous les types physiques et encodages, Snappy / GZIP / LZ4 / ZSTD / Brotli, pages V1 + V2, schémas imbriqués à toute profondeur, filtres de Bloom, index de pages, élagage par statistiques, ajout. [Matrice complète ↓](#fonctionnalités-parquet-prises-en-charge) |
| 🔗 **Interopérable** | Fichiers lus par PyArrow, DuckDB et Spark sans configuration. Passerelle [Arrow C Data Interface](docs/reading.md#export-to-arrow-c-data-interface) sans dépendance (struct / list / map à toute profondeur) et une [API Python](#api-python) complète, sans dépendance. |
| 🛠 **Outillage** | CLI `carquet` pour inspecter, filtrer, exporter et valider des fichiers, plus `codegen` pour produire un lecteur C prêt à compiler. Un [skill pour agents](#ai-coding-agents) prêt à l’emploi pour Claude Code et Codex. |

</div>

<br/>

---

<!-- ────────────────────────────  BENCHMARKS  ──────────────────────────── -->

## Benchmarks

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="res/img/bench_10m_m3_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="res/img/bench_10m_m3_light.png">
    <img src="res/img/bench_10m_m3_light.png" alt="Temps d’écriture et de lecture pour 10 millions de lignes sur Apple M3 : carquet vs Arrow C++, PyArrow, fastparquet, polars et DuckDB, par codec" width="900">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="res/img/bench_10m_linux_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="res/img/bench_10m_linux_light.png">
    <img src="res/img/bench_10m_linux_light.png" alt="Temps d’écriture et de lecture pour 10 millions de lignes sous Linux (AMD EPYC 8124P) : carquet vs Arrow C++, PyArrow, fastparquet, polars et DuckDB, par codec" width="900">
  </picture>
</p>

<p align="center"><b><a href="https://vitruves.github.io/carquet/">Explorer le benchmark interactif sur le site web →</a></b><br/><sub>basculez entre lecture et écriture, et entre 100K, 1M et 10M de lignes</sub></p>

Accélération de carquet par rapport à Arrow C++ à 10 M de lignes (plus élevé = carquet plus rapide) :

<div align="center">

| | ARM · Apple M3 | | x86 · Windows (Haswell, MSVC) | | x86 · Linux (EPYC 8124P) | |
|---|---:|---:|---:|---:|---:|---:|
| **Codec** | **Écriture** | **Lecture** | **Écriture** | **Lecture** | **Écriture** | **Lecture** |
| snappy | **8.37x** | **3.25x** | **3.39x** | **1.17x** | **8.70x** | **3.68x** |
| zstd | **11.4x** | **3.65x** | **3.83x** | **1.13x** | **13.7x** | **2.80x** |
| lz4 | **8.56x** | **2.49x** | **2.96x** | **1.05x** | **8.91x** | **1.91x** |
| none | **2.57x** | **55.5x**\* | **2.10x** | **62.0x**\* | **5.16x** | **20.3x**\* |

</div>

<sub>\* Chemin mmap zéro-copie. Apple M3 : carquet 0.9.1 vs Arrow C++ 26.0.1 (2026-12-12). Linux : carquet 0.9.1 vs Arrow C++ 26.0.1 (2026-12-10, fichiers sur tmpfs). Windows : carquet 0.7.3 vs Arrow C++ 24.0.0 (2026-11-02), non remesuré depuis. Avec un codec, carquet encode de lui-même par dictionnaire les deux colonnes d’entiers, ce qu’Arrow C++ a pour consigne de ne pas faire ici (voir la méthodologie).</sub>

Les lectures compressées décodent chaque valeur, et sous Linux et macOS les deux bibliothèques utilisent les mêmes lz4 / zstd système : la vitesse des codecs est donc identique. La comparaison la plus équitable est la **lecture croisée du même fichier** (les deux bibliothèques lisent exactement le même fichier) : carquet est **1.7–2.6x plus rapide** qu’Arrow C++ sur M3 (2.3–4.7x plus rapide que polars), 1.6–3.2x sous Linux (1.1–4.5x plus rapide que polars) et 1.04–1.30x sur la VM Windows, dont les lectures à froid sont limitées par le disque virtuel.

<details>
<summary><b>Méthodologie des benchmarks</b></summary>

<br/>

Tous les benchmarks utilisent des données identiques (PRNG LCG déterministe), les mêmes row groups, le même niveau zstd et la même taille de page, la médiane tronquée de 11 à 51 itérations, avec purge du cache de pages de l’OS entre les phases d’écriture et de lecture et un temps de refroidissement entre les configurations. Schéma : 3 colonnes (INT64, DOUBLE, INT32). Comparé au lecteur Parquet bas niveau d’Arrow C++ (sans matérialisation en Arrow Table), à PyArrow, à fastparquet, au lecteur et à l’écrivain natifs (Rust) de polars et à ceux, natifs (C++), de DuckDB.

Encodages : carquet écrit avec ses réglages par défaut, à savoir PLAIN sans codec et, avec un codec, BYTE_STREAM_SPLIT pour la colonne DOUBLE et un dictionnaire sur une colonne d’entiers lorsqu’un échantillon du chunk indique que c’est rentable (les deux colonnes d’entiers ici) ; les sommes de contrôle de pages sont activées. Arrow C++, PyArrow et fastparquet tournent sans dictionnaire (BYTE_STREAM_SPLIT pour les doubles là où ils savent l’écrire), comme dans les versions précédentes de ce benchmark, leurs fichiers compressés sont donc plus gros que ceux de carquet ; polars et DuckDB choisissent eux-mêmes leurs encodages et encodent par dictionnaire les deux colonnes d’entiers, avec ou sans codec, ce qui explique que leurs fichiers non compressés soient 45% plus petits que ceux, en PLAIN, de carquet. Les tailles des fichiers figurent dans les tableaux.

Le cache de pages est purgé fichier par fichier : `posix_fadvise(DONTNEED)` sous Linux ; sous macOS et Windows, le fichier est copié sans mise en cache (`F_NOCACHE`, `FILE_FLAG_NO_BUFFERING`) et la copie le remplace (`benchmark/bench_purge_win32.h`). Sous Windows, carquet lie les zstd / lz4 qu’il compile lui-même et Arrow C++ ceux de conda-forge, la vitesse des codecs peut donc légèrement différer entre les deux.

Le benchmark de **lecture croisée du même fichier** est la comparaison la plus équitable : les deux bibliothèques lisent exactement le même fichier Parquet (écrit par l’une, lu par les deux). Cela élimine les différences de taille de pages, de choix d’encodage et de disposition des row groups.

Les **lectures non compressées** marquées d’un \* utilisent le **chemin mmap zéro-copie** de Carquet : pour les colonnes requises, de taille fixe, non compressées et encodées en PLAIN, le lecteur par lots renvoie des pointeurs directement dans le fichier mappé en mémoire, sans memcpy. Arrow matérialise toujours dans ses propres tampons. **Les chiffres de lecture compressée sont la mesure la plus représentative du débit de lecture de bout en bout.**

</details>

<details>
<summary><b>Résultats x86 complets</b> (AMD EPYC 8124P, Linux)</summary>

<br/>

*Carquet 0.9.1, AMD EPYC 8124P (16 cœurs / 32 threads @ 3.0GHz, Zen 4c, AVX-512), 128 Go de RAM, Ubuntu 26.04, GCC 15.2, Arrow C++ 26.0.1, PyArrow 26.0.1, fastparquet 2026.11.0, polars 2.2.0, DuckDB 2.0.1, ZSTD niveau 1, fichiers sur tmpfs, mesuré le 2026-12-10.*

#### 10 M de lignes vs Arrow C++

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow C++ | Ratio écr. | Lecture Carquet | Lecture Arrow C++ | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 244ms | **5.16x** | **1.57ms** | 31.8ms | **20.3x**\* | 190.7MB |
| snappy | **45.3ms** | 394ms | **8.70x** | **14.2ms** | 52.3ms | **3.68x** | 94.9MB |
| zstd | **45.2ms** | 619ms | **13.7x** | **15.1ms** | 42.4ms | **2.80x** | 91.2MB |
| lz4 | **43.3ms** | 386ms | **8.91x** | **16.8ms** | 32.0ms | **1.91x** | 95.0MB |

</div>

<br/>

#### 1 M de lignes vs Arrow C++

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow C++ | Ratio écr. | Lecture Carquet | Lecture Arrow C++ | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 24.1ms | **2.60x** | **0.22ms** | 3.25ms | **14.8x**\* | 19.1MB |
| snappy | **9.07ms** | 39.8ms | **4.39x** | **2.70ms** | 5.30ms | **1.96x** | 10.6MB |
| zstd | **10.2ms** | 61.8ms | **6.06x** | **2.93ms** | 4.36ms | **1.49x** | 9.74MB |
| lz4 | **8.88ms** | 39.0ms | **4.39x** | **2.79ms** | 4.13ms | **1.48x** | 10.6MB |

</div>

<br/>

#### 100 K lignes vs Arrow C++

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow C++ | Ratio écr. | Lecture Carquet | Lecture Arrow C++ | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.34ms | **2.21x** | **0.04ms** | 1.54ms | **38.5x**\* | 1.91MB |
| snappy | **2.21ms** | 3.93ms | **1.78x** | **0.53ms** | 4.21ms | **7.94x** | 1.06MB |
| zstd | **2.62ms** | 6.13ms | **2.34x** | **0.53ms** | 2.86ms | **5.40x** | 0.97MB |
| lz4 | **2.27ms** | 3.83ms | **1.69x** | **0.90ms** | 1.94ms | **2.16x** | 1.06MB |

</div>

<br/>

#### 10 M de lignes vs PyArrow

<div align="center">

| Codec | Écriture Carquet | Écriture PyArrow | Ratio écr. | Lecture Carquet | Lecture PyArrow | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 276ms | **5.84x** | **1.57ms** | 39.7ms | **25.3x**\* | 190.7MB |
| snappy | **45.3ms** | 426ms | **9.42x** | **14.2ms** | 135ms | **9.50x** | 94.9MB |
| zstd | **45.2ms** | 649ms | **14.4x** | **15.1ms** | 129ms | **8.56x** | 91.2MB |
| lz4 | **43.3ms** | 415ms | **9.59x** | **16.8ms** | 54.8ms | **3.26x** | 95.0MB |

</div>

<br/>

#### 1 M de lignes vs PyArrow

<div align="center">

| Codec | Écriture Carquet | Écriture PyArrow | Ratio écr. | Lecture Carquet | Lecture PyArrow | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 28.2ms | **3.04x** | **0.22ms** | 4.28ms | **19.5x**\* | 19.1MB |
| snappy | **9.07ms** | 43.1ms | **4.75x** | **2.70ms** | 8.52ms | **3.16x** | 10.6MB |
| zstd | **10.2ms** | 65.4ms | **6.41x** | **2.93ms** | 7.24ms | **2.47x** | 9.74MB |
| lz4 | **8.88ms** | 41.9ms | **4.71x** | **2.79ms** | 5.03ms | **1.80x** | 10.6MB |

</div>

<br/>

#### 100 K lignes vs PyArrow

<div align="center">

| Codec | Écriture Carquet | Écriture PyArrow | Ratio écr. | Lecture Carquet | Lecture PyArrow | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.73ms | **2.58x** | **0.04ms** | 1.17ms | **29.2x**\* | 1.91MB |
| snappy | **2.21ms** | 4.24ms | **1.92x** | **0.53ms** | 2.35ms | **4.43x** | 1.06MB |
| zstd | **2.62ms** | 6.55ms | **2.50x** | **0.53ms** | 2.89ms | **5.45x** | 0.97MB |
| lz4 | **2.27ms** | 4.16ms | **1.83x** | **0.90ms** | 1.26ms | **1.40x** | 1.06MB |

</div>

<br/>

#### 10 M de lignes vs fastparquet

<div align="center">

| Codec | Écriture Carquet | Écriture fastparquet | Ratio écr. | Lecture Carquet | Lecture fastparquet | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **47.2ms** | 197ms | **4.16x** | **1.57ms** | 85.6ms | **54.5x**\* | 190.7MB |
| snappy | **45.3ms** | 393ms | **8.68x** | **14.2ms** | 167ms | **11.8x** | 94.9MB |
| zstd | **45.2ms** | 652ms | **14.4x** | **15.1ms** | 281ms | **18.6x** | 91.2MB |
| lz4 | **43.3ms** | 371ms | **8.58x** | **16.8ms** | 107ms | **6.37x** | 95.0MB |

</div>

<br/>

#### 1 M de lignes vs fastparquet

<div align="center">

| Codec | Écriture Carquet | Écriture fastparquet | Ratio écr. | Lecture Carquet | Lecture fastparquet | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **9.27ms** | 23.1ms | **2.49x** | **0.22ms** | 7.61ms | **34.6x**\* | 19.1MB |
| snappy | **9.07ms** | 42.6ms | **4.70x** | **2.70ms** | 17.1ms | **6.35x** | 10.6MB |
| zstd | **10.2ms** | 67.1ms | **6.58x** | **2.93ms** | 27.5ms | **9.39x** | 9.74MB |
| lz4 | **8.88ms** | 40.3ms | **4.54x** | **2.79ms** | 9.96ms | **3.57x** | 10.6MB |

</div>

<br/>

#### 100 K lignes vs fastparquet

<div align="center">

| Codec | Écriture Carquet | Écriture fastparquet | Ratio écr. | Lecture Carquet | Lecture fastparquet | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **1.06ms** | 2.46ms | **2.32x** | **0.04ms** | 1.22ms | **30.5x**\* | 1.91MB |
| snappy | **2.21ms** | 4.51ms | **2.04x** | **0.53ms** | 2.26ms | **4.26x** | 1.06MB |
| zstd | **2.62ms** | 7.03ms | **2.68x** | **0.53ms** | 3.17ms | **5.98x** | 0.97MB |
| lz4 | **2.27ms** | 4.57ms | **2.01x** | **0.90ms** | 1.59ms | **1.77x** | 1.06MB |

</div>

<br/>

#### 10 M de lignes vs polars

<div align="center">

| Codec | Écriture Carquet | Écriture polars | Ratio écr. | Lecture Carquet | Lecture polars | Ratio lect. | Taille Carquet | Taille polars |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **47.2ms** | 79.0ms | **1.67x** | **1.57ms** | 48.0ms | **30.6x**\* | 190.7MB | 105.1MB |
| snappy | **45.3ms** | 77.6ms | **1.71x** | **14.2ms** | 45.2ms | **3.18x** | 94.9MB | 103.8MB |
| zstd | **45.2ms** | 83.6ms | **1.85x** | **15.1ms** | 63.2ms | **4.18x** | 91.2MB | 98.1MB |
| lz4 | **43.3ms** | 82.5ms | **1.91x** | **16.8ms** | 45.1ms | **2.69x** | 95.0MB | 104.2MB |

</div>

<br/>

#### 1 M de lignes vs polars

<div align="center">

| Codec | Écriture Carquet | Écriture polars | Ratio écr. | Lecture Carquet | Lecture polars | Ratio lect. | Taille Carquet | Taille polars |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **9.27ms** | 10.1ms | **1.09x** | **0.22ms** | 6.17ms | **28.0x**\* | 19.1MB | 12.6MB |
| snappy | **9.07ms** | 10.2ms | **1.12x** | **2.70ms** | 6.62ms | **2.45x** | 10.6MB | 11.5MB |
| zstd | **10.2ms** | 10.8ms | **1.06x** | **2.93ms** | 8.44ms | **2.88x** | 9.74MB | 10.1MB |
| lz4 | **8.88ms** | 10.5ms | **1.18x** | **2.79ms** | 6.92ms | **2.48x** | 10.6MB | 11.5MB |

</div>

<br/>

#### 100 K lignes vs polars

<div align="center">

| Codec | Écriture Carquet | Écriture polars | Ratio écr. | Lecture Carquet | Lecture polars | Ratio lect. | Taille Carquet | Taille polars |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.06ms** | 3.35ms | **3.16x** | **0.04ms** | 2.19ms | **54.8x**\* | 1.91MB | 1.26MB |
| snappy | **2.21ms** | 3.69ms | **1.67x** | **0.53ms** | 2.97ms | **5.60x** | 1.06MB | 1.15MB |
| zstd | **2.62ms** | 4.68ms | **1.79x** | **0.53ms** | 4.55ms | **8.58x** | 0.97MB | 1.01MB |
| lz4 | **2.27ms** | 3.72ms | **1.64x** | **0.90ms** | 3.00ms | **3.33x** | 1.06MB | 1.15MB |

</div>

<br/>

#### 10 M de lignes vs DuckDB

<div align="center">

| Codec | Écriture Carquet | Écriture DuckDB | Ratio écr. | Lecture Carquet | Lecture DuckDB | Ratio lect. | Taille Carquet | Taille DuckDB |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **47.2ms** | 340ms | **7.21x** | **1.57ms** | 38.3ms | **24.4x**\* | 190.7MB | 105.7MB |
| snappy | **45.3ms** | 302ms | **6.67x** | **14.2ms** | 44.2ms | **3.11x** | 94.9MB | 104.5MB |
| zstd | **45.2ms** | 320ms | **7.09x** | **15.1ms** | 51.2ms | **3.39x** | 91.2MB | 99.1MB |
| lz4 | **43.3ms** | 321ms | **7.41x** | **16.8ms** | 40.1ms | **2.39x** | 95.0MB | 104.9MB |

</div>

<br/>

#### 1 M de lignes vs DuckDB

<div align="center">

| Codec | Écriture Carquet | Écriture DuckDB | Ratio écr. | Lecture Carquet | Lecture DuckDB | Ratio lect. | Taille Carquet | Taille DuckDB |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **9.27ms** | 39.0ms | **4.21x** | **0.22ms** | 7.33ms | **33.3x**\* | 19.1MB | 16.1MB |
| snappy | **9.07ms** | 37.2ms | **4.10x** | **2.70ms** | 7.31ms | **2.71x** | 10.6MB | 12.4MB |
| zstd | **10.2ms** | 41.9ms | **4.11x** | **2.93ms** | 10.9ms | **3.73x** | 9.74MB | 9.92MB |
| lz4 | **8.88ms** | 40.5ms | **4.56x** | **2.79ms** | 8.07ms | **2.89x** | 10.6MB | 12.3MB |

</div>

<br/>

#### 100 K lignes vs DuckDB

<div align="center">

| Codec | Écriture Carquet | Écriture DuckDB | Ratio écr. | Lecture Carquet | Lecture DuckDB | Ratio lect. | Taille Carquet | Taille DuckDB |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **1.06ms** | 3.91ms | **3.69x** | **0.04ms** | 4.62ms | **115.5x**\* | 1.91MB | 1.61MB |
| snappy | **2.21ms** | 5.39ms | **2.44x** | **0.53ms** | 7.46ms | **14.1x** | 1.06MB | 1.23MB |
| zstd | **2.62ms** | 6.78ms | **2.59x** | **0.53ms** | 8.72ms | **16.5x** | 0.97MB | 0.99MB |
| lz4 | **2.27ms** | 5.43ms | **2.39x** | **0.90ms** | 6.44ms | **7.16x** | 1.06MB | 1.23MB |

</div>

<br/>

#### Lecture croisée du même fichier (10 M de lignes)

Les deux bibliothèques lisent le **même** fichier Parquet, la comparaison la plus équitable qui soit.

<div align="center">

| Codec | Écrivain | Lecture Carquet | Lecture Arrow C++ | Ratio |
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

#### Lecture croisée du même fichier vs polars (10 M de lignes)

Chaque bibliothèque lit le fichier écrit par le benchmark de carquet et celui que polars écrit avec ses propres réglages.

<div align="center">

| Codec | Écrivain | Lecture Carquet | Lecture polars | Ratio | Fichier |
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

\* Chemin mmap zéro-copie. fastparquet lit via pandas et ne sait écrire ni BYTE_STREAM_SPLIT ni sommes de contrôle de pages, ses lignes sont donc moins directement comparables.

polars utilise son propre lecteur et écrivain Parquet en Rust (`use_pyarrow=False`, son défaut) et DuckDB les siens en C++ (`COPY ... TO` depuis une table en mémoire, `read_parquet` récupéré sous forme de table Arrow), avec les mêmes données, la même taille de row group, le même niveau zstd et LZ4_RAW pour `lz4`. polars ne sait écrire ni BYTE_STREAM_SPLIT ni sommes de contrôle de pages ; tous deux choisissent eux-mêmes leurs encodages et encodent `id` et `category` par dictionnaire, avec ou sans codec. Sans codec, carquet conserve PLAIN, afin qu’un tel fichier soit lu directement depuis le mmap : il écrit alors 190.7 MB là où polars et DuckDB en écrivent 105 MB, et le temps d’une écriture non compressée suit le nombre d’octets qui passent par le système de fichiers. Les lectures sont comparées équitablement par le tableau de lecture croisée du même fichier.

</details>

<details>
<summary><b>Résultats ARM complets</b> (Apple M3, macOS)</summary>

<br/>

*Carquet 0.9.1, MacBook Air M3, 16 Go de RAM, macOS 26.5, Arrow C++ 26.0.1, PyArrow 26.0.1, fastparquet 2026.9.0, polars 2.1.0, DuckDB 2.0.0, Arrow Rust 60.2.0, parquet-go 0.33.1, Parquet Java 1.17.1, Parquet.Net 6.1.0, ZSTD niveau 1, mesuré le 2026-12-12. Rapport brut : [`site/bench.json`](site/bench.json).*

#### 10 M de lignes vs Arrow C++

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow C++ | Ratio écr. | Lecture Carquet | Lecture Arrow C++ | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 114ms | **2.57x** | **0.25ms** | 13.9ms | **55.5x**\* | 190.7MB |
| snappy | **27.7ms** | 232ms | **8.37x** | **6.77ms** | 22.0ms | **3.25x** | 94.9MB |
| zstd | **28.7ms** | 328ms | **11.4x** | **7.13ms** | 26.0ms | **3.65x** | 91.2MB |
| lz4 | **28.3ms** | 242ms | **8.56x** | **6.91ms** | 17.2ms | **2.49x** | 95.0MB |

</div>

<br/>

#### 1 M de lignes vs Arrow C++

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow C++ | Ratio écr. | Lecture Carquet | Lecture Arrow C++ | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 12.0ms | **2.25x** | **0.05ms** | 1.47ms | **29.4x**\* | 19.1MB |
| snappy | **3.98ms** | 24.4ms | **6.14x** | **0.85ms** | 2.31ms | **2.72x** | 9.77MB |
| zstd | **4.12ms** | 33.5ms | **8.12x** | **1.08ms** | 2.55ms | **2.36x** | 9.18MB |
| lz4 | **3.66ms** | 25.5ms | **6.96x** | **0.86ms** | 1.71ms | **1.99x** | 9.52MB |

</div>

<br/>

#### 100 K lignes vs Arrow C++

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow C++ | Ratio écr. | Lecture Carquet | Lecture Arrow C++ | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 1.61ms | **2.27x** | **0.02ms** | 0.22ms | **11.0x**\* | 1.91MB |
| snappy | **0.44ms** | 2.60ms | **5.91x** | **0.15ms** | 0.90ms | **6.00x** | 0.98MB |
| zstd | **0.62ms** | 3.61ms | **5.82x** | **0.23ms** | 1.05ms | **4.57x** | 0.92MB |
| lz4 | **0.38ms** | 2.77ms | **7.29x** | **0.13ms** | 0.63ms | **4.85x** | 0.95MB |

</div>

<br/>

#### 10 M de lignes vs PyArrow

<div align="center">

| Codec | Écriture Carquet | Écriture PyArrow | Ratio écr. | Lecture Carquet | Lecture PyArrow | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 165ms | **3.71x** | **0.25ms** | 24.2ms | **96.8x**\* | 190.7MB |
| snappy | **27.7ms** | 269ms | **9.71x** | **6.77ms** | 36.2ms | **5.35x** | 94.9MB |
| zstd | **28.7ms** | 382ms | **13.3x** | **7.13ms** | 38.6ms | **5.42x** | 91.2MB |
| lz4 | **28.3ms** | 288ms | **10.2x** | **6.91ms** | 27.1ms | **3.92x** | 95.0MB |

</div>

<br/>

#### 1 M de lignes vs PyArrow

<div align="center">

| Codec | Écriture Carquet | Écriture PyArrow | Ratio écr. | Lecture Carquet | Lecture PyArrow | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 17.1ms | **3.21x** | **0.05ms** | 2.59ms | **51.8x**\* | 19.1MB |
| snappy | **3.98ms** | 28.0ms | **7.03x** | **0.85ms** | 3.47ms | **4.08x** | 9.77MB |
| zstd | **4.12ms** | 38.9ms | **9.43x** | **1.08ms** | 3.88ms | **3.59x** | 9.18MB |
| lz4 | **3.66ms** | 29.4ms | **8.04x** | **0.86ms** | 2.84ms | **3.30x** | 9.52MB |

</div>

<br/>

#### 100 K lignes vs PyArrow

<div align="center">

| Codec | Écriture Carquet | Écriture PyArrow | Ratio écr. | Lecture Carquet | Lecture PyArrow | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 2.04ms | **2.87x** | **0.02ms** | 0.25ms | **12.5x**\* | 1.91MB |
| snappy | **0.44ms** | 2.87ms | **6.52x** | **0.15ms** | 0.66ms | **4.40x** | 0.98MB |
| zstd | **0.62ms** | 4.09ms | **6.60x** | **0.23ms** | 0.72ms | **3.13x** | 0.92MB |
| lz4 | **0.38ms** | 3.08ms | **8.11x** | **0.13ms** | 0.43ms | **3.31x** | 0.95MB |

</div>

<br/>

#### 10 M de lignes vs fastparquet

<div align="center">

| Codec | Écriture Carquet | Écriture fastparquet | Ratio écr. | Lecture Carquet | Lecture fastparquet | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **44.3ms** | 64.3ms | **1.45x** | **0.25ms** | 44.9ms | **180x**\* | 190.7MB |
| snappy | **27.7ms** | 199ms | **7.18x** | **6.77ms** | 101ms | **14.8x** | 94.9MB |
| zstd | **28.7ms** | 318ms | **11.1x** | **7.13ms** | 186ms | **26.0x** | 91.2MB |
| lz4 | **28.3ms** | 237ms | **8.38x** | **6.91ms** | 53.0ms | **7.66x** | 95.0MB |

</div>

<br/>

#### 1 M de lignes vs fastparquet

<div align="center">

| Codec | Écriture Carquet | Écriture fastparquet | Ratio écr. | Lecture Carquet | Lecture fastparquet | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **5.33ms** | 7.64ms | **1.43x** | **0.05ms** | 2.93ms | **58.6x**\* | 19.1MB |
| snappy | **3.98ms** | 22.1ms | **5.57x** | **0.85ms** | 10.1ms | **11.8x** | 9.77MB |
| zstd | **4.12ms** | 33.6ms | **8.17x** | **1.08ms** | 18.1ms | **16.7x** | 9.18MB |
| lz4 | **3.66ms** | 21.7ms | **5.94x** | **0.86ms** | 5.08ms | **5.91x** | 9.52MB |

</div>

<br/>

#### 100 K lignes vs fastparquet

<div align="center">

| Codec | Écriture Carquet | Écriture fastparquet | Ratio écr. | Lecture Carquet | Lecture fastparquet | Ratio lect. | Taille |
|-------|--------------|---------|---------|-------------|---------|---------|------|
| none | **0.71ms** | 1.04ms | **1.46x** | **0.02ms** | 0.54ms | **27.0x**\* | 1.91MB |
| snappy | **0.44ms** | 2.38ms | **5.41x** | **0.15ms** | 1.21ms | **8.07x** | 0.98MB |
| zstd | **0.62ms** | 3.47ms | **5.60x** | **0.23ms** | 2.08ms | **9.04x** | 0.92MB |
| lz4 | **0.38ms** | 2.30ms | **6.05x** | **0.13ms** | 0.73ms | **5.62x** | 0.95MB |

</div>

<br/>

#### 10 M de lignes vs polars

<div align="center">

| Codec | Écriture Carquet | Écriture polars | Ratio écr. | Lecture Carquet | Lecture polars | Ratio lect. | Taille Carquet | Taille polars |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 44.3ms | **36.1ms** | 0.82x | **0.25ms** | 23.5ms | **94.0x**\* | 190.7MB | 105.1MB |
| snappy | **27.7ms** | 36.0ms | **1.30x** | **6.77ms** | 26.7ms | **3.95x** | 94.9MB | 103.8MB |
| zstd | **28.7ms** | 45.6ms | **1.59x** | **7.13ms** | 37.5ms | **5.26x** | 91.2MB | 98.1MB |
| lz4 | **28.3ms** | 38.1ms | **1.35x** | **6.91ms** | 27.1ms | **3.92x** | 95.0MB | 104.2MB |

</div>

<br/>

#### 1 M de lignes vs polars

<div align="center">

| Codec | Écriture Carquet | Écriture polars | Ratio écr. | Lecture Carquet | Lecture polars | Ratio lect. | Taille Carquet | Taille polars |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 5.33ms | **4.45ms** | 0.83x | **0.05ms** | 2.67ms | **53.4x**\* | 19.1MB | 12.6MB |
| snappy | **3.98ms** | 4.21ms | **1.06x** | **0.85ms** | 2.80ms | **3.29x** | 9.77MB | 11.5MB |
| zstd | **4.12ms** | 5.38ms | **1.31x** | **1.08ms** | 3.84ms | **3.56x** | 9.18MB | 10.1MB |
| lz4 | **3.66ms** | 4.42ms | **1.21x** | **0.86ms** | 2.80ms | **3.26x** | 9.52MB | 11.5MB |

</div>

<br/>

#### 100 K lignes vs polars

<div align="center">

| Codec | Écriture Carquet | Écriture polars | Ratio écr. | Lecture Carquet | Lecture polars | Ratio lect. | Taille Carquet | Taille polars |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | 0.71ms | **0.68ms** | 0.96x | **0.02ms** | 0.32ms | **16.0x**\* | 1.91MB | 1.26MB |
| snappy | **0.44ms** | 0.88ms | **2.00x** | **0.15ms** | 0.44ms | **2.93x** | 0.98MB | 1.15MB |
| zstd | **0.62ms** | 1.03ms | **1.66x** | **0.23ms** | 1.07ms | **4.65x** | 0.92MB | 1.01MB |
| lz4 | **0.38ms** | 0.95ms | **2.50x** | **0.13ms** | 0.43ms | **3.31x** | 0.95MB | 1.15MB |

</div>

<br/>

#### 10 M de lignes vs DuckDB

<div align="center">

| Codec | Écriture Carquet | Écriture DuckDB | Ratio écr. | Lecture Carquet | Lecture DuckDB | Ratio lect. | Taille Carquet | Taille DuckDB |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 112ms | **2.52x** | **0.25ms** | 23.3ms | **93.2x**\* | 190.7MB | 105.7MB |
| snappy | **27.7ms** | 112ms | **4.02x** | **6.77ms** | 25.3ms | **3.74x** | 94.9MB | 104.5MB |
| zstd | **28.7ms** | 127ms | **4.41x** | **7.13ms** | 36.6ms | **5.14x** | 91.2MB | 99.1MB |
| lz4 | **28.3ms** | 116ms | **4.09x** | **6.91ms** | 25.4ms | **3.67x** | 95.0MB | 104.9MB |

</div>

<br/>

#### 1 M de lignes vs DuckDB

<div align="center">

| Codec | Écriture Carquet | Écriture DuckDB | Ratio écr. | Lecture Carquet | Lecture DuckDB | Ratio lect. | Taille Carquet | Taille DuckDB |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 9.92ms | **1.86x** | **0.05ms** | 2.90ms | **58.0x**\* | 19.1MB | 16.1MB |
| snappy | **3.98ms** | 10.2ms | **2.55x** | **0.85ms** | 3.58ms | **4.21x** | 9.77MB | 12.3MB |
| zstd | **4.12ms** | 11.4ms | **2.77x** | **1.08ms** | 5.19ms | **4.81x** | 9.18MB | 9.92MB |
| lz4 | **3.66ms** | 10.7ms | **2.93x** | **0.86ms** | 3.11ms | **3.62x** | 9.52MB | 12.3MB |

</div>

<br/>

#### 100 K lignes vs DuckDB

<div align="center">

| Codec | Écriture Carquet | Écriture DuckDB | Ratio écr. | Lecture Carquet | Lecture DuckDB | Ratio lect. | Taille Carquet | Taille DuckDB |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 1.84ms | **2.59x** | **0.02ms** | 0.58ms | **29.0x**\* | 1.91MB | 1.61MB |
| snappy | **0.44ms** | 2.50ms | **5.68x** | **0.15ms** | 0.98ms | **6.53x** | 0.98MB | 1.23MB |
| zstd | **0.62ms** | 3.59ms | **5.79x** | **0.23ms** | 1.65ms | **7.17x** | 0.92MB | 0.99MB |
| lz4 | **0.38ms** | 2.83ms | **7.45x** | **0.13ms** | 0.72ms | **5.54x** | 0.95MB | 1.23MB |

</div>

<br/>

#### 10 M de lignes vs Arrow Rust

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow Rust | Ratio écr. | Lecture Carquet | Lecture Arrow Rust | Ratio lect. | Taille Carquet | Taille Arrow Rust |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 134ms | **3.03x** | **0.25ms** | 21.8ms | **87.1x**\* | 190.7MB | 105.1MB |
| snappy | **27.7ms** | 148ms | **5.32x** | **6.77ms** | 26.1ms | **3.86x** | 94.9MB | 94.9MB |
| zstd | **28.7ms** | 167ms | **5.80x** | **7.13ms** | 30.4ms | **4.27x** | 91.2MB | 91.2MB |
| lz4 | **28.3ms** | 148ms | **5.22x** | **6.91ms** | 27.8ms | **4.03x** | 95.0MB | 94.9MB |

</div>

<br/>

#### 1 M de lignes vs Arrow Rust

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow Rust | Ratio écr. | Lecture Carquet | Lecture Arrow Rust | Ratio lect. | Taille Carquet | Taille Arrow Rust |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 19.3ms | **3.62x** | **0.05ms** | 1.80ms | **36.0x**\* | 19.1MB | 12.6MB |
| snappy | **3.98ms** | 22.5ms | **5.66x** | **0.85ms** | 3.76ms | **4.42x** | 9.77MB | 10.6MB |
| zstd | **4.12ms** | 27.1ms | **6.58x** | **1.08ms** | 4.63ms | **4.29x** | 9.18MB | 9.74MB |
| lz4 | **3.66ms** | 22.9ms | **6.26x** | **0.86ms** | 3.16ms | **3.67x** | 9.52MB | 10.6MB |

</div>

<br/>

#### 100 K lignes vs Arrow Rust

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow Rust | Ratio écr. | Lecture Carquet | Lecture Arrow Rust | Ratio lect. | Taille Carquet | Taille Arrow Rust |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 2.18ms | **3.07x** | **0.02ms** | 0.18ms | **9.00x**\* | 1.91MB | 1.27MB |
| snappy | **0.44ms** | 2.50ms | **5.68x** | **0.15ms** | 0.38ms | **2.53x** | 0.98MB | 1.06MB |
| zstd | **0.62ms** | 2.80ms | **4.52x** | **0.23ms** | 0.47ms | **2.04x** | 0.92MB | 0.97MB |
| lz4 | **0.38ms** | 2.64ms | **6.95x** | **0.13ms** | 0.32ms | **2.46x** | 0.95MB | 1.06MB |

</div>

<br/>

#### 10 M de lignes vs parquet-go

<div align="center">

| Codec | Écriture Carquet | Écriture parquet-go | Ratio écr. | Lecture Carquet | Lecture parquet-go | Ratio lect. | Taille Carquet | Taille parquet-go |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 118ms | **2.66x** | **0.25ms** | 780ms | **3121x**\* | 190.7MB | 190.8MB |
| snappy | **27.7ms** | 363ms | **13.1x** | **6.77ms** | 835ms | **123x** | 94.9MB | 133.1MB |
| zstd | **28.7ms** | 374ms | **13.0x** | **7.13ms** | 844ms | **118x** | 91.2MB | 107.1MB |
| lz4 | **28.3ms** | 334ms | **11.8x** | **6.91ms** | 797ms | **115x** | 95.0MB | 129.4MB |

</div>

<br/>

#### 1 M de lignes vs parquet-go

<div align="center">

| Codec | Écriture Carquet | Écriture parquet-go | Ratio écr. | Lecture Carquet | Lecture parquet-go | Ratio lect. | Taille Carquet | Taille parquet-go |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 11.3ms | **2.12x** | **0.05ms** | 81.4ms | **1627x**\* | 19.1MB | 19.1MB |
| snappy | **3.98ms** | 36.6ms | **9.19x** | **0.85ms** | 87.0ms | **102x** | 9.77MB | 13.3MB |
| zstd | **4.12ms** | 37.2ms | **9.02x** | **1.08ms** | 87.3ms | **80.8x** | 9.18MB | 10.7MB |
| lz4 | **3.66ms** | 33.0ms | **9.02x** | **0.86ms** | 83.3ms | **96.9x** | 9.52MB | 13.0MB |

</div>

<br/>

#### 100 K lignes vs parquet-go

<div align="center">

| Codec | Écriture Carquet | Écriture parquet-go | Ratio écr. | Lecture Carquet | Lecture parquet-go | Ratio lect. | Taille Carquet | Taille parquet-go |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 1.50ms | **2.11x** | **0.02ms** | 11.2ms | **560x**\* | 1.91MB | 1.91MB |
| snappy | **0.44ms** | 3.80ms | **8.64x** | **0.15ms** | 11.7ms | **77.9x** | 0.98MB | 1.33MB |
| zstd | **0.62ms** | 3.95ms | **6.37x** | **0.23ms** | 11.9ms | **51.8x** | 0.92MB | 1.07MB |
| lz4 | **0.38ms** | 3.46ms | **9.11x** | **0.13ms** | 11.6ms | **88.9x** | 0.95MB | 1.30MB |

</div>

<br/>

#### 10 M de lignes vs Parquet Java

<div align="center">

| Codec | Écriture Carquet | Écriture Parquet Java | Ratio écr. | Lecture Carquet | Lecture Parquet Java | Ratio lect. | Taille Carquet | Taille Parquet Java |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 914ms | **20.6x** | **0.25ms** | 612ms | **2449x**\* | 190.7MB | 104.1MB |
| snappy | **27.7ms** | 1107ms | **40.0x** | **6.77ms** | 624ms | **92.2x** | 94.9MB | 94.5MB |
| zstd | **28.7ms** | 1150ms | **40.1x** | **7.13ms** | 623ms | **87.4x** | 91.2MB | 92.4MB |
| lz4 | **28.3ms** | 1094ms | **38.6x** | **6.91ms** | 628ms | **90.8x** | 95.0MB | 94.4MB |

</div>

<br/>

#### 1 M de lignes vs Parquet Java

<div align="center">

| Codec | Écriture Carquet | Écriture Parquet Java | Ratio écr. | Lecture Carquet | Lecture Parquet Java | Ratio lect. | Taille Carquet | Taille Parquet Java |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 112ms | **21.0x** | **0.05ms** | 61.6ms | **1231x**\* | 19.1MB | 11.7MB |
| snappy | **3.98ms** | 126ms | **31.8x** | **0.85ms** | 69.4ms | **81.6x** | 9.77MB | 10.1MB |
| zstd | **4.12ms** | 127ms | **30.9x** | **1.08ms** | 68.7ms | **63.6x** | 9.18MB | 9.56MB |
| lz4 | **3.66ms** | 121ms | **33.2x** | **0.86ms** | 66.8ms | **77.6x** | 9.52MB | 10.1MB |

</div>

<br/>

#### 100 K lignes vs Parquet Java

<div align="center">

| Codec | Écriture Carquet | Écriture Parquet Java | Ratio écr. | Lecture Carquet | Lecture Parquet Java | Ratio lect. | Taille Carquet | Taille Parquet Java |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 12.4ms | **17.4x** | **0.02ms** | 7.68ms | **384x**\* | 1.91MB | 1.26MB |
| snappy | **0.44ms** | 15.8ms | **36.0x** | **0.15ms** | 9.18ms | **61.2x** | 0.98MB | 1.06MB |
| zstd | **0.62ms** | 14.8ms | **23.8x** | **0.23ms** | 9.76ms | **42.4x** | 0.92MB | 0.98MB |
| lz4 | **0.38ms** | 14.2ms | **37.5x** | **0.13ms** | 10.7ms | **82.1x** | 0.95MB | 1.06MB |

</div>

<br/>

#### 10 M de lignes vs Parquet.Net

<div align="center">

| Codec | Écriture Carquet | Écriture Parquet.Net | Ratio écr. | Lecture Carquet | Lecture Parquet.Net | Ratio lect. | Taille Carquet | Taille Parquet.Net |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **44.3ms** | 57.1ms | **1.29x** | **0.25ms** | 25.0ms | **100.0x**\* | 190.7MB | 190.7MB |
| snappy | **27.7ms** | 192ms | **6.93x** | **6.77ms** | 101ms | **14.9x** | 94.9MB | 134.2MB |
| zstd | **28.7ms** | 328ms | **11.4x** | **7.13ms** | 179ms | **25.1x** | 91.2MB | 102.5MB |
| lz4 | **28.3ms** | 227ms | **8.01x** | **6.91ms** | 69.5ms | **10.1x** | 95.0MB | 132.2MB |

</div>

<br/>

#### 1 M de lignes vs Parquet.Net

<div align="center">

| Codec | Écriture Carquet | Écriture Parquet.Net | Ratio écr. | Lecture Carquet | Lecture Parquet.Net | Ratio lect. | Taille Carquet | Taille Parquet.Net |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **5.33ms** | 6.38ms | **1.20x** | **0.05ms** | 2.11ms | **42.2x**\* | 19.1MB | 19.1MB |
| snappy | **3.98ms** | 23.9ms | **5.99x** | **0.85ms** | 10.7ms | **12.6x** | 9.77MB | 13.4MB |
| zstd | **4.12ms** | 34.3ms | **8.32x** | **1.08ms** | 26.2ms | **24.3x** | 9.18MB | 10.3MB |
| lz4 | **3.66ms** | 22.8ms | **6.22x** | **0.86ms** | 7.35ms | **8.55x** | 9.52MB | 13.2MB |

</div>

<br/>

#### 100 K lignes vs Parquet.Net

<div align="center">

| Codec | Écriture Carquet | Écriture Parquet.Net | Ratio écr. | Lecture Carquet | Lecture Parquet.Net | Ratio lect. | Taille Carquet | Taille Parquet.Net |
|-------|--------------|---------|---------|-------------|---------|---------|------|------|
| none | **0.71ms** | 0.87ms | **1.23x** | **0.02ms** | 0.34ms | **17.0x**\* | 1.91MB | 1.91MB |
| snappy | **0.44ms** | 2.55ms | **5.80x** | **0.15ms** | 1.56ms | **10.4x** | 0.98MB | 1.34MB |
| zstd | **0.62ms** | 6.44ms | **10.4x** | **0.23ms** | 3.01ms | **13.1x** | 0.92MB | 1.03MB |
| lz4 | **0.38ms** | 2.46ms | **6.47x** | **0.13ms** | 1.01ms | **7.77x** | 0.95MB | 1.32MB |

</div>

<br/>

#### Lecture croisée du même fichier (10 M de lignes)

Les deux bibliothèques lisent le **même** fichier Parquet, la comparaison la plus équitable qui soit.

<div align="center">

| Codec | Écrivain | Lecture Carquet | Lecture Arrow C++ | Ratio |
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

#### Lecture croisée du même fichier vs polars (10 M de lignes)

Chaque bibliothèque lit le fichier écrit par le benchmark de carquet et celui que polars écrit avec ses propres réglages.

<div align="center">

| Codec | Écrivain | Lecture Carquet | Lecture polars | Ratio | Fichier |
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

\* Chemin mmap zéro-copie. fastparquet lit via pandas et ne sait écrire ni BYTE_STREAM_SPLIT ni sommes de contrôle de pages, ses lignes sont donc moins directement comparables.

polars utilise son propre lecteur et écrivain Parquet en Rust (`use_pyarrow=False`, son défaut) et DuckDB les siens en C++ (`COPY ... TO` depuis une table en mémoire, `read_parquet` récupéré sous forme de table Arrow), avec les mêmes données, la même taille de row group, le même niveau zstd et LZ4_RAW pour `lz4`. polars ne sait écrire ni BYTE_STREAM_SPLIT ni sommes de contrôle de pages ; tous deux choisissent eux-mêmes leurs encodages et encodent `id` et `category` par dictionnaire, avec ou sans codec. Sans codec, carquet conserve PLAIN, afin qu’un tel fichier soit lu directement depuis le mmap : il écrit alors 190.7 MB là où polars et DuckDB en écrivent 105 MB, et le temps d’une écriture non compressée suit le nombre d’octets qui passent par le système de fichiers. Les lectures sont comparées équitablement par le tableau de lecture croisée du même fichier.

</details>

<details>
<summary><b>Résultats Windows complets</b> (VM Intel Haswell, MSVC)</summary>

<br/>

*Carquet 0.7.3 compilé avec MSVC 19.44 (x64 Release, OpenMP), VM OpenStack à 4 vCPU (Intel Haswell, 3.1 GHz), 14.6 Go de RAM, disque SAS virtuel, Windows Server 2025, Arrow C++ 24.0.0 (conda-forge), ZSTD niveau 1, mesuré le 2026-11-02. Les lectures à froid vont jusqu’au disque virtuel, ce qui resserre les ratios de lecture ; les écritures et le chemin zéro-copie sont limités par le CPU.*

#### 10 M de lignes vs Arrow C++

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow C++ | Ratio écr. | Lecture Carquet | Lecture Arrow C++ | Ratio lect. | Taille |
|-------|--------------|-----------------|---------|-------------|----------------|---------|------|
| none | **182ms** | 382ms | **2.10x** | **2.04ms** | 126.5ms | **62.0x**\* | 190.7MB |
| snappy | **175ms** | 594ms | **3.39x** | **115.6ms** | 134.9ms | **1.17x** | 125.1MB |
| zstd | **242ms** | 927ms | **3.83x** | **140.7ms** | 159.2ms | **1.13x** | 95.3MB |
| lz4 | **178ms** | 527ms | **2.96x** | **95.5ms** | 99.9ms | **1.05x** | 122.9MB |

</div>

<br/>

#### 1 M de lignes vs Arrow C++

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow C++ | Ratio écr. | Lecture Carquet | Lecture Arrow C++ | Ratio lect. |
|-------|--------------|-----------------|---------|-------------|----------------|---------|
| none | **15.6ms** | 37.6ms | **2.41x** | **0.44ms** | 13.72ms | **31.2x**\* |
| snappy | **25.4ms** | 61.2ms | **2.41x** | **14.01ms** | 16.31ms | **1.16x** |
| zstd | **30.4ms** | 94.3ms | **3.10x** | **17.09ms** | 18.38ms | **1.08x** |
| lz4 | **26.4ms** | 53.8ms | **2.04x** | 13.07ms | **12.89ms** | 0.99x |

</div>

<br/>

#### 100 K lignes vs Arrow C++

<div align="center">

| Codec | Écriture Carquet | Écriture Arrow C++ | Ratio écr. | Lecture Carquet | Lecture Arrow C++ | Ratio lect. |
|-------|--------------|-----------------|---------|-------------|----------------|---------|
| none | **3.53ms** | 3.95ms | **1.12x** | **0.16ms** | 2.13ms | **13.3x**\* |
| snappy | **5.60ms** | 6.23ms | **1.11x** | **2.79ms** | 3.92ms | **1.41x** |
| zstd | **7.11ms** | 9.79ms | **1.38x** | **2.86ms** | 4.36ms | **1.52x** |
| lz4 | **5.75ms** | 5.82ms | **1.01x** | 2.22ms | **2.15ms** | 0.97x |

</div>

<br/>

#### Lecture croisée du même fichier (10 M de lignes)

<div align="center">

| Codec | Écrivain | Lecture Carquet | Lecture Arrow C++ | Ratio |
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

\* Chemin mmap zéro-copie

</details>

<details>
<summary><b>Lancer les benchmarks vous-même</b></summary>

<br/>

```bash
make benchmark                                    # Release build of the benchmark programs into build/
./build/benchmark_carquet                         # carquet alone
python3 benchmark/run_benchmark.py --skip-xlarge  # full comparison with PyArrow (+ Arrow C++ if built)
```

<div align="center">

| Drapeau / variable de `run_benchmark.py` | Effet |
|---|---|
| `--quick` | Uniquement les configurations à 10 M de lignes (celles du graphique) |
| `--skip-xlarge` | Ignorer les configurations à 100 M de lignes (~2 Go par codec, plus de 30 minutes) |
| `--fastparquet` | Comparer aussi fastparquet (`pip install fastparquet pandas`) |
| `--polars` | Comparer aussi le lecteur / écrivain Parquet Rust propre à polars (`pip install polars`) |
| `--duckdb` | Comparer aussi le lecteur / écrivain Parquet C++ propre à DuckDB (`pip install duckdb pyarrow`) |
| `--no-pyarrow` / `--no-arrow-cpp` | Ignorer PyArrow / Arrow C++ |
| `--iterations N` | Nombre d’itérations fixe (défaut : auto, 11–51) |
| `--build-dir DIR` / `--temp-dir DIR` | Emplacement des binaires / emplacement où les fichiers de test sont écrits |
| `CARQUET_BENCH_ZSTD_LEVEL=3` | Niveau ZSTD (défaut 1) |
| `CARQUET_BENCH_PHASE=write` | `benchmark_carquet` uniquement : chronométrer une seule phase (`write`, `read`, `read_nommap`), les autres ne s’exécutent qu’une fois (pour le profilage) |

</div>

Mesurez toujours un build **Release** : `make benchmark` reconfigure `build/` en Release ; un `build/` Debug resté en place fait paraître carquet plusieurs fois plus lent. `make native` + `-DCARQUET_BUILD_BENCHMARKS=ON` donne les chiffres optimisés pour la machine hôte.

fastparquet utilise les mêmes données, la même taille de row group, pas de dictionnaire et le même niveau zstd, et LZ4_RAW pour `lz4`. Il ne sait écrire ni BYTE_STREAM_SPLIT ni sommes de contrôle de pages, et il lit via pandas : ses chiffres sont donc moins directement comparables que ceux d’Arrow.

polars tourne avec son lecteur et son écrivain natifs (pas via PyArrow), les mêmes données, la même taille de row group, le même niveau zstd et LZ4_RAW pour `lz4`. Il ne sait écrire ni BYTE_STREAM_SPLIT ni sommes de contrôle de pages, et il choisit lui-même l’encodage par dictionnaire (sans option), ce qui rend ses fichiers plus petits sur ces données.

La comparaison Arrow C++ nécessite sa propre cible (Arrow C++ trouvé sur le système, ou désigné avec `CARQUET_ARROW_CPP_ROOT`) :

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCARQUET_NATIVE_ARCH=ON \
  -DCARQUET_BUILD_BENCHMARKS=ON -DCARQUET_BUILD_ARROW_CPP_BENCHMARK=ON \
  [-DCARQUET_ARROW_CPP_ROOT=/path/to/arrow-prefix]
cmake --build build -j
```

Elle utilise l’API bas niveau `parquet::ParquetFileReader` (sans matérialisation en Arrow Table) avec des lecteurs de row groups parallèles.

Sous Windows (Developer PowerShell for VS), Arrow C++ peut provenir de conda-forge (`micromamba create -p C:\arrow -c conda-forge libarrow libparquet`) ; ses DLL doivent être dans le `PATH` à l’exécution du benchmark :

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCARQUET_BUILD_BENCHMARKS=ON `
  -DCARQUET_BUILD_ARROW_CPP_BENCHMARK=ON -DCARQUET_ARROW_CPP_ROOT=C:/arrow/Library
cmake --build build
$env:PATH = "C:\arrow\Library\bin;$env:PATH"
python benchmark\run_benchmark.py --build-dir build --skip-xlarge --no-pyarrow
```

Excluez les dossiers de build et de `--temp-dir` de l’analyse antivirus en temps réel : Windows Defender analyse chaque fichier écrit par le benchmark.

Le graphique du README est tracé à partir du JSON qu’une exécution laisse dans `benchmark/`, en une variante claire et une variante sombre que GitHub choisit selon le thème du lecteur :

```bash
python3 benchmark/plot_readme_chart.py benchmark/bench_<version>_<os>_<arch>_<date>.json   # writes res/img/bench_10m_m3_{light,dark}.png (--name bench_10m_linux for the Linux figure)
```

</details>

<br/>

---

<!-- ────────────────────────────  APERÇU RAPIDE  ──────────────────────────── -->

## Trente secondes de carquet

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

> **Où se situe carquet.** Arrow reste le bon choix lorsque vous avez besoin de son écosystème (noyaux de calcul, datasets, Flight, chiffrement). carquet s’adresse aux programmes C et C++, aux systèmes embarqués et aux runtimes de langages qui ont seulement besoin de lire et d’écrire du Parquet rapidement et correctement.

<br/>

---

<!-- ────────────────────────────  INSTALLATION  ──────────────────────────── -->

## Installation

Cette section installe la **bibliothèque C, ses en-têtes et la CLI `carquet`**. Les utilisateurs Python ont besoin de l’[API Python](#api-python) séparée (`pip install carquet`).

**Prérequis :** un compilateur C11 (GCC 4.9+, Clang 3.4+, MSVC 2015+) et CMake 3.16+ (ou [xmake](#depuis-les-sources-avec-xmake)). zstd, zlib, lz4 et brotli sont pris sur le système s’ils sont présents et récupérés sinon. OpenMP est optionnel (lectures et écritures parallèles).

<br/>

### Depuis les sources, avec `make`

La voie la plus simple. `make` est un fin wrapper qui appelle CMake avec les bons drapeaux, il n’y a rien d’autre à configurer :

```bash
git clone https://github.com/Vitruves/carquet.git && cd carquet
make                  # optimized Release build into build/
sudo make install     # library, headers, CLI, pkg-config and CMake package files
```

Liez ensuite avec `-lcarquet`, `pkg-config --cflags --libs carquet`, ou `find_package(carquet)` dans CMake.

<br/>

### Depuis les sources, avec `xmake`

[xmake](https://xmake.io) ne nécessite rien d’autre d’installé : il télécharge des versions figées de zstd 1.5.6, zlib 1.4, lz4 1.10.0 et brotli 1.1.0 et les lie statiquement, la CLI `carquet` n’a donc aucune dépendance à l’exécution.

```bash
git clone https://github.com/Vitruves/carquet.git && cd carquet
xmake                         # Release static library + CLI into build/<plat>/<arch>/release/
xmake install -o /usr/local   # headers, library and CLI (sudo if the prefix needs it)
```

Une installation statique ne contient que `libcarquet.a` : liez donc les codecs vous-même (`-lcarquet -lzstd -lz -llz4`, plus `-lbrotlienc -lbrotlidec -lbrotlicommon` sauf si compilé avec `--brotli=n`). Configurez plutôt avec `xmake f --shared=y` pour obtenir une bibliothèque partagée autonome intégrant les codecs.

<br/>

### Dans votre projet CMake

```cmake
include(FetchContent)
FetchContent_Declare(carquet GIT_REPOSITORY https://github.com/Vitruves/carquet.git GIT_TAG main)
FetchContent_MakeAvailable(carquet)
target_link_libraries(myapp PRIVATE carquet)
```

Ou, après `make install` : `find_package(carquet REQUIRED)` puis liez `carquet::carquet`.

<br/>

---

<!-- ────────────────────────────  CONFIGURATIONS DE COMPILATION  ──────────────────────────── -->

## Configurations de compilation

### Cibles `make`

Chaque cible configure `build/` et le compile en parallèle. `make help` affiche cette liste. Chacune a un [équivalent xmake](#xmake).

<div align="center">

| Commande | Type de build | Ce que vous obtenez |
|---|---|---|
| `make` / `make release` | Release | Bibliothèque statique + CLI `carquet` (par défaut) |
| `make native` | Release | Idem, optimisé pour ce CPU avec `-march=native` (le binaire ne tourne pas sur des CPU plus anciens) |
| `make shared` | Release | Bibliothèque partagée (`.so` / `.dylib` / `.dll`) au lieu de statique |
| `make benchmark` | Release | Programmes de benchmark (`benchmark_carquet`, cibles de profilage) |
| `make debug` | Debug | Bibliothèque + CLI avec assertions, sans optimisation |
| `make test` | Debug | Suite de tests, puis son exécution avec `ctest` |
| `make dev` | Debug | Tout : tests, exemples, benchmarks, programmes d’interop |
| `make fuzz` | Debug | Cibles libFuzzer (utilisez une toolchain Clang) |
| `make install` | Release | Compile `release`, puis installe dans `PREFIX` |
| `make clean` | | Supprime le répertoire de build |

</div>

<div align="center">

| Variable | Défaut | Exemple |
|---|---|---|
| `PREFIX` | défaut de CMake (`/usr/local` sous Unix) | `make install PREFIX=$HOME/.local` |
| `BUILD` | `build` | `make test BUILD=build-debug` (garder plusieurs configurations côte à côte) |
| `JOBS` | nombre de cœurs | `make JOBS=4` |
| `CMAKE` | `cmake` | `make CMAKE=/opt/cmake/bin/cmake` |

</div>

Toutes les cibles partagent `build/` par défaut : `make test` après `make benchmark` le reconfigure donc en Debug. Utilisez `BUILD=` pour séparer une arborescence Release et une Debug.

<br/>

### Options CMake

Pour tout ce que les cibles `make` ne couvrent pas, appelez CMake directement et passez les options avec `-DOPTION=ON|OFF` :

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCARQUET_BUILD_SHARED=ON -DCARQUET_ENABLE_BROTLI=OFF
cmake --build build -j
sudo cmake --install build --prefix /usr/local
```

<div align="center">

| Ce qui est compilé | Défaut | |
|---|:---:|---|
| `CARQUET_BUILD_CLI` | ON | Outil en ligne de commande `carquet` |
| `CARQUET_BUILD_SHARED` | OFF | Bibliothèque partagée au lieu de statique |
| `CARQUET_BUILD_DEV` | OFF | Active d’un coup tests, exemples, benchmarks et interop |
| `CARQUET_BUILD_TESTS` | = DEV | Suite de tests (`ctest`) |
| `CARQUET_BUILD_EXAMPLES` | = DEV | Programmes de [`examples/`](examples/) |
| `CARQUET_BUILD_BENCHMARKS` | = DEV | Programmes de benchmark et de profilage |
| `CARQUET_BUILD_ARROW_CPP_BENCHMARK` | OFF | Benchmark comparatif Arrow C++ (nécessite Arrow C++) |
| `CARQUET_BUILD_INTEROP` | = DEV | Programmes d’aller-retour C / Python |
| `CARQUET_BUILD_FUZZ` | OFF | Cibles de fuzzing |
| `CARQUET_BUILD_DOCS` | OFF | Cible `docs`, HTML Doxygen dans `build/docs/html/` |

| Dépendances | Défaut | |
|---|:---:|---|
| `CARQUET_ENABLE_BROTLI` | ON | Codec BROTLI ; OFF supprime la dépendance à libbrotli |
| `CARQUET_BUNDLE_DEPS` | OFF | Toujours récupérer et embarquer statiquement zstd / zlib / lz4 / brotli (artefacts portables, wheel Python) |
| `CARQUET_ZSTD_TARGET`, `_ZLIB_`, `_LZ4_`, `_BROTLI_TARGET` | vide | Lier une cible CMake existante au lieu de rechercher ou de récupérer (voir ci-dessous) |
| `CARQUET_ARROW_CPP_ROOT` | vide | Préfixe d’installation d’Arrow C++ pour le benchmark comparatif |
| `CMAKE_DISABLE_FIND_PACKAGE_OpenMP` | OFF | ON compile sans OpenMP (pas de `libgomp` / `vcomp140.dll` à l’exécution) |

| CPU | Défaut | |
|---|:---:|---|
| `CARQUET_NATIVE_ARCH` | OFF | `-march=native` ; le plus rapide, binaire lié à la machine hôte |
| `CARQUET_ENABLE_SSE`, `_AVX`, `_AVX2`, `_AVX512` | ON | Noyaux SIMD x86, choisis à l’exécution selon ce que le CPU prend en charge |
| `CARQUET_ENABLE_NEON` | ON | Noyaux ARM NEON |
| `CARQUET_ENABLE_SVE` | OFF | Noyaux ARM SVE (expérimental) |
| `CARQUET_MSVC_HARDENING` | ON | MSVC : `/guard:cf` et `/CETCOMPAT` |

</div>

Les noyaux SIMD sont compilés dans la bibliothèque et sélectionnés à l’exécution avec repli scalaire : un build par défaut tourne donc sur n’importe quel CPU de son architecture. Seul `CARQUET_NATIVE_ARCH` lie le binaire à la machine de compilation.

<br/>

### xmake

`xmake.lua` est une alternative complète à CMake avec les mêmes options et valeurs par défaut. Configurez une fois avec `xmake f`, puis `xmake` compile ; la configuration est conservée jusqu’au prochain `xmake f`.

<div align="center">

| Cible `make` | Équivalent xmake |
|---|---|
| `make` | `xmake` |
| `make native` | `xmake f --native_arch=y && xmake` |
| `make shared` | `xmake f --shared=y && xmake` |
| `make benchmark` | `xmake f --benchmarks=y && xmake` |
| `make debug` | `xmake f -m debug && xmake` |
| `make test` | `xmake f -m debug --tests=y && xmake && xmake test` |
| `make dev` | `xmake f -m debug --dev=y && xmake` |
| `make fuzz` | `xmake f -m debug --fuzz=y --toolchain=clang && xmake` |
| `make clean` | `xmake clean` (ou `xmake f -c` pour réinitialiser aussi la configuration) |
| `cmake --build build --target docs` | `xmake docs` (aucun drapeau de configuration nécessaire) |

</div>

Les options reflètent celles de CMake, sans le préfixe `CARQUET_` et en minuscules, sous la forme `--option=y|n`. Combinez-les librement : `xmake f -m release --shared=y --brotli=n --avx512=n`.

<div align="center">

| Option xmake | Défaut | Description |
|--------------|---------|-------------|
| `--dev` | n | Compiler tests, exemples, benchmarks et interop |
| `--tests` / `--examples` / `--benchmarks` / `--interop` | n | Compiler un groupe individuellement |
| `--arrow_cpp_benchmark` | n | Benchmark comparatif Arrow C++ (utilise Arrow depuis le dépôt xmake si disponible) |
| `--cli` | y | Compiler l’outil CLI `carquet` |
| `--shared` | n | Compiler une bibliothèque partagée plutôt que statique |
| `--openmp` | y | Lecture parallèle des colonnes via OpenMP (désactivé automatiquement si indisponible) |
| `--native_arch` | n | `-march=native` pour des performances maximales (binaire lié à la machine hôte) |
| `--sse` / `--avx` / `--avx2` / `--avx512` / `--neon` | y | Jeux d’instructions SIMD (détection automatique) |
| `--sve` | n | ARM SVE (expérimental) |
| `--brotli` | y | Codec BROTLI (libbrotli depuis le dépôt xmake) |
| `--fuzz` | n | Compiler les cibles de fuzzing (utilisez `--toolchain=clang`) ; puis `--fuzz_engine=libFuzzer\|AFL`, `--fuzz_sanitizers=y\|n` |

</div>

<details>
<summary><b>Windows</b> (MSVC, clang-cl, MinGW-w64)</summary>

<br/>

MSVC (x64 et Win32), clang-cl et MinGW-w64 GCC sont tous pris en charge, en statique comme en partagé. `CMakePresets.json` fournit les presets `msvc`, `msvc-shared`, `clang-cl` et `mingw` :

```powershell
# from a Developer PowerShell for VS (or with MinGW-w64 gcc + ninja on PATH for "mingw")
cmake --preset msvc
cmake --build --preset msvc
ctest --preset msvc
```

- Lors d’une configuration manuelle, définissez le compilateur C++ en plus du compilateur C (par exemple `CC=clang-cl CXX=clang-cl`) : le projet zstd récupéré active le C++, et CMake choisit sinon un pilote incompatible.
- Avec `-DCARQUET_BUILD_SHARED=ON`, vous obtenez `carquet.dll` et la bibliothèque d’import `carquet.lib` (`libcarquet.dll` / `libcarquet.dll.a` avec MinGW). Les consommateurs doivent définir `CARQUET_BUILD_SHARED` ; `find_package(carquet)` et `carquet.pc` l’ajoutent pour vous. Placez la DLL à côté de votre exécutable ou dans le `PATH`.
- Libérez la mémoire que carquet vous transmet, comme la sortie de `carquet_writer_get_buffer()`, avec `carquet_free()` et non `free()`. La DLL et votre programme peuvent utiliser des tas de runtime C différents (CRT Debug vs Release, `/MT`, MinGW vs MSVC).
- Les chemins de fichiers peuvent être en UTF-8 (les noms non ASCII fonctionnent). La CLI `carquet` accepte les arguments Unicode et affiche de l’UTF-8 dans la console.
- Les builds MinGW avec OpenMP nécessitent `libgomp-1.dll` et `libwinpthread-1.dll` à l’exécution. Les builds MSVC nécessitent `vcomp140.dll` (fournie par le Visual C++ Redistributable). Passez `-DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=ON` pour un build sans cette dépendance.
- L’heuristique d’apprentissage automatique de Windows Defender peut mettre en quarantaine `test_encoding_roundtrip.exe` et `test_fuzz_regressions.exe` comme `Trojan:Win64/CobaltStrike.RDH!MTB` (un faux positif dû à leurs données de test binaires embarquées ; ctest les signale alors comme « Not Run »). Excluez le répertoire de build de l’analyse pour lancer la suite complète.

</details>

<details>
<summary><b>Utiliser vos propres zstd / zlib / lz4 / brotli</b> (intégrer carquet dans un projet CMake plus large)</summary>

<br/>

Lorsque carquet est intégré via `add_subdirectory()` ou `FetchContent`, il résout chaque bibliothèque de compression dans cet ordre :

1. La cible nommée par `CARQUET_ZSTD_TARGET`, `CARQUET_ZLIB_TARGET`, `CARQUET_LZ4_TARGET` ou `CARQUET_BROTLI_TARGET`, si elle est définie.
2. Une copie système (ignorée lorsque `CARQUET_BUNDLE_DEPS` est ON).
3. Une copie qu’il récupère et compile lui-même. Si votre projet compile déjà la bibliothèque sous son nom de cible habituel (`libzstd_static`, `zlibstatic`, `lz4_static`), carquet réutilise cette cible au lieu d’en récupérer une seconde copie.

Un projet qui embarque ces bibliothèques et n’a pas de copie système n’a donc besoin d’aucune configuration. Pour choisir explicitement, nommez la cible :

```cmake
set(CARQUET_ZLIB_TARGET zlibstatic)
add_subdirectory(carquet)
```

Une cible nommée est liée telle quelle, sans recherche ni récupération, et un nom qui n’est pas une cible est une erreur de configuration et non un repli silencieux. La cible peut être importée ou compilée dans l’arborescence, statique ou partagée, et doit exposer ses répertoires d’en-têtes comme exigence d’utilisation.

</details>

<details>
<summary><b>Tests, sanitizers et documentation de l’API</b></summary>

<br/>

```bash
make test                                    # Debug build + ctest
make dev && ctest --test-dir build           # everything, including examples and interop programs
cmake -B build -DCARQUET_BUILD_DOCS=ON && cmake --build build --target docs   # Doxygen → build/docs/html/
```

[CONTRIBUTING.md](CONTRIBUTING.md) décrit la barrière par pull request (tests, sanitizers, fuzzing, interop, benchmarks).

</details>

<a id="ai-coding-agents"></a>

<details>
<summary><b>Agents de codage IA</b> (un skill prêt à l’emploi pour Claude Code et Codex)</summary>

<br/>

[`.agents/skills/carquet/`](.agents/skills/carquet/) est un [Agent Skill](https://agentskills.io) qui apprend à un agent de codage à intégrer carquet dans votre projet : câblage du build (CMake, FetchContent, pkg-config, xmake), quelle API utiliser pour quoi, recettes complètes, les règles de niveaux / bitmap de nuls / durée de vie, les correspondances de types et les pièges habituels avec leurs correctifs. Copiez-le ou liez-le dans votre dépôt et l’agent le détecte automatiquement :

```bash
mkdir -p .claude/skills && cp -r path/to/carquet/.agents/skills/carquet .claude/skills/   # Claude Code
mkdir -p .agents/skills && cp -r path/to/carquet/.agents/skills/carquet .agents/skills/   # Codex CLI
ln -s ../../third_party/carquet/.agents/skills/carquet .claude/skills/carquet               # vendored: stays in sync
```

Les mêmes fichiers fonctionnent aussi comme skill personnel (`~/.claude/skills/`, `~/.codex/skills/`).

</details>

<br/>

---

<!-- ────────────────────────────  API C  ──────────────────────────── -->

## API C

Un exemple d’écriture et un exemple de lecture ci-dessous ; le [manuel dans `docs/`](docs/README.md) couvre tout le reste.

<br/>

### Écrire un fichier Parquet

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

### Lire un fichier Parquet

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

### Autres recettes

Tout ce qui dépasse la lecture/écriture à plat se trouve dans le manuel ; chaque page renvoie vers un exemple exécutable :

<div align="center">

| Vous voulez… | Voir |
|---|---|
| Colonnes nullables, row groups, sortie en mémoire tampon | [`docs/writing.md`](docs/writing.md) |
| Listes, maps, groupes, niveaux de définition/répétition | [`docs/nested-data.md`](docs/nested-data.md) |
| Projection de colonnes, statistiques, inspection des métadonnées | [`docs/reading.md`](docs/reading.md) |
| Predicate pushdown, filtrage au niveau des pages | [`docs/reading.md`](docs/reading.md) |
| Ajouter des row groups à un fichier existant | [`docs/writing.md`](docs/writing.md#append-to-an-existing-file) |
| Compression, codecs personnalisés, réglage de l’écrivain | [`docs/writing.md`](docs/writing.md), [`docs/performance.md`](docs/performance.md) |
| mmap, zéro-copie, pré-chargement, regroupement des E/S | [`docs/performance.md`](docs/performance.md) |
| Codes d’erreur et indications de récupération | [`docs/error-handling.md`](docs/error-handling.md) |

</div>

<br/>

### Référence de l’API

L’API complète se trouve dans [`include/carquet/carquet.h`](include/carquet/carquet.h). Types principaux :

<div align="center">

| Type | Rôle |
|------|---------|
| `carquet_reader_t` | Lecteur de fichier (ouverture depuis un chemin, un `FILE*` ou un tampon mémoire) |
| `carquet_writer_t` | Écrivain de fichier |
| `carquet_batch_reader_t` | Itération par lots de haut niveau |
| `carquet_schema_t` | Définition et introspection du schéma |
| `carquet_error_t` | Informations d’erreur détaillées (code, message, emplacement dans les sources, indication de récupération) |

</div>

Le [manuel](docs/README.md) explique quelle surface utiliser et quand ; l’organisation des sources et l’architecture sont documentées dans [CONTRIBUTING.md](CONTRIBUTING.md). Une référence HTML navigable peut être générée depuis les en-têtes avec Doxygen, voir *Tests, sanitizers et documentation de l’API* sous [Configurations de compilation](#configurations-de-compilation).

<details>
<summary><b>Application d’exemple : MetricStore</b> (<code>mocklib/</code>)</summary>

<br/>

[`mocklib/`](mocklib/) est **MetricStore**, une application d’exemple complète et autonome construite sur carquet, utile à la fois comme référence d’usage réel et comme test d’intégration de bout en bout de l’API publique.

Elle modélise un magasin de télémétrie en séries temporelles (ingestion d’événements, puis introspection et requêtes) et exerce ce faisant **117 des 143 fonctions publiques de carquet (~82 %)** :

- **Côté écriture** : construction de schéma avec types logiques, réglage par colonne de l’encodage / de la compression / des filtres de Bloom, index de pages et statistiques
- **Côté lecture** : projection de colonnes, predicate pushdown, filtrage au niveau des pages, test d’appartenance Bloom, la passerelle Arrow C Data Interface, reconstruction de `LIST` imbriquées, E/S en mémoire tampon et en ajout, introspection des métadonnées

Elle lie carquet comme le ferait n’importe quel projet en aval (`find_package(carquet)` / `add_subdirectory`), fournit un test aller-retour auto-vérifié, et son binaire `write_sample` produit un fichier pour inspection externe. Voir [`mocklib/README.md`](mocklib/README.md).

</details>

<br/>

---

<!-- ────────────────────────────  API PYTHON  ──────────────────────────── -->

## API Python

`carquet` sur PyPI n’est pas un simple wrapper autour des appels C ci-dessus : c’est une **API Pythonique, dans le style de `pyarrow.parquet`** (`read_table`, `ParquetFile`, `ParquetWriter`, `filters` DNF) construite sur le même moteur. La wheel embarque la bibliothèque C avec tous les codecs compilés ; les données passent vers Python via l’Arrow C Data Interface, si bien que le décodage, la décompression et les E/S s’exécutent en C sans le GIL. **Elle n’a aucune dépendance** : les lectures renvoient une `carquet.Table` qui se convertit seule en valeurs Python, NumPy et pandas, et que polars, DuckDB et PyArrow prennent sans copie.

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

| Vous voulez… | Utilisez |
|---|---|
| Lire un fichier, un répertoire, des octets ou un objet fichier | `cq.read_table`, `cq.read_pandas` |
| Parcourir de gros fichiers en flux | `ParquetFile.iter_batches`, `cq.iter_batches` |
| Élaguer avec les statistiques, les index de pages, les filtres de Bloom | `filters=` (DNF, résultats exacts), `ParquetFile.bloom_filter` |
| Écrire des tables, DataFrames, polars, résultats DuckDB | `cq.write_table`, `cq.ParquetWriter` (incrémental, `append=True`) |
| Passer les données à pandas, NumPy, polars, DuckDB, PyArrow | `t.to_pandas()`, `t.column("x").to_numpy()`, `polars.DataFrame(t)`, `pyarrow.table(t)` |
| Inspecter un fichier sans lire ses données | `cq.read_metadata`, `cq.read_parquet_schema`, `cq.info`, `cq.validate` |

</div>

Les types font l’aller-retour à l’identique avec `pyarrow.parquet` (fuseaux horaires, catégoriels, décimaux, types large, données imbriquées). La référence complète se trouve dans [`python/README.md`](python/README.md).

<br/>

---

<!-- ────────────────────────────  OUTIL CLI  ──────────────────────────── -->

## Outil en ligne de commande

Carquet est livré avec un outil en ligne de commande pour inspecter les fichiers Parquet et générer du code de lecture C. Il est compilé et installé par défaut avec la bibliothèque.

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

Usage typique :

```bash
carquet schema data.parquet
carquet head -n 20 data.parquet
carquet stat data.parquet
carquet validate data.parquet
```

<br/>

### Filtrage des lignes

`cat`, `count`, `head`, `tail`, `sample` et `export` acceptent `-p / --filter EXPR` pour pousser un prédicat de ligne jusqu’au niveau des pages : seules les pages dont les min/max de l’index de colonnes peuvent satisfaire le prédicat sont décompressées.

```bash
carquet cat -p "price > 100 AND status = 'active'" data.parquet
carquet count --filter "id >= 1000" data.parquet
carquet export --filter "ts IS NOT NULL" -c id,ts data.parquet
```

La grammaire est `column OP value [AND column OP value]...` avec `OP` ∈ {`=`, `==`, `!=`, `<>`, `<`, `<=`, `>`, `>=`}, plus `column IS NULL` / `column IS NOT NULL`.

> Le filtrage nécessite que le fichier possède un index de pages (`write_page_index = true`).

<br/>

### Génération de code

Générez un lecteur C complet et compilable à partir du schéma de n’importe quel fichier Parquet :

```bash
carquet codegen -f data.parquet -o reader.c
# Generated: reader.c
# Compile:   clang -o reader reader.c -I.../include -L.../build -lcarquet ...

./reader                    # reads data.parquet (embedded as default)
./reader other.parquet      # override with a different file
```

<details>
<summary><b>Options de codegen</b></summary>

<br/>

<div align="center">

| Drapeau | Description |
|------|-------------|
| `-f`, `--file FILE` | Fichier Parquet dont inspecter le schéma |
| `-o`, `--output FILE` | Fichier source de sortie (défaut : stdout) |
| `--mmap` | Utiliser des E/S en mémoire mappée dans le code généré |
| `--skeleton` | Générer un `process_batch` vide pour votre propre logique |
| `-c`, `--columns COLS` | Filtre de colonnes séparées par des virgules |
| `-b`, `--batch-size N` | Taille des lots (défaut : 1024) |

</div>

</details>

<br/>

---

<!-- ────────────────────────────  FONCTIONNALITÉS  ──────────────────────────── -->

## Fonctionnalités Parquet prises en charge

Ce que la bibliothèque implémente aujourd’hui, par domaine.

<br/>

### Format

<div align="center">

| Fonctionnalité | État |
|---------|--------|
| Types physiques | ✓  Les 8 (de BOOLEAN à FIXED_LEN_BYTE_ARRAY) |
| Types logiques | ✓  STRING, DATE, TIME, TIMESTAMP, DECIMAL, UUID, JSON, INTERVAL, FLOAT16, VARIANT, GEOMETRY, GEOGRAPHY |
| Encodages | ✓  PLAIN, RLE, DICTIONARY, DELTA_BINARY_PACKED, DELTA_LENGTH_BYTE_ARRAY, DELTA_BYTE_ARRAY, BYTE_STREAM_SPLIT (lecture + écriture) |
| Versions de Data Page | ✓  V1 (défaut) et V2 (lecture + écriture) |
| Compression | ✓  UNCOMPRESSED, SNAPPY, GZIP, LZ4 (tramage Hadoop, codec 5), LZ4_RAW (codec 7), ZSTD, BROTLI (`CARQUET_ENABLE_BROTLI`, ON par défaut) ; LZO via `carquet_register_codec()` |
| Schémas imbriqués | ✓  Groupes, listes, maps avec niveaux de définition/répétition ; découpage automatique des LIST/MAP à un niveau en écriture (`carquet_writer_write_list_column`) et reconstruction des List en lecture ; émission d’`ARROW:schema` imbriqué |
| Chiffrement | ✗ Non pris en charge ; un fichier à pied de page chiffré (`PARE`) est signalé comme `CARQUET_ERROR_NOT_IMPLEMENTED` avec un message explicite |

</div>

<details>
<summary><b>Indexation &amp; élagage</b></summary>

<br/>

<div align="center">

| Fonctionnalité | État |
|---------|--------|
| Filtres de Bloom | ✓  Lecture, écriture et interrogation (`carquet_bloom_filter_check_*`) ; consultés automatiquement pour l’élagage des row groups |
| Index de pages | ✓  Index de colonnes + index d’offsets (lecture + écriture + accès aux statistiques par page) |
| Statistiques | ✓  Min/max/nombre de nuls par column chunk ; `distinct_count` exact pour les colonnes à dictionnaire ; SizeStatistics Parquet 2.9 (octets de byte-array non encodés + histogrammes de niveaux) |
| Predicate pushdown | ✓  Élagage automatique des row groups via statistiques + filtres de Bloom (aucun callback nécessaire) ; filtrage au niveau des pages via l’index de colonnes (`carquet_batch_reader_set_page_filter`) |
| Statistiques géospatiales | ✓  Boîte englobante et types de géométrie par colonne pour GEOMETRY/GEOGRAPHY (`carquet_reader_geospatial_statistics`) |
| Projection de colonnes | ✓  Lire uniquement les colonnes sélectionnées |
| Fenêtre de lignes | ✓  Lire une tranche `[offset, limit)` de lignes en sautant des pages entières (`carquet_batch_reader_set_row_range`) |

</div>

</details>

<details>
<summary><b>E/S &amp; extensibilité</b></summary>

<br/>

<div align="center">

| Fonctionnalité | État |
|---------|--------|
| Ajout | ✓  Ajouter des row groups à un fichier existant (`carquet_writer_open_append`) |
| Codecs personnalisés | ✓  Enregistrer une implémentation compress/decompress personnalisée par emplacement de codec (`carquet_register_codec`) |
| Métadonnées clé-valeur | ✓  Lire et écrire des métadonnées arbitraires dans le pied de page |
| Métadonnées par champ | ✓  `Field.custom_metadata` Arrow (libellés/descriptions de variables) via `ARROW:schema` (lecture + écriture) |
| Options par colonne | ✓  Encodage, compression, statistiques et filtre de Bloom par colonne |
| Écrivain en mémoire | ✓  Écrire du Parquet dans un tampon en mémoire |
| CRC32 | ✓  Vérification au niveau des pages (accélérée matériellement sur ARM) |
| E/S en mémoire mappée | ✓  Lectures zéro-copie pour les données PLAIN non compressées |
| Lectures préservant le dictionnaire | ✓  Renvoyer les indices RLE + le dictionnaire au lieu des valeurs matérialisées (`preserve_dictionaries`, `carquet_row_batch_column_dictionary`) |
| Regroupement des E/S | ✓  Pré-chargement des lectures multi-colonnes en une seule E/S |
| Pied de page spéculatif | ✓  Ouverture de fichier en une seule E/S pour la plupart des fichiers |
| Lectures parallèles OpenMP | ✓  Lorsque disponible |
| Écritures parallèles | ✓  Encodage/compression parallèles au niveau des pages entre colonnes (OpenMP) + E/S des row groups en arrière-plan (`async_io`) |

</div>

</details>

<br/>

---

<!-- ────────────────────────────  INTEROPÉRABILITÉ  ──────────────────────────── -->

## Interopérabilité

Les fichiers Carquet sont entièrement compatibles avec PyArrow, DuckDB, Spark et tout lecteur Parquet.

```python
import pyarrow.parquet as pq
table = pq.read_table("carquet_output.parquet")  # just works
```

```sql
-- DuckDB
SELECT * FROM read_parquet('carquet_output.parquet');
```

<details>
<summary><b>Suite de tests d’interopérabilité</b></summary>

<br/>

Allers-retours bidirectionnels (C écrit / Python lit, et inversement) :

```bash
cmake -B build -DCARQUET_BUILD_INTEROP=ON && cmake --build build
python3 interop/run_interop.py
```

Les gros fichiers Snappy multi-row-group (nombreux row groups, larges colonnes `BYTE_ARRAY`, offsets de pages au-delà de 2 Gio) ont leur propre générateur, qui construit le fichier avec PyArrow et vérifie que carquet décode chaque page :

```bash
CARQUET_BIN=build/carquet python3 interop/snappy_multi_rowgroup.py --rows 150000 --row-groups 92
```

</details>

<br/>

---

<!-- ────────────────────────────  CONTRIBUER & LICENCE  ──────────────────────────── -->

## Contribuer, citer, licence

- **Contribuer** : [CONTRIBUTING.md](CONTRIBUTING.md) couvre l’installation, le style de code et la barrière par pull request (tests, sanitizers, fuzzing, interop, benchmarks). Les notes de version sont dans [CHANGELOG.md](CHANGELOG.md).
- **Citer** : un fichier [`CITATION.cff`](CITATION.cff) est inclus ; le bouton « Cite this repository » de GitHub le formate en BibTeX ou APA.
- **Licence** : MIT, voir [LICENSE](LICENSE).
