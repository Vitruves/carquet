#!/usr/bin/env python3
"""Render the README benchmark figure (res/img/bench_10m_m3_{light,dark}.png).

Usage: python3 benchmark/plot_readme_chart.py benchmark/bench_<ver>_<os>_<arch>_<date>.json [--version 0.7.3]
                                             [--name bench_10m_m3]

Draws every library present in the JSON (carquet, Arrow C++, PyArrow, fastparquet, polars, DuckDB).
The README shows two of them: --name bench_10m_m3 (macOS report) and --name bench_10m_linux (Linux report).
"""
import argparse
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator

CODECS = ["none", "snappy", "zstd", "lz4"]
LIBS = [("carquet", None), ("arrow_cpp", "Arrow C++"), ("pyarrow", "PyArrow"), ("fastparquet", "fastparquet"),
        ("polars", "polars"), ("duckdb", "DuckDB"), ("arro3", "arro3"),
        ("arrow_rust", "Arrow Rust"), ("parquet_go", "parquet-go"),
        ("parquet_java", "Parquet Java"), ("parquet_net", "Parquet.Net")]
THEMES = {
    "light": dict(bg="#fcfcfb", grid="#e6e5df", text="#1a1a19", muted="#8a897f", tick="#5d5c55",
                  bars=["#2a78d6", "#eb6834", "#1baf7a", "#8e5cd9", "#c48a12", "#d6457a",
                        "#008b8b", "#c93b2b", "#0098b8", "#5b8524", "#4a6580"]),
    "dark": dict(bg="#1a1a19", grid="#33332f", text="#f0efec", muted="#8f8e85", tick="#c3c2b7",
                 bars=["#3987e5", "#d95926", "#199e70", "#9d6fe6", "#dba22e", "#e5609a",
                       "#20b2aa", "#e85545", "#2bb8d6", "#85b33d", "#7d9bc2"]),
}


def label(v):
    if v >= 100:
        return f"{v:.0f}"
    if v >= 1:
        return f"{v:.1f}"
    return f"{v:.2f}"


def render(data, version, theme, out):
    t = THEMES[theme]
    # dataset == "large" keeps the opt-in large_nullable configs (also 10M rows) out of the chart
    rows = {(r["library"], r["compression"]): r for r in data["results"]
            if r["rows"] == 10_000_000 and r.get("dataset", "large") == "large"}
    libs = [(i, lib, f"carquet {version}" if name is None else f"{name} {data[lib + '_version']}")
            for i, (lib, name) in enumerate(LIBS) if (lib, CODECS[0]) in rows]
    colors = [t["bars"][i] for i, _, _ in libs]
    dense = len(libs) > 6
    step = (0.732 if len(libs) < 5 else 0.86 if not dense else 0.90) / len(libs)
    value_fs = 7.5 if len(libs) < 5 else 6.2 if len(libs) < 6 else 5.4 if not dense else 5.2
    iters = data["config"]["bench_iterations"]["large"]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(12.2, 5.3) if dense else (10.5, 4.7), dpi=200, facecolor=t["bg"])
    # "Intel(R) Xeon(R) CPU D-1531 @ 2.20GHz" -> "Intel Xeon D-1531"
    cpu = re.sub(r"\s+", " ", re.sub(r"\(R\)|\(TM\)|\bCPU\b|@.*$", "", data["system"]["cpu"])).strip()
    fig.text(0.055 if dense else 0.06, 0.935 if dense else 0.925,
             f"Parquet at 10 million rows (INT64 + DOUBLE + INT32), {cpu}, {data['timestamp']}",
             fontsize=12.5 if dense else 12, fontweight="bold", color=t["text"], va="baseline")
    fig.text(0.055 if dense else 0.06, 0.885 if dense else 0.87,
             f"Trimmed median of {iters} runs, page cache purged between write and read. "
             "Uncompressed reads use carquet's mmap zero-copy path.",
             fontsize=8.5, color=t["muted"], va="baseline")
    legend_cols = (len(libs) + 1) // 2 if dense else len(libs)
    fig.legend(handles=[Patch(color=c) for c in colors], labels=[n for _, _, n in libs], loc="upper left",
               bbox_to_anchor=(0.05 if dense else 0.055, 0.872 if dense else 0.855),
               ncol=legend_cols, frameon=False,
               fontsize=8.5 if dense else (9.5 if len(libs) < 6 else 8.6), labelcolor=t["text"],
               handlelength=1.3, handleheight=0.95,
               columnspacing=1.3 if dense else (1.6 if len(libs) < 6 else 1.1), handletextpad=0.7)

    # With >6 engines (e.g. Parquet Java >1000ms vs carquet ~28ms, 40x span), log scale on
    # Write keeps every bar — especially carquet vs polars — clearly distinguishable.
    write_log = dense
    panels = [
        ("write_ms", "Write time, ms, log scale (lower is better)" if write_log else "Write time, ms (lower is better)", write_log),
        ("read_ms", "Read time, ms, log scale (lower is better)", True),
    ]
    for i, (key, title, log) in enumerate(panels):
        ax = fig.add_axes(
            [0.055 + i * 0.505, 0.11, 0.425, 0.56] if dense else [0.06 + i * 0.5105, 0.1207, 0.4185, 0.565],
            facecolor=t["bg"],
        )
        top = 0
        bottom = float("inf")
        for j, (_, lib, _) in enumerate(libs):
            vals = [rows[(lib, c)][key] for c in CODECS]
            top = max(top, *vals)
            bottom = min(bottom, *vals)
            xs = [k + (j - (len(libs) - 1) / 2) * step for k in range(len(CODECS))]
            ax.bar(xs, vals, width=step * (0.88 if dense else 0.9), color=colors[j], zorder=3)
            for x, v in zip(xs, vals):
                if dense:
                    ax.annotate(label(v), (x, v), xytext=(0, 3), textcoords="offset points",
                                ha="center", va="bottom", rotation=90,
                                fontsize=value_fs, color=t["text"] if j == 0 else t["tick"],
                                fontweight="bold" if j == 0 else "normal")
                else:
                    # Six series: every other label sits a line higher, so neighbours of equal height do not collide
                    lift = 3 + (6.5 if len(libs) >= 6 and j % 2 else 0)
                    ax.annotate(label(v), (x, v), xytext=(0, lift), textcoords="offset points",
                                ha="center", va="bottom", fontsize=value_fs, color=t["tick"])
        if log:
            ax.set_yscale("log")
            if key == "write_ms":
                ax.set_ylim(10, max(top * 2.6, 2000))
                ax.yaxis.set_major_locator(FixedLocator([10, 30, 100, 300, 1000, 3000]))
            else:
                ax.set_ylim(0.1, max(top * (2.6 if dense else 1.6), 120))
                ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100, 1000]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
        else:
            ax.set_ylim(0, top * (1.12 if len(libs) < 6 else 1.16))
            ax.yaxis.set_major_locator(MultipleLocator(100 if top <= 600 else 200))
        ax.set_xlim(-0.55, len(CODECS) - 0.45)
        ax.set_xticks(range(len(CODECS)), CODECS)
        ax.grid(axis="y", color=t["grid"], linewidth=1, zorder=0)
        ax.tick_params(length=0, colors=t["tick"], labelsize=10, pad=5)
        ax.tick_params(axis="x", labelsize=10.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, loc="left", fontsize=10, color=t["text"], pad=12)

    fig.savefig(out, dpi=200, facecolor=t["bg"])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("json")
    ap.add_argument("--version", help="carquet version shown in the legend (default: from the JSON)")
    ap.add_argument("--name", default="bench_10m_m3", help="output basename, _{light,dark}.png is appended")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "res", "img"))
    args = ap.parse_args()
    data = json.load(open(args.json))
    for theme in THEMES:
        out = os.path.join(args.out_dir, f"{args.name}_{theme}.png")
        render(data, args.version or data["carquet_version"], theme, out)
        print(out)


if __name__ == "__main__":
    main()
